"""Deterministic source-object census and candidate loading."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import (
    FRAME_COUNT,
    INPUT_CHANNEL,
    INVENTORY_SCHEMA,
    PILOT_PLAN,
    SOURCE_BUCKET,
    SOURCE_PREFIX,
    TARGET_CHANNEL,
    TILES,
    canonical_sample_id,
    season,
    split_for_year,
)


FILENAME = re.compile(
    r"^RP_ABI-L1b-RadC-(?P<mode>M\d)(?P<channel>C\d{2})_G16_"
    r"s(?P<start>\d{14})_e(?P<end>\d{14})_c(?P<created>\d{14})\.nc$"
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_goes_time(value: str) -> datetime:
    # Filename precision is tenths of a second: YYYY + day-of-year + HHMMSS + tenth.
    base = datetime.strptime(value[:13], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
    return base + timedelta(microseconds=int(value[13]) * 100_000)


@dataclass(frozen=True)
class SourceObject:
    channel: str
    key: str
    size: int
    etag: str
    scan_start: str
    scan_end: str
    creation_time: str
    scan_mode: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SourceObject":
        return cls(**value)

    def as_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "key": self.key,
            "size": self.size,
            "etag": self.etag,
            "scan_start": self.scan_start,
            "scan_end": self.scan_end,
            "creation_time": self.creation_time,
            "scan_mode": self.scan_mode,
        }


@dataclass(frozen=True)
class FramePair:
    scan_start: str
    input_object: SourceObject
    target_object: SourceObject

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FramePair":
        return cls(
            scan_start=value["scan_start"],
            input_object=SourceObject.from_dict(value["input_object"]),
            target_object=SourceObject.from_dict(value["target_object"]),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "scan_start": self.scan_start,
            "input_object": self.input_object.as_dict(),
            "target_object": self.target_object.as_dict(),
        }


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    source_sample_id: str
    source_date: str
    split: str
    season: str
    tile_id: str
    planned_start_utc: str
    frame_pairs: tuple[FramePair, ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        return cls(
            ordinal=value["ordinal"], sample_id=value["sample_id"],
            source_sample_id=value["source_sample_id"], source_date=value["source_date"],
            split=value["split"], season=value["season"], tile_id=value["tile_id"],
            planned_start_utc=value["planned_start_utc"],
            frame_pairs=tuple(FramePair.from_dict(v) for v in value["frame_pairs"]),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal, "sample_id": self.sample_id,
            "source_sample_id": self.source_sample_id, "source_date": self.source_date,
            "split": self.split, "season": self.season, "tile_id": self.tile_id,
            "planned_start_utc": self.planned_start_utc,
            "frame_pairs": [pair.as_dict() for pair in self.frame_pairs],
        }


def planned_windows() -> list[dict[str, Any]]:
    rows = []
    for ordinal, (day, tile_id) in enumerate(PILOT_PLAN):
        tile = TILES[tile_id]
        start = datetime.fromisoformat(day).replace(hour=tile.utc_start_hour, tzinfo=timezone.utc)
        rows.append({
            "ordinal": ordinal,
            "sample_id": canonical_sample_id(ordinal),
            "date": day,
            "tile_id": tile_id,
            "start": start,
            "end": start + timedelta(hours=2),
        })
    return rows


def source_prefixes_for_window(start: datetime) -> list[str]:
    prefixes = []
    for hour_offset in (0, 1):
        point = start + timedelta(hours=hour_offset)
        prefixes.append(f"{SOURCE_PREFIX}{point.year}/{point.timetuple().tm_yday:03d}/{point.hour:02d}/")
    return prefixes


def source_object_from_listing(item: dict[str, Any]) -> SourceObject | None:
    key = str(item.get("Key") or item.get("name", ""))
    key = key.removeprefix(f"s3://{SOURCE_BUCKET}/").removeprefix(f"{SOURCE_BUCKET}/")
    match = FILENAME.match(Path(key).name)
    if not match or match.group("channel") not in {INPUT_CHANNEL, TARGET_CHANNEL}:
        return None
    etag = str(item.get("ETag") or item.get("etag") or "").strip('"')
    if not re.fullmatch(r"[0-9a-f]{32}", etag):
        raise ValueError(f"source object has no simple MD5 ETag: {key}")
    return SourceObject(
        channel=match.group("channel"), key=key,
        size=int(item.get("Size") or item.get("size")), etag=etag,
        scan_start=_parse_goes_time(match.group("start")).isoformat().replace("+00:00", "Z"),
        scan_end=_parse_goes_time(match.group("end")).isoformat().replace("+00:00", "Z"),
        creation_time=_parse_goes_time(match.group("created")).isoformat().replace("+00:00", "Z"),
        scan_mode=match.group("mode"),
    )


def pair_window(window: dict[str, Any], objects: Iterable[SourceObject]) -> Candidate:
    selected: dict[str, dict[str, SourceObject]] = {}
    for obj in objects:
        scan = datetime.fromisoformat(obj.scan_start.replace("Z", "+00:00"))
        if window["start"] <= scan < window["end"]:
            selected.setdefault(obj.scan_start, {})[obj.channel] = obj
    pairs = []
    for scan_start in sorted(selected):
        channels = selected[scan_start]
        if set(channels) != {INPUT_CHANNEL, TARGET_CHANNEL}:
            raise ValueError(f"incomplete C02/C13 slot {scan_start}")
        a, b = channels[INPUT_CHANNEL], channels[TARGET_CHANNEL]
        if a.scan_mode != "M6" or b.scan_mode != "M6":
            raise ValueError(f"non-M6 pair {scan_start}")
        if max(a.scan_start, b.scan_start) >= min(a.scan_end, b.scan_end):
            raise ValueError(f"non-overlapping scan pair {scan_start}")
        pairs.append(FramePair(scan_start, a, b))
    if len(pairs) != FRAME_COUNT:
        raise ValueError(f"{window['sample_id']} expected {FRAME_COUNT} pairs, found {len(pairs)}")
    day = date.fromisoformat(window["date"])
    source_sample_id = f"G16_RadC_{day.isoformat()}_{window['start'].hour:02d}00_{window['tile_id']}"
    return Candidate(
        ordinal=window["ordinal"], sample_id=window["sample_id"], source_sample_id=source_sample_id,
        source_date=day.isoformat(), split=split_for_year(day.year), season=season(day.month),
        tile_id=window["tile_id"],
        planned_start_utc=window["start"].isoformat().replace("+00:00", "Z"),
        frame_pairs=tuple(pairs),
    )


def write_inventory(path: Path, candidates: Iterable[Candidate], *, census_tool: str) -> dict[str, Any]:
    values = list(candidates)
    body = {
        "schema": INVENTORY_SCHEMA,
        "source": {"bucket": SOURCE_BUCKET, "prefix": SOURCE_PREFIX},
        "census_tool": census_tool,
        "candidate_count": len(values),
        "source_object_count": sum(len(v.frame_pairs) * 2 for v in values),
        "source_bytes": sum(p.input_object.size + p.target_object.size for v in values for p in v.frame_pairs),
        "candidates": [v.as_dict() for v in values],
    }
    body["inventory_digest"] = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing, _ = load_inventory(path)
        if existing != body:
            raise FileExistsError(f"refusing to overwrite differing inventory: {path}")
        return body
    payload = _canonical_bytes(body) + b"\n"
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            zipped.write(payload)
    return body


def load_inventory(path: Path) -> tuple[dict[str, Any], list[Candidate]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        body = json.load(handle)
    if body.get("schema") != INVENTORY_SCHEMA:
        raise ValueError("unexpected Task 418 inventory schema")
    claimed = body.get("inventory_digest")
    unsigned = dict(body)
    unsigned.pop("inventory_digest", None)
    if claimed != hashlib.sha256(_canonical_bytes(unsigned)).hexdigest():
        raise ValueError("inventory digest mismatch")
    candidates = [Candidate.from_dict(value) for value in body["candidates"]]
    if [c.ordinal for c in candidates] != list(range(len(candidates))):
        raise ValueError("candidate ordinals are not continuous")
    if [c.sample_id for c in candidates] != [canonical_sample_id(i) for i in range(len(candidates))]:
        raise ValueError("candidate IDs are not canonical")
    return body, candidates


def select_candidates(candidates: list[Candidate], num_samples: int | None) -> list[Candidate]:
    if num_samples is None:
        return candidates
    if num_samples < 1:
        raise ValueError("--num-samples must be positive")
    return candidates[:num_samples]
