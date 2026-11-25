"""Source-inventory and ZIP-member census helpers for Task 7."""

from __future__ import annotations

import hashlib
import json
import re
import math
from pathlib import PurePosixPath
from typing import Any, Iterable
from zipfile import ZipInfo

from .config import (
    EXPECTED_STYLE_SHARDS,
    FIRST_PURE_STYLE_SHARD,
    LAST_PURE_STYLE_SHARD,
    RAW_PREFIX,
)

SOURCE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
ARCHIVE_RE = re.compile(r"^(?P<index>[0-9]+)\.zip$")
SUFFIXES = {
    "prompt": "_prompt.txt",
    "input": "_src_video.mp4",
    "target": "_tgt_video.mp4",
    "reference": "_img_ref.jpeg",
    "bbox": "_img_bbox.jpeg",
    "circle": "_img_circle.jpeg",
}


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def distribution(values: Iterable[int | float]) -> dict[str, int | float]:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("distribution requires at least one value")

    def nearest_rank(percentile: float) -> int | float:
        index = max(0, math.ceil(percentile * len(ordered)) - 1)
        return ordered[index]

    return {
        "minimum": ordered[0],
        "median": nearest_rank(0.50),
        "p95": nearest_rank(0.95),
        "p99": nearest_rank(0.99),
        "maximum": ordered[-1],
    }


def shard_index(key: str) -> int | None:
    if not key.startswith(RAW_PREFIX):
        return None
    relative = key[len(RAW_PREFIX) :]
    match = ARCHIVE_RE.fullmatch(relative)
    return int(match.group("index")) if match else None


def current_style_archives(version_pages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    current: dict[int, dict[str, Any]] = {}
    deleted: set[int] = set()
    for page in version_pages:
        for marker in page.get("DeleteMarkers", []):
            index = shard_index(marker["Key"])
            if index is not None and marker.get("IsLatest"):
                deleted.add(index)
        for item in page.get("Versions", []):
            index = shard_index(item["Key"])
            if index is None or not item.get("IsLatest"):
                continue
            if FIRST_PURE_STYLE_SHARD <= index <= LAST_PURE_STYLE_SHARD:
                if index in current:
                    raise ValueError(f"duplicate current archive for shard {index}")
                current[index] = {
                    "shard": index,
                    "key": item["Key"],
                    "version_id": item["VersionId"],
                    "etag": item["ETag"].strip('"'),
                    "bytes": int(item["Size"]),
                    "last_modified": item["LastModified"].isoformat(),
                }
    expected = set(range(FIRST_PURE_STYLE_SHARD, LAST_PURE_STYLE_SHARD + 1))
    if deleted & expected:
        raise ValueError(f"latest delete markers in style corridor: {sorted(deleted & expected)}")
    missing = sorted(expected - set(current))
    if missing:
        raise ValueError(f"missing style archives: {missing}")
    rows = [current[index] for index in sorted(current)]
    if len(rows) != EXPECTED_STYLE_SHARDS:
        raise AssertionError("style archive count invariant failed")
    return rows


def split_member(filename: str) -> tuple[str, str] | None:
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member: {filename}")
    for kind, suffix in SUFFIXES.items():
        if filename.endswith(suffix):
            stem = filename[: -len(suffix)]
            source_id = PurePosixPath(stem).name
            if not SOURCE_ID_RE.fullmatch(source_id):
                raise ValueError(f"invalid publisher sample ID in {filename}")
            return source_id, kind
    return None


def analyze_members(infos: Iterable[ZipInfo], archive: dict[str, Any]) -> dict[str, Any]:
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    unknown: list[str] = []
    empty: list[str] = []
    for info in infos:
        if info.is_dir():
            continue
        parsed = split_member(info.filename)
        if parsed is None:
            unknown.append(info.filename)
            continue
        source_id, kind = parsed
        if info.file_size <= 0:
            empty.append(info.filename)
        slot = by_sample.setdefault(source_id, {})
        if kind in slot:
            raise ValueError(f"duplicate {kind} member for {source_id}")
        slot[kind] = {
            "path": info.filename,
            "bytes": info.file_size,
            "crc32": f"{info.CRC:08x}",
            "compression": info.compress_type,
        }

    core = {"prompt", "input", "target"}
    eligible: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for source_id in sorted(by_sample):
        members = by_sample[source_id]
        missing = sorted(core - set(members))
        if missing:
            incomplete.append({"source_sample_id": source_id, "missing": missing})
            continue
        if "reference" not in members:
            continue
        if any(members[kind]["bytes"] <= 0 for kind in (*core, "reference")):
            continue
        eligible.append(
            {
                "source_sample_id": source_id,
                "shard": archive["shard"],
                "archive": {
                    key: archive[key]
                    for key in ("key", "version_id", "etag", "bytes")
                },
                "members": {
                    kind: members[kind]
                    for kind in ("prompt", "input", "target", "reference")
                },
            }
        )
    return {
        "archive": archive,
        "member_count": sum(len(members) for members in by_sample.values()) + len(unknown),
        "sample_count": len(by_sample),
        "prompt_count": sum("prompt" in row for row in by_sample.values()),
        "input_count": sum("input" in row for row in by_sample.values()),
        "target_count": sum("target" in row for row in by_sample.values()),
        "reference_count": sum("reference" in row for row in by_sample.values()),
        "bbox_count": sum("bbox" in row for row in by_sample.values()),
        "circle_count": sum("circle" in row for row in by_sample.values()),
        "eligible_count": len(eligible),
        "incomplete": incomplete,
        "unknown_members": unknown,
        "empty_members": empty,
        "candidates": eligible,
    }


def prompt_family(text: str) -> str:
    normalized = " ".join(text.lower().split())
    if normalized.startswith("vfx editing:"):
        return "vfx"
    if "relight" in normalized or "re-light" in normalized:
        return "relight"
    weather_markers = (
        "weather",
        "make it nighttime",
        "turn it into nighttime",
        "turn the scene into nighttime",
        "change the scene to nighttime",
    )
    if any(marker in normalized for marker in weather_markers):
        return "environment"
    return "style"


def validate_candidate_prompt(candidate: dict[str, Any], payload: bytes) -> dict[str, Any]:
    try:
        record = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid prompt JSON for {candidate['source_sample_id']}") from exc
    if not isinstance(record, dict):
        raise ValueError("prompt record must be an object")
    expected = candidate["members"]
    required_paths = {
        "src_video_path": expected["input"]["path"],
        "tgt_video_path": expected["target"]["path"],
        "img_ref_path": expected["reference"]["path"],
    }
    for field, value in required_paths.items():
        if record.get(field) != value:
            raise ValueError(
                f"{candidate['source_sample_id']} {field} mismatch: "
                f"expected {value!r}, observed {record.get(field)!r}"
            )
    instructions = record.get("instructions")
    if not isinstance(instructions, list) or not instructions:
        raise ValueError(f"{candidate['source_sample_id']} has no instructions")
    clean = [item.strip() for item in instructions if isinstance(item, str) and item.strip()]
    if len(clean) != len(instructions):
        raise ValueError(f"{candidate['source_sample_id']} has invalid instructions")
    families = sorted(set(prompt_family(item) for item in clean))
    if families != ["style"]:
        raise ValueError(
            f"{candidate['source_sample_id']} is not style-only: {families}"
        )
    return {"instructions": clean, "family": "style"}
