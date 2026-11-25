"""Load and deterministically normalize the two official MM-AU annotation sheets."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import xlrd
from openpyxl import load_workbook

from .config import (
    ARCHIVE_GROUPS,
    GROUP_ORDER,
    LIGHT,
    RAW_BUCKET,
    ROAD,
    SCENE,
    TASK_SLUG,
    WEATHER,
    WINDOW_FRAMES,
)


def _as_int(value: Any) -> int:
    if value is None or value == "":
        raise ValueError("required annotation integer is missing")
    return int(float(value))


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").replace("\xa0", " ").split())


def _cap_group(accident_type: int) -> str:
    for name in GROUP_ORDER[:-1]:
        group = ARCHIVE_GROUPS[name]
        if group.cap_type_min <= accident_type <= group.cap_type_max:
            return name
    raise ValueError(f"CAP accident type is outside 1..62: {accident_type}")


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    dataset: str
    archive_group: str
    accident_type: int
    video_id: int
    source_video_label: str
    weather: int
    light: int
    scene: int
    road: int
    t_ai: int
    t_co: int
    t_ae: int
    total_frames: int
    accident_text: str
    cause_text: str

    @property
    def key(self) -> tuple[str, int, int]:
        return self.dataset, self.accident_type, self.video_id

    @property
    def target_interval(self) -> tuple[int, int]:
        return self.t_co - WINDOW_FRAMES, self.t_co

    @property
    def input_interval(self) -> tuple[int, int]:
        return self.t_co, self.t_co + WINDOW_FRAMES

    @property
    def source_dataset(self) -> str:
        return "MM-AU/CAP-DATA" if self.dataset == "cap" else "MM-AU/DADA-DATA"

    @property
    def source_sample_id(self) -> str:
        return f"{self.dataset}:{self.accident_type}:{self.video_id}"

    @property
    def source_uri(self) -> str:
        prefix = ARCHIVE_GROUPS[self.archive_group].raw_prefix
        return f"s3://{RAW_BUCKET}/{prefix}"

    def optional_metadata(
        self,
        *,
        target_source_sha256: str,
        input_source_sha256: str,
        actual_total_frames: int,
        first_frame_name: str,
        last_frame_name: str,
    ) -> dict[str, Any]:
        return {
            "source_layout": {
                "dataset": self.dataset,
                "archive_group": self.archive_group,
                "accident_type": self.accident_type,
                "video_id": self.video_id,
            },
            "temporal_boundary": {
                "t_ai": self.t_ai,
                "t_co": self.t_co,
                "t_ae": self.t_ae,
                "annotation_total_frames": self.total_frames,
                "archive_observed_frame_count": actual_total_frames,
                "archive_first_frame_name": first_frame_name,
                "archive_last_frame_name": last_frame_name,
                "target_source_interval": list(self.target_interval),
                "input_source_interval": list(self.input_interval),
                "interval_semantics": "zero-based-half-open-annotation-frame-ordinal",
            },
            "source_frame_digests": {
                "target_sha256": target_source_sha256,
                "input_sha256": input_source_sha256,
            },
            "conditions": {
                "weather": WEATHER[self.weather],
                "light": LIGHT[self.light],
                "scene": SCENE[self.scene],
                "road": ROAD[self.road],
                "accident_type": self.accident_type,
            },
        }


def _raw_record(
    *,
    dataset: str,
    video: Any,
    weather: Any,
    light: Any,
    scene: Any,
    road: Any,
    accident_type: Any,
    accident: Any,
    t_ai: Any,
    t_co: Any,
    t_ae: Any,
    total_frames: Any,
    accident_text: Any,
    cause_text: Any,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "video_id": _as_int(video),
        "weather": _as_int(weather),
        "light": _as_int(light),
        "scene": _as_int(scene),
        "road": _as_int(road),
        "accident_type": _as_int(accident_type),
        "accident": _as_int(accident),
        "t_ai": _as_int(t_ai),
        "t_co": _as_int(t_co),
        "t_ae": _as_int(t_ae),
        "total_frames": _as_int(total_frames),
        "accident_text": _clean_text(accident_text),
        "cause_text": _clean_text(cause_text),
    }


def load_cap_records(path: Path) -> list[dict[str, Any]]:
    workbook = xlrd.open_workbook(path)
    sheet = workbook.sheet_by_name("annotation file")
    records: list[dict[str, Any]] = []
    for row_index in range(1, sheet.nrows):
        row = sheet.row_values(row_index)
        records.append(
            _raw_record(
                dataset="cap",
                video=row[0],
                weather=row[1],
                light=row[2],
                scene=row[3],
                road=row[4],
                accident_type=row[5],
                accident=row[6],
                t_ai=row[7],
                t_ae=row[8],
                t_co=row[9],
                total_frames=row[10],
                accident_text=row[16],
                cause_text=row[17],
            )
        )
    return records


def load_dada_records(path: Path) -> list[dict[str, Any]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Sheet1"]
    records: list[dict[str, Any]] = []
    for row_index, row in enumerate(sheet.iter_rows(values_only=True)):
        if row_index == 0:
            continue
        records.append(
            _raw_record(
                dataset="dada",
                video=row[0],
                weather=row[1],
                light=row[2],
                scene=row[3],
                road=row[4],
                accident_type=row[5],
                accident=row[6],
                t_ai=row[7],
                t_co=row[8],
                t_ae=row[9],
                total_frames=row[10],
                accident_text=row[16],
                cause_text=row[17],
            )
        )
    workbook.close()
    return records


def exclusion_reason(record: dict[str, Any]) -> str | None:
    if record["accident"] != 1:
        return "no-accident"
    if record["t_co"] < WINDOW_FRAMES:
        return "insufficient-pre-collision-frames"
    if record["total_frames"] - record["t_co"] < WINDOW_FRAMES:
        return "insufficient-post-collision-frames"
    if record["accident_type"] not in range(1, 63):
        return "invalid-accident-type"
    if record["weather"] not in WEATHER:
        return "invalid-weather"
    if record["light"] not in LIGHT:
        return "invalid-light"
    if record["scene"] not in SCENE:
        return "invalid-scene"
    if record["road"] not in ROAD:
        return "invalid-road"
    return None


def build_candidates(
    cap_annotation: Path,
    dada_annotation: Path,
) -> tuple[list[Candidate], dict[str, int]]:
    raw_records = load_cap_records(cap_annotation) + load_dada_records(dada_annotation)
    exclusions: dict[str, int] = {}
    retained: list[dict[str, Any]] = []
    for record in raw_records:
        reason = exclusion_reason(record)
        if reason:
            exclusions[reason] = exclusions.get(reason, 0) + 1
            continue
        record["archive_group"] = (
            _cap_group(record["accident_type"])
            if record["dataset"] == "cap"
            else "dada"
        )
        retained.append(record)
    group_rank = {name: index for index, name in enumerate(GROUP_ORDER)}
    retained.sort(
        key=lambda item: (
            group_rank[item["archive_group"]],
            item["accident_type"],
            item["video_id"],
        )
    )
    identities: set[tuple[str, int, int]] = set()
    candidates: list[Candidate] = []
    for ordinal, record in enumerate(retained):
        identity = (
            record["dataset"],
            record["accident_type"],
            record["video_id"],
        )
        if identity in identities:
            raise ValueError(f"duplicate dataset/type/video identity: {identity}")
        identities.add(identity)
        candidates.append(
            Candidate(
                ordinal=ordinal,
                sample_id=f"{TASK_SLUG}_{ordinal:09d}",
                dataset=record["dataset"],
                archive_group=record["archive_group"],
                accident_type=record["accident_type"],
                video_id=record["video_id"],
                source_video_label=(
                    f"{record['video_id']:06d}"
                    if record["dataset"] == "cap"
                    else f"{record['video_id']:03d}"
                ),
                weather=record["weather"],
                light=record["light"],
                scene=record["scene"],
                road=record["road"],
                t_ai=record["t_ai"],
                t_co=record["t_co"],
                t_ae=record["t_ae"],
                total_frames=record["total_frames"],
                accident_text=record["accident_text"],
                cause_text=record["cause_text"],
            )
        )
    return candidates, dict(sorted(exclusions.items()))


def annotation_inventory_digest(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()
