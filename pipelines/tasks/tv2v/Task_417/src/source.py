"""Read and validate fixed-revision FreeTacMan source pairs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from . import config


def validate_sample_id(sample_id: str) -> None:
    prefix = f"{config.TASK_ID}_{config.TASK_NAME}_"
    if not isinstance(sample_id, str) or re.fullmatch(re.escape(prefix) + r"[0-9]{9}", sample_id) is None:
        raise ValueError("sample ID must follow <Task_ID>_<task_name>_NNNNNNNNN")


@dataclass(frozen=True)
class SourceItem:
    sample_id: str
    task_family: str
    source_stem: str
    camera3_path: str
    trajectory_path: str
    source_uri: str
    split: str
    camera3_sha256: str
    trajectory_sha256: str

    def __post_init__(self) -> None:
        validate_sample_id(self.sample_id)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_selection(path: Path) -> list[SourceItem]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task417.source-selection.v1":
        raise ValueError("unexpected Task 417 source-selection schema")
    if value.get("dataset") != config.SOURCE_DATASET:
        raise ValueError("source-selection dataset differs")
    if value.get("revision") != config.SOURCE_REVISION:
        raise ValueError("source-selection revision differs")
    records = value.get("samples")
    if not isinstance(records, list) or not records:
        raise ValueError("source selection must contain at least one sample")
    items = [SourceItem(**record) for record in records]
    if len({item.sample_id for item in items}) != len(items):
        raise ValueError("source selection contains duplicate sample IDs")
    if len({item.source_stem for item in items}) != len(items):
        raise ValueError("source selection contains duplicate source stems")
    return items


def validate_source_files(item: SourceItem, raw_root: Path) -> tuple[Path, Path]:
    video = raw_root / item.camera3_path
    trajectory = raw_root / item.trajectory_path
    if not video.is_file() or not trajectory.is_file():
        raise ValueError(f"source pair is incomplete: {item.source_stem}")
    if sha256_file(video) != item.camera3_sha256:
        raise ValueError(f"camera3 digest differs: {item.source_stem}")
    if sha256_file(trajectory) != item.trajectory_sha256:
        raise ValueError(f"trajectory digest differs: {item.source_stem}")
    return video, trajectory


def read_gripper_distance(path: Path) -> list[float]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "timestamp",
            "TCP_pos_x",
            "TCP_pos_y",
            "TCP_pos_z",
            "TCP_euler_x",
            "TCP_euler_y",
            "TCP_euler_z",
            "gripper_distance",
            "quat_w",
            "quat_x",
            "quat_y",
            "quat_z",
        }
        if set(reader.fieldnames or ()) != required:
            raise ValueError(f"trajectory header differs: {path}")
        rows = list(reader)
    values = [float(row["gripper_distance"]) for row in rows]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f"trajectory has empty/non-finite gripper distance: {path}")
    return values
