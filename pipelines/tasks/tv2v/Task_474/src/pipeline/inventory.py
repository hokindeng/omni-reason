from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contract import (
    OFFSETS,
    TASK_ID,
    TASK_NAME,
    WINDOW_STARTS,
    offset_for,
)

SPLIT_BASE = {"train": 1, "val": 8001, "test": 9001}
REQUIRED_ASSETS = (
    "_scene_complete.json",
    "baseline.json",
    "cam_00_rgb.mp4",
    "cam_01_rgb.mp4",
    "trajectory.json",
)


def canonical_digest(document: dict[str, Any], digest_field: str) -> str:
    value = dict(document)
    value.pop(digest_field, None)
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Candidate:
    sample_ordinal: int
    task_split: str
    source_role: str
    scene_path: str
    window_start: int
    offset: int
    assets: dict[str, dict[str, Any]]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.sample_ordinal:09d}"

    @property
    def source_sample_id(self) -> str:
        return f"{self.scene_path}#target-start={self.window_start}"


def _validate_candidate(row: dict[str, Any]) -> Candidate:
    candidate = Candidate(
        sample_ordinal=int(row["sample_ordinal"]),
        task_split=str(row["task_split"]),
        source_role=str(row["source_role"]),
        scene_path=str(row["scene_path"]),
        window_start=int(row["window_start"]),
        offset=int(row["offset"]),
        assets=dict(row["assets"]),
    )
    if candidate.task_split not in SPLIT_BASE:
        raise ValueError("unsupported task split")
    if candidate.source_role not in {"primary", "reserve"}:
        raise ValueError("unsupported source role")
    if candidate.window_start not in WINDOW_STARTS:
        raise ValueError("unsupported window start")
    if candidate.offset not in OFFSETS or candidate.offset != offset_for(
        candidate.scene_path, candidate.window_start
    ):
        raise ValueError("candidate offset is not the frozen SHA-256 mapping")
    if tuple(candidate.assets) != REQUIRED_ASSETS:
        raise ValueError("candidate assets are missing or not canonically ordered")
    return candidate


def _expand_full_roster(document: dict[str, Any]) -> list[Candidate]:
    if document.get("revision") != "ae4aad824b88e7076172d8901cbe70fd649583bc":
        raise ValueError("full roster revision drift")
    if canonical_digest(document, "census_sha256") != document.get("census_sha256"):
        raise ValueError("full roster census digest mismatch")
    candidates: list[Candidate] = []
    split_order = {"train": 0, "val": 1, "test": 2}
    rows = sorted(
        (row for row in document["scenes"] if row["role"] == "primary"),
        key=lambda row: (split_order[row["task_split"]], row["split_ordinal"]),
    )
    for row in rows:
        base = SPLIT_BASE[row["task_split"]] + 2 * int(row["split_ordinal"])
        for start_index, start in enumerate(WINDOW_STARTS):
            candidates.append(
                _validate_candidate(
                    {
                        "sample_ordinal": base + start_index,
                        "task_split": row["task_split"],
                        "source_role": row["role"],
                        "scene_path": row["scene_path"],
                        "window_start": start,
                        "offset": offset_for(row["scene_path"], start),
                        "assets": row["assets"],
                    }
                )
            )
    if len(candidates) != 10_000:
        raise ValueError(f"expected 10000 primary candidates, found {len(candidates)}")
    return candidates


def load_candidates(path: Path) -> tuple[list[Candidate], dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    schema = document.get("schema")
    if schema == "task474-stereogenbench-context-census/2":
        candidates = _expand_full_roster(document)
    elif schema == "task474-gate-b-selection/2":
        if not document.get("selection_frozen_before_target_generation"):
            raise ValueError("Gate B selection is not pre-target frozen")
        if canonical_digest(document, "selection_sha256") != document.get(
            "selection_sha256"
        ):
            raise ValueError("Gate B selection digest mismatch")
        candidates = [_validate_candidate(row) for row in document["samples"]]
        if len(candidates) != int(document["count"]):
            raise ValueError("Gate B selection count mismatch")
    else:
        raise ValueError(f"unsupported candidate manifest schema: {schema}")
    identities = [
        (row.sample_ordinal, row.scene_path, row.window_start) for row in candidates
    ]
    if len(identities) != len(set(identities)):
        raise ValueError("candidate manifest contains duplicate identity")
    return candidates, document


def load_raw_inventory(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "task474-raw-inventory/1":
        raise ValueError("unsupported Raw inventory schema")
    if document.get("dataset_revision") != "ae4aad824b88e7076172d8901cbe70fd649583bc":
        raise ValueError("Raw inventory dataset revision drift")
    if canonical_digest(document, "inventory_sha256") != document.get(
        "inventory_sha256"
    ):
        raise ValueError("Raw inventory digest mismatch")
    if not str(document.get("raw_prefix", "")).startswith(
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    ):
        raise ValueError("Raw inventory prefix is not canonical")
    if not isinstance(document.get("objects"), dict) or not document["objects"]:
        raise ValueError("Raw inventory objects are empty")
    return document
