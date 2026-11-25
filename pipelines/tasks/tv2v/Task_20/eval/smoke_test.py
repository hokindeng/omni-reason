#!/usr/bin/env python3
"""Offline source, rendering, Metadata 1.2, and resume regression test."""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import (
    EXPECTED_FILES,
    SampleValidationError,
    resolve_clean_commit,
    sample_fingerprint,
    validate_sample,
)
from src.pipeline.config import DATASET_DIRECTORY, PROMPT, TASK_ID, TASK_NAME
from src.pipeline.pipeline import (
    _render_overlay,
    generate,
    preflight_raw,
    validate_task_relationship,
)


def _write_sequence(raw_root: Path, sequence_id: str, rows: list[str]) -> None:
    frame_directory = raw_root / "videos" / sequence_id
    annotation_directory = raw_root / "annotations"
    frame_directory.mkdir(parents=True)
    annotation_directory.mkdir(parents=True, exist_ok=True)
    for index in range(len(rows)):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[:, :, 0] = 20 + index * 20
        image[:, :, 1] = np.arange(64, dtype=np.uint8)
        image[:, :, 2] = np.arange(48, dtype=np.uint8)[:, None]
        frame_path = frame_directory / f"frame_{index + 1}.jpg"
        if not cv2.imwrite(str(frame_path), image):
            raise RuntimeError(f"could not create synthetic frame {frame_path}")
    (annotation_directory / f"{sequence_id}.txt").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


def _write_synthetic_raw(raw_root: Path) -> None:
    _write_sequence(
        raw_root,
        "train_002",
        [
            "21 7 0 0 0 0 10 16",
            "22 7 0 0 0 0 13 17",
            "23",
            "24 7 0 0 0 0 20 20",
            "25 9 0 0 0 0 30 20 9 0 0 0 0 40 20",
            "26 9 0 0 0 0 45 20 10 0 0 0 0 20 48",
        ],
    )
    _write_sequence(
        raw_root,
        "test_001",
        [
            "1 3 0 0 0 0 8 8",
            "2 3 0 0 0 0 9 8",
            "3 3 0 0 0 0 10 8",
            "4 3 0 0 0 0 11 8",
        ],
    )


def _test_tracking_policy() -> None:
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    history: dict[int, list[tuple[float, float]]] = defaultdict(list)
    _render_overlay(frame, [(7, 10, 10)], history)
    _render_overlay(frame, [(7, 12, 10)], history)
    if len(history[7]) != 2:
        raise AssertionError("adjacent unique identity did not produce a track")
    empty = _render_overlay(frame, [], history)
    if history or not np.array_equal(empty, frame):
        raise AssertionError(
            "absence did not reset history or zero-head output changed"
        )
    _render_overlay(frame, [(7, 20, 10)], history)
    if len(history[7]) != 1:
        raise AssertionError("reappearance incorrectly retained cross-gap history")
    _render_overlay(frame, [(9, 20, 10), (9, 30, 10)], history)
    if 9 in history:
        raise AssertionError("duplicate same-frame identity was treated as trackable")
    _render_overlay(frame, [(9, 31, 10)], history)
    if len(history[9]) != 1:
        raise AssertionError("post-duplicate identity did not restart from one point")
    _render_overlay(frame, [(10, 20, 48)], history)
    if 10 in history:
        raise AssertionError("half-open boundary point entered tracking history")


def main() -> int:
    exact_commit = resolve_clean_commit(Path(__file__).resolve().parents[4])
    _test_tracking_policy()
    with tempfile.TemporaryDirectory(prefix="task20-vscrowd-smoke-") as value:
        temporary_root = Path(value)
        raw_root = temporary_root / "raw"
        output_root = temporary_root / "output"
        _write_synthetic_raw(raw_root)
        candidates, report = preflight_raw(
            raw_root, expected_split_counts={"train": 1, "test": 1}
        )
        if [candidate.sequence_id for candidate in candidates] != ["train_002"]:
            raise AssertionError("held-out test split entered canonical candidates")
        if (
            report["total_sequences"] != 2
            or report["canonical_train_sequences"] != 1
            or report["held_out_test_sequences"] != 1
            or report["zero_head_frames"] != 1
            or report["duplicate_id_frames"] != 1
            or report["identity_gap_events"] != 1
            or report["out_of_frame_points"] != 1
        ):
            raise AssertionError(f"unexpected Raw preflight report: {report}")
        summary = generate(
            raw_root,
            output_root,
            num_samples=1,
            fail_fast=True,
            expected_split_counts={"train": 1, "test": 1},
        )
        if summary.generated != 1 or summary.failed != 0:
            raise AssertionError(f"unexpected first-run summary: {summary}")
        sample = output_root / DATASET_DIRECTORY / f"{DATASET_DIRECTORY}_000000001"
        validate_task_relationship(sample, expected_commit=exact_commit)
        if {path.name for path in sample.iterdir()} != EXPECTED_FILES:
            raise AssertionError(
                "sample does not contain exactly the canonical four files"
            )
        if (sample / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise AssertionError("prompt.txt does not preserve exact task Prompt bytes")
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        if list(metadata) != [
            "schema_version",
            "sample_id",
            "task",
            "source",
            "media",
            "pipeline",
            "optional",
            "identity",
        ]:
            raise AssertionError("metadata.json does not use canonical top-level order")
        if (
            metadata["schema_version"] != "1.2"
            or metadata["pipeline"]["commit"] != exact_commit
        ):
            raise AssertionError("Metadata 1.2 is not bound to the exact clean commit")
        if metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        }:
            raise AssertionError("task metadata is not canonical")
        if metadata["source"]["split"] != "train":
            raise AssertionError("held-out split reached generated metadata")
        optional = metadata["optional"]
        if (
            optional["source_frame_index_range"] != [0, 5]
            or optional["source_frame_id_range"] != [21, 26]
            or optional["source_frame_count"] != 6
            or optional["zero_head_frame_count"] != 1
            or optional["duplicate_id_frame_count"] != 1
            or optional["identity_gap_event_count"] != 1
            or optional["out_of_frame_point_count"] != 1
        ):
            raise AssertionError("sample-specific source facts are wrong")

        original = metadata["identity"]["sample_fingerprint"]
        reordered = json.loads(json.dumps(metadata, sort_keys=True))
        if sample_fingerprint(reordered) != original:
            raise AssertionError("fingerprint changed after JSON key reordering")
        pipeline_changed = copy.deepcopy(metadata)
        pipeline_changed["pipeline"]["version"] = "999.0.0"
        pipeline_changed["pipeline"]["commit"] = "f" * 40
        if sample_fingerprint(pipeline_changed) != original:
            raise AssertionError("pipeline provenance changed logical identity")
        source_changed = copy.deepcopy(metadata)
        source_changed["source"]["sample_id"] = "different-source"
        if sample_fingerprint(source_changed) == original:
            raise AssertionError("source change did not change logical identity")
        optional_changed = copy.deepcopy(metadata)
        optional_changed["optional"]["source_frame_id_range"] = [22, 26]
        if sample_fingerprint(optional_changed) == original:
            raise AssertionError("optional fact change did not change logical identity")

        bad_layout = temporary_root / "bad-layout"
        shutil.copytree(sample, bad_layout)
        (bad_layout / "unexpected.txt").write_text("not canonical\n", encoding="utf-8")
        try:
            validate_sample(bad_layout, expected_commit=exact_commit)
        except SampleValidationError:
            pass
        else:
            raise AssertionError("shared validator accepted an extra sample file")

        bad_commit = temporary_root / "bad-commit"
        shutil.copytree(sample, bad_commit)
        changed = copy.deepcopy(metadata)
        changed["pipeline"]["commit"] = "f" * 40
        (bad_commit / "metadata.json").write_text(
            json.dumps(changed, indent=2) + "\n", encoding="utf-8"
        )
        try:
            validate_sample(bad_commit, expected_commit=exact_commit)
        except SampleValidationError:
            pass
        else:
            raise AssertionError("shared validator accepted a false pipeline.commit")

        resumed = generate(
            raw_root,
            output_root,
            sequence_ids=["train_002"],
            fail_fast=True,
            expected_split_counts={"train": 1, "test": 1},
        )
        if resumed.skipped != 1 or resumed.generated != 0 or resumed.failed != 0:
            raise AssertionError(f"unexpected resume summary: {resumed}")
    print("Task 20 synthetic smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
