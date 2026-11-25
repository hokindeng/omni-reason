#!/usr/bin/env python3
"""Run Task 470 synthetic, offline, no-AWS implementation checks."""

# ruff: noqa: E402 -- the standalone script adds its pipeline root before imports.

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import GenerationConfig, GoalConditionedTwoRoomsPipeline
from src.pipeline.config import (
    CANDIDATE_INVENTORY_SCHEMA,
    DOOR_CENTER_Y,
    DOOR_MAX_Y,
    DOOR_MIN_Y,
    EXPECTED_DATASETS,
    MAX_TARGET_FRAMES,
    REFERENCE_PATH,
    SOURCE_HEIGHT,
    SOURCE_INVENTORY_SCHEMA,
    SOURCE_WIDTH,
    WALL_CENTER_X,
)
from src.pipeline.media import decode_png
from src.pipeline.inventory import (
    canonical_digest,
    load_candidate_inventory,
    write_candidate_inventory,
)
from src.pipeline.route import plan_canonical_route, render_position
from src.pipeline.source import build_candidate_inventory


def _commit() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _frame(x: float, y: float) -> np.ndarray:
    return render_position(np.array([x, y], dtype=np.float32))


def _write_fixture(path: Path, episode_count: int = 10) -> None:
    lengths = np.arange(20, 20 + episode_count, dtype=np.int32)
    offsets = np.concatenate(
        (np.array([0], dtype=np.int64), np.cumsum(lengths[:-1], dtype=np.int64))
    )
    steps = int(lengths.sum())
    columns: dict[str, np.ndarray] = {
        "action": np.zeros((steps, 2), dtype=np.float32),
        "distance_to_target": np.zeros(steps, dtype=np.float64),
        "ep_idx": np.zeros(steps, dtype=np.int32),
        "ep_len": lengths,
        "ep_offset": offsets,
        "id": np.zeros(steps, dtype=np.int64),
        "observation": np.zeros((steps, 10), dtype=np.float64),
        "pixels": np.zeros((steps, SOURCE_HEIGHT, SOURCE_WIDTH, 3), dtype=np.uint8),
        "pos_agent": np.zeros((steps, 2), dtype=np.float32),
        "pos_target": np.zeros((steps, 2), dtype=np.float32),
        "proprio": np.zeros((steps, 2), dtype=np.float32),
        "render_time": np.full(steps, 0.001, dtype=np.float64),
        "reward": np.zeros(steps, dtype=np.float64),
        "step_idx": np.zeros(steps, dtype=np.int64),
        "terminated": np.zeros(steps, dtype=np.bool_),
        "truncated": np.zeros(steps, dtype=np.bool_),
    }
    for episode_index, (length, offset) in enumerate(zip(lengths, offsets)):
        length = int(length)
        offset = int(offset)
        left_to_right = episode_index % 2 == 0
        start_x, goal_x = (80.0, 164.0) if left_to_right else (144.0, 60.0)
        positions = np.zeros((length, 2), dtype=np.float32)
        positions[:16] = (start_x, 49.0)
        positions[16:, 0] = np.linspace(
            120.0 if left_to_right else 104.0,
            goal_x,
            length - 16,
            dtype=np.float32,
        )
        positions[16:, 1] = 49.0
        target = np.array([goal_x, 49.0], dtype=np.float32)
        episode_slice = slice(offset, offset + length)
        columns["ep_idx"][episode_slice] = episode_index
        columns["id"][episode_slice] = episode_index + 1000
        columns["step_idx"][episode_slice] = np.arange(length, dtype=np.int64)
        columns["pos_agent"][episode_slice] = positions
        columns["proprio"][episode_slice] = positions
        columns["pos_target"][episode_slice] = target
        columns["distance_to_target"][episode_slice] = np.linalg.norm(
            positions - target, axis=1
        )
        columns["observation"][episode_slice, :2] = positions
        columns["observation"][episode_slice, 2:4] = target
        columns["observation"][episode_slice, 4:6] = (112.0, 49.0)
        columns["terminated"][offset + length - 1] = True
        for step in range(length):
            columns["pixels"][offset + step] = _frame(*positions[step])
    with h5py.File(path, "w") as handle:
        for name in EXPECTED_DATASETS:
            handle.create_dataset(name, data=columns[name])


def _source_inventory(path: Path) -> None:
    record = {
        "schema_version": SOURCE_INVENTORY_SCHEMA,
        "inventory_sha256": "",
        "complete": False,
        "dataset": {"id": "fixture", "revision": "fixture"},
        "raw_snapshot": {},
        "hdf5": {},
    }
    record["inventory_sha256"] = canonical_digest(record, "inventory_sha256")
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    if not DOOR_MIN_Y < 49.0 < DOOR_MAX_Y:
        raise AssertionError("doorway fixture parameters differ")
    with tempfile.TemporaryDirectory(prefix="task470-self-check-") as directory:
        root = Path(directory)
        source = root / "fixture.h5"
        source_inventory = root / "source_inventory.json"
        candidate_inventory = root / "candidate_inventory.json.gz"
        output = root / "samples"
        _write_fixture(source)
        _source_inventory(source_inventory)
        candidate_record = build_candidate_inventory(
            hdf5_path=source,
            source_inventory_path=source_inventory,
            fixture_mode=True,
            source_hdf5_sha256=None,
        )
        if candidate_record["schema_version"] != CANDIDATE_INVENTORY_SCHEMA:
            raise AssertionError("candidate schema differs")
        if candidate_record["candidate_count"] != 10:
            raise AssertionError("fixture should produce ten candidates")
        write_candidate_inventory(candidate_inventory, candidate_record)
        load_candidate_inventory(candidate_inventory, purpose="local")
        route = plan_canonical_route(
            np.array([80.0, 49.0], dtype=np.float32),
            np.array([164.0, 49.0], dtype=np.float32),
        )
        if route.frame_count > MAX_TARGET_FRAMES:
            raise AssertionError("fixture canonical Target exceeds media contract")
        if not np.array_equal(
            route.positions[route.first_leg_frames - 1],
            np.array([WALL_CENTER_X, DOOR_CENTER_Y], dtype=np.float32),
        ):
            raise AssertionError("fixture canonical Target misses doorway center")

        config = GenerationConfig(
            source_hdf5=source,
            source_inventory_path=source_inventory,
            candidate_inventory_path=candidate_inventory,
            output_root=output,
            expected_commit=_commit(),
            stage="local",
            num_samples=2,
            fixture_mode=True,
        )
        first = GoalConditionedTwoRoomsPipeline(config).generate()
        second = GoalConditionedTwoRoomsPipeline(config).generate()
        if first["created_count"] != 2 or second["skipped_valid_count"] != 2:
            raise AssertionError("create-only/resume behavior differs")
        for sample in output.iterdir():
            if sorted(item.name for item in sample.iterdir()) != [
                "input_video.mp4",
                "metadata.json",
                "prompt.txt",
                "reference",
                "target_video.mp4",
            ]:
                raise AssertionError("RV2V five-part output contract differs")
            reference_facts, reference_frame = decode_png(sample / REFERENCE_PATH)
            metadata = json.loads(
                (sample / "metadata.json").read_text(encoding="utf-8")
            )
            if (
                reference_facts.width != SOURCE_WIDTH
                or reference_facts.height != SOURCE_HEIGHT
                or reference_frame.shape != (SOURCE_HEIGHT, SOURCE_WIDTH, 3)
            ):
                raise AssertionError("goal Reference image contract differs")
            canonical_route = metadata["optional"]["canonical_route"]
            if (
                canonical_route["doorway_center"]
                != [WALL_CENTER_X, DOOR_CENTER_Y]
                or canonical_route["target_frames"] > MAX_TARGET_FRAMES
            ):
                raise AssertionError("canonical route metadata differs")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "fixture_candidates": candidate_record["candidate_count"],
                    "first_created": first["created_count"],
                    "resume_verified": second["skipped_valid_count"],
                    "aws_writes": 0,
                    "raw_downloaded_to_local_machine": False,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
