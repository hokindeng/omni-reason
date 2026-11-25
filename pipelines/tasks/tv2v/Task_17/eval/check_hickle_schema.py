"""Local fixture check for the real SimB hickle-v5 mapping layout."""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import h5py
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import metadata_json_for_write
from src.pipeline.config import canonical_sample_id
from src.pipeline.pipeline import Candidate, _find_dataset, _sample_metadata, parse_sample_ids, parse_splits


def check_hickle_v5_fixture() -> None:
    """SimB stores arrays as data/'<mapping key>'/data, not flat HDF5 keys."""

    with tempfile.TemporaryDirectory() as temporary_directory:
        source = Path(temporary_directory) / "fixture.hkl"
        with h5py.File(source, "w") as handle:
            for key in ("X", "y", "colf"):
                handle.create_dataset(f"data/'{key}'/data", data=np.zeros((1,), dtype=np.uint8))

        with h5py.File(source, "r") as handle:
            for key in ("X", "y", "colf"):
                expected = f"/data/'{key}'/data"
                if _find_dataset(handle, key).name != expected:
                    raise RuntimeError(f"expected {expected} for mapping key {key}")


def check_metadata_semantics() -> None:
    """Confirm Task 17 retains Raw state/flags under accurate, stable metadata keys."""

    candidate = Candidate(
        split="test",
        source_index=0,
        source_path=Path("/fixture/test.hkl"),
        source_uri="s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_17_billiard_trajectory/simb/test.hkl",
    )
    media = {
        "width": 256,
        "height": 256,
        "fps": 20.0,
        "num_frames": 50,
        "duration_seconds": 2.5,
    }
    metadata = _sample_metadata(
        candidate,
        canonical_sample_id("test", 0),
        np.zeros((100, 3, 4), dtype=np.float64),
        np.zeros((100,), dtype=bool),
        media,
        media,
        "a" * 40,
    )
    annotations = metadata["optional"]["annotations"]
    expected_top_level_order = [
        "schema_version",
        "sample_id",
        "task",
        "source",
        "media",
        "pipeline",
        "optional",
        "identity",
    ]
    if list(metadata) != expected_top_level_order:
        raise RuntimeError("Task 17 metadata must follow the canonical shared-key write profile")
    if list(metadata["task"]) != ["id", "name", "modality"]:
        raise RuntimeError("Task 17 metadata.task must use canonical member order")
    if list(metadata["source"]) != ["dataset", "split", "sample_id", "uri"]:
        raise RuntimeError("Task 17 metadata.source must use canonical member order")
    if list(metadata["media"]) != ["input", "target"]:
        raise RuntimeError("Task 17 metadata.media must list input before target")
    for role in ("input", "target"):
        if list(metadata["media"][role]) != ["file", "width", "height", "fps", "num_frames"]:
            raise RuntimeError(f"Task 17 metadata.media.{role} must use the canonical media write profile")
    if '"schema_version": "1.2"' not in metadata_json_for_write(metadata).splitlines()[1]:
        raise RuntimeError("Task 17 metadata writer must preserve Metadata 1.2 top-level order")
    if list(metadata["pipeline"]) != ["name", "version", "commit"]:
        raise RuntimeError("Task 17 metadata.pipeline must bind the producing commit")
    if metadata["sample_id"] != canonical_sample_id("test", 0):
        raise RuntimeError("test-only metadata must keep the global test:000000 ID")
    if "per_frame_ball_bounding_boxes" in annotations:
        raise RuntimeError("Raw simulator state must never be emitted as bounding boxes")
    if len(annotations["per_frame_ball_state"]) != 100 or len(annotations["per_frame_collision_flags"]) != 100:
        raise RuntimeError("Task 17 metadata must preserve 100 state frames and collision flags")


def main() -> int:
    check_hickle_v5_fixture()
    check_metadata_semantics()
    if canonical_sample_id("train", 0).endswith("000000001") is False:
        raise RuntimeError("train:000000 must retain global position 1")
    if canonical_sample_id("test", 0).endswith("000001001") is False:
        raise RuntimeError("test:000000 must retain global position 1001")
    if parse_splits("test") != ("test",) or parse_splits("train,test") != ("train", "test"):
        raise RuntimeError("canonical split subsets must preserve stable global IDs")
    try:
        parse_splits("test,train")
    except ValueError:
        pass
    else:
        raise RuntimeError("noncanonical test,train split ordering must be rejected")
    selected = parse_sample_ids(
        "Task_17_billiard_trajectory_prediction_000001001,"
        "Task_17_billiard_trajectory_prediction_000000001"
    )
    if selected != (
        "Task_17_billiard_trajectory_prediction_000001001",
        "Task_17_billiard_trajectory_prediction_000000001",
    ):
        raise RuntimeError("explicit validation selection must preserve requested identities")
    try:
        parse_sample_ids(
            "Task_17_billiard_trajectory_prediction_000000001,"
            "Task_17_billiard_trajectory_prediction_000000001"
        )
    except ValueError:
        pass
    else:
        raise RuntimeError("explicit validation selection must reject duplicate IDs")
    print("verified hickle-v5 mapping fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
