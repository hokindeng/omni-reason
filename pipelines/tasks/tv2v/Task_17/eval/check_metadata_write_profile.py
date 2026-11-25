#!/usr/bin/env python3
"""Regression check for the workflow-v2 canonical metadata write profile."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import SampleValidationError, metadata_json_for_write, sample_fingerprint, validate_metadata_write_profile


def example_metadata() -> dict[str, object]:
    return {
        "identity": {"sample_fingerprint": "a" * 64},
        "optional": {"annotations": {"collision_frames": []}},
        "pipeline": {
            "commit": "a" * 40,
            "version": "0.4.0",
            "name": "simb_billiard_trajectory_prediction",
        },
        "media": {
            "target": {"num_frames": 50, "fps": 20.0, "height": 256, "width": 256, "file": "target_video.mp4"},
            "input": {"num_frames": 50, "fps": 20.0, "height": 256, "width": 256, "file": "input_video.mp4"},
        },
        "source": {
            "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_17_billiard_trajectory/simb/train.hkl",
            "sample_id": "train:000000",
            "split": "train",
            "dataset": "SimB (RPIN)",
        },
        "task": {"modality": "v2v", "name": "billiard_trajectory_prediction", "id": "Task_17"},
        "sample_id": "Task_17_billiard_trajectory_prediction_000000001",
        "schema_version": "1.2",
    }


def main() -> int:
    rendered = json.loads(metadata_json_for_write(example_metadata()))
    validate_metadata_write_profile(rendered)
    if list(rendered) != [
        "schema_version",
        "sample_id",
        "task",
        "source",
        "media",
        "pipeline",
        "optional",
        "identity",
    ]:
        raise AssertionError("writer did not normalize the top-level workflow-v2 order")
    reordered = dict(reversed(list(rendered.items())))
    try:
        validate_metadata_write_profile(reordered)
    except SampleValidationError:
        pass
    else:
        raise AssertionError("write-profile validator accepted noncanonical top-level order")
    first = example_metadata()
    second = example_metadata()
    second["pipeline"]["commit"] = "b" * 40
    if sample_fingerprint(first) != sample_fingerprint(second):
        raise AssertionError("pipeline.commit must not alter logical sample identity")
    print("verified Metadata 1.2 canonical write profile and commit-independent fingerprint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
