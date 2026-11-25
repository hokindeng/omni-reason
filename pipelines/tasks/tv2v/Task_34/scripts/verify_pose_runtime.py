#!/usr/bin/env python3
"""Verify Task 34's sealed headless pose runtime and bundled model bytes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from rtmlib import RTMPose  # noqa: E402

from src.pipeline import config  # noqa: E402
from src.pipeline.pipeline import _verify_pose_runtime  # noqa: E402


if __name__ == "__main__":
    estimator = RTMPose(
        config.RTMPOSE_MODEL_URL,
        model_input_size=config.RTMPOSE_INPUT_SIZE,
        backend="onnxruntime",
        device="cpu",
    )
    print(json.dumps(_verify_pose_runtime(estimator), indent=2, sort_keys=True))
