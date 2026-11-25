#!/usr/bin/env python3
"""Fail-closed structural and pixel audit for Task 619 outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    FINAL_HOLD_FRAMES,
    FRAMES_PER_STEP,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import sha256_file  # noqa: E402
from src.pipeline.render import Primitive, bounds_for, render_frame  # noqa: E402


def decoded_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(path)
    try:
        return [np.asarray(frame)[..., :3] for frame in reader]
    finally:
        reader.close()


def audit_sample(sample_dir: Path, expected_commit: str) -> dict[str, object]:
    expected_names = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if {path.name for path in sample_dir.iterdir()} != expected_names:
        raise ValueError(f"non-canonical sample contents: {sample_dir}")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("task identity differs")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt differs")
    records = metadata["optional"]["primitives"]
    primitives = tuple(
        Primitive(
            kind=record["type"],
            parameters=record["parameters"],
            construction=bool(record["is_construction"]),
        )
        for record in records
    )
    expected_count = (len(primitives) + 1) * FRAMES_PER_STEP + FINAL_HOLD_FRAMES
    if metadata["media"]["input"]["num_frames"] != expected_count:
        raise ValueError("metadata frame count differs from primitive timeline")
    input_frames = decoded_frames(sample_dir / "input_video.mp4")
    target_frames = decoded_frames(sample_dir / "target_video.mp4")
    if len(input_frames) != expected_count or len(target_frames) != expected_count:
        raise ValueError("decoded frame count differs")
    bounds = bounds_for(primitives)
    maximum_mae = 0.0
    target_differs = False
    for frame_index, (input_frame, target_frame) in enumerate(zip(input_frames, target_frames)):
        stage = min(frame_index // FRAMES_PER_STEP, len(primitives))
        expected_input = render_frame(primitives, stage, semantic_color=False, bounds=bounds)
        expected_target = render_frame(primitives, stage, semantic_color=True, bounds=bounds)
        input_mae = float(np.abs(input_frame.astype(np.int16) - expected_input.astype(np.int16)).mean())
        target_mae = float(np.abs(target_frame.astype(np.int16) - expected_target.astype(np.int16)).mean())
        maximum_mae = max(maximum_mae, input_mae, target_mae)
        if max(input_mae, target_mae) > 2.0:
            raise ValueError(f"decoded frame differs from deterministic render at {frame_index}")
        if stage and np.abs(input_frame.astype(np.int16) - target_frame.astype(np.int16)).mean() > 0.01:
            target_differs = True
    if not target_differs:
        raise ValueError("Target never differs from monochrome Input")
    return {
        "sample_id": sample_dir.name,
        "primitive_count": len(primitives),
        "primitive_types": sorted({primitive.kind for primitive in primitives}),
        "construction_primitive_count": sum(primitive.construction for primitive in primitives),
        "decoded_frame_count": expected_count,
        "maximum_decoded_render_mae": maximum_mae,
        "input_sha256": sha256_file(sample_dir / "input_video.mp4"),
        "target_sha256": sha256_file(sample_dir / "target_video.mp4"),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    samples = [audit_sample(path, args.expected_commit) for path in sorted(args.output_root.iterdir()) if path.is_dir()]
    if not samples:
        raise ValueError("no samples found")
    audit = {
        "schema": "task619-output-audit/1",
        "task_id": TASK_ID,
        "expected_commit": args.expected_commit,
        "sample_count": len(samples),
        "valid": True,
        "samples": samples,
    }
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("x", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)
            handle.write("\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
