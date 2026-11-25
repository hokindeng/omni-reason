#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TASK_ROOT), str(TASK_ROOT / "src")]

from core.base import validate_sample_directory  # noqa: E402
from pipeline.config import FPS, FRAME_COUNT, HEIGHT, TASK_FULL_ID, WIDTH  # noqa: E402
from pipeline.media import encode_video, progressive_frames, read_rgb, sha256_file  # noqa: E402
from pipeline.inference_cache import cache_key, read_transfer  # noqa: E402

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def decode(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if len(frames) != FRAME_COUNT or abs(fps - FPS) > 1e-6:
        raise ValueError(f"decode contract differs: {path}: frames={len(frames)}, fps={fps}")
    array = np.stack(frames)
    if array.shape != (FRAME_COUNT, HEIGHT, WIDTH, 3):
        raise ValueError(f"decoded geometry differs: {path}: {array.shape}")
    return array


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--transfer-cache", type=Path, required=True)
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.pipeline_commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    selection = json.loads(args.selection.read_text())
    rows = selection["samples"]
    results = []
    for row in rows:
        sample_id = f"{TASK_FULL_ID}_{row['ordinal']:09d}"
        root = args.validation_root / sample_id
        validation = validate_sample_directory(root, expected_commit=args.pipeline_commit)
        metadata = json.loads((root / "metadata.json").read_text())
        if metadata["source"]["sample_id"] != row["pair_id"]:
            raise ValueError(f"source pair drift: {sample_id}")
        reference = root / "reference" / "makeup.png"
        if sha256_file(reference) != row["reference_crop_sha256"]:
            raise ValueError(f"reference drift: {sample_id}")
        source_path = args.source_root / "images" / "crop512" / (row["source_id"] + ".png")
        if sha256_file(source_path) != row["source_crop_sha256"]:
            raise ValueError(f"source drift: {sample_id}")
        transfer_identity = {
            "producing_commit": args.pipeline_commit, "pair_id": row["pair_id"],
            "source_sha256": row["source_crop_sha256"],
            "reference_sha256": row["reference_crop_sha256"],
        }
        transfer = read_transfer(args.transfer_cache, transfer_identity)
        if transfer is None:
            raise ValueError(f"lossless ART result is missing: {sample_id}")
        transfer_png_sha = sha256_file(args.transfer_cache / (cache_key(transfer_identity) + ".png"))
        if metadata["optional"]["art_transfer_png_sha256"] != transfer_png_sha:
            raise ValueError(f"ART result digest drift: {sample_id}")
        with tempfile.TemporaryDirectory(prefix="task479-temporal-audit-") as directory:
            reconstructed = Path(directory) / "target_video.mp4"
            encode_video(reconstructed, progressive_frames(read_rgb(source_path), transfer))
            if sha256_file(reconstructed) != sha256_file(root / "target_video.mp4"):
                raise ValueError(f"complete target temporal reconstruction differs: {sample_id}")
        input_frames = decode(root / "input_video.mp4")
        target_frames = decode(root / "target_video.mp4")
        static_delta = float(np.abs(input_frames.astype(np.int16) - input_frames[0]).mean())
        start_delta = float(np.abs(target_frames[0].astype(np.int16) - input_frames[0].astype(np.int16)).mean())
        final_delta = float(np.abs(target_frames[-1].astype(np.int16) - input_frames[0].astype(np.int16)).mean())
        if static_delta > 0.15:
            raise ValueError(f"Input is not static: {sample_id}: {static_delta}")
        if start_delta > 2.0:
            raise ValueError(f"Target does not begin at Input: {sample_id}: {start_delta}")
        if final_delta < 1.0:
            raise ValueError(f"ART result is indistinguishable from Input: {sample_id}")
        points = [(205, 174), (353, 256), (256, 24), (256, 488)]
        trajectories = [target_frames[:, y, x].astype(np.float32) for y, x in points]
        temporal_change = [float(np.abs(values[1:] - values[:-1]).sum()) for values in trajectories]
        if not any(value > 10.0 for value in temporal_change):
            raise ValueError(f"Target has no visible temporal progression: {sample_id}")
        results.append(
            {
                **validation,
                "input_static_mean_abs_delta": static_delta,
                "target_start_mean_abs_delta": start_delta,
                "target_final_mean_abs_delta": final_delta,
                "temporal_probe_total_changes": temporal_change,
                "art_transfer_png_sha256": transfer_png_sha,
                "all_frame_target_reconstruction": "byte-identical",
            }
        )
    if len(results) != 8:
        raise ValueError("formal Gate B audit requires exactly eight samples")
    payload = {
        "schema": "task479-gate-b-validation-audit/1",
        "pipeline_commit": args.pipeline_commit,
        "sample_count": len(results),
        "payload_object_count": sum(row["payload_object_count"] for row in results),
        "samples": results,
        "valid": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
