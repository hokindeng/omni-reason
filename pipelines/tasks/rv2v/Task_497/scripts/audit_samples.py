#!/usr/bin/env python3
"""Independent all-frame structural audit plus bounded motion/appearance checks."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline import probe_video, validate_task_sample


def selected_frame_metrics(video, frame_count):
    indices = sorted({0, frame_count // 2, frame_count - 1})
    expression = "+".join(f"eq(n\\,{index})" for index in indices)
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video),
        "-vf", f"select='{expression}',scale=64:64", "-fps_mode", "passthrough",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    frame_bytes = 64 * 64 * 3
    if len(raw) != len(indices) * frame_bytes:
        raise ValueError(f"Did not decode selected frames: {video}")
    frames = [raw[index * frame_bytes:(index + 1) * frame_bytes] for index in range(len(indices))]
    hashes = [hashlib.md5(frame, usedforsecurity=False).hexdigest() for frame in frames]
    differences = []
    for left, right in ((0, 1), (1, 2), (0, 2)):
        differences.append(sum(abs(a - b) for a, b in zip(frames[left], frames[right])) / frame_bytes)
    return hashes, differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for sample in sorted(path for path in args.samples.iterdir() if path.is_dir()):
        try:
            metadata = validate_task_sample(sample, args.expected_commit)
            input_info = probe_video(sample / "input_video.mp4")
            target_info = probe_video(sample / "target_video.mp4")
            input_hashes, input_mad = selected_frame_metrics(sample / "input_video.mp4", input_info["num_frames"])
            target_hashes, target_mad = selected_frame_metrics(sample / "target_video.mp4", target_info["num_frames"])
            if len(set(input_hashes)) < 2 or len(set(target_hashes)) < 2:
                raise ValueError("Selected frames do not demonstrate visible temporal change")
            reference_hashes = [asset["sha256"] for asset in metadata["reference"]["assets"]]
            if len(set(reference_hashes)) != 3:
                raise ValueError("Static appearance views are byte-identical")
            result = {
                "sample_id": sample.name,
                "status": "PASS",
                "asset_id": metadata["optional"]["asset_id"],
                "category": metadata["optional"]["category"],
                "frames": target_info["num_frames"],
                "fps": target_info["fps"],
                "input_selected_frame_md5": input_hashes,
                "target_selected_frame_md5": target_hashes,
                "input_selected_frame_mean_absolute_differences": input_mad,
                "target_selected_frame_mean_absolute_differences": target_mad,
                "target_motion_mad_max": max(target_mad),
                "reference_sha256": reference_hashes,
                "metadata_sha256": hashlib.sha256((sample / "metadata.json").read_bytes()).hexdigest(),
            }
        except Exception as error:
            result = {"sample_id": sample.name, "status": "FAIL", "error": str(error)}
        results.append(result)
    report = {
        "schema": "task497-machine-pilot-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "pass_count": sum(item["status"] == "PASS" for item in results),
        "fail_count": sum(item["status"] == "FAIL" for item in results),
        "checks": "Metadata/reference byte identity, exact canonical segment decode, minimum-10/long-source 81-plus-tail partition policy, input-target timeline, selected-frame motion and mean absolute differences, distinct static appearance views",
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("sample_count", "pass_count", "fail_count")}, indent=2))
    return 1 if report["fail_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
