#!/usr/bin/env python3
"""Audit generated Task 471 samples before Gate B evidence packaging."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata


REQUIRED_FILES = ["input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"]
LOCAL_PATH_PATTERNS = (
    re.compile(r"^[A-Za-z]:[\\/]"),
    re.compile(r"^/(Users|home|tmp)/"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_properties(path: Path) -> dict[str, Any]:
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("opencv-python is required for media audit") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    try:
        props = {
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()
    if min(props["width"], props["height"], props["num_frames"], props["fps"]) <= 0:
        raise ValueError(f"invalid video properties for {path}: {props}")
    return props


def mean_absdiff(input_path: Path, target_path: Path) -> float:
    import cv2
    import numpy as np

    input_capture = cv2.VideoCapture(str(input_path))
    target_capture = cv2.VideoCapture(str(target_path))
    diffs: list[float] = []
    try:
        while True:
            input_ok, input_frame = input_capture.read()
            target_ok, target_frame = target_capture.read()
            if not input_ok and not target_ok:
                break
            if input_ok != target_ok:
                raise ValueError("input and target decode to different frame counts")
            diffs.append(float(np.mean(cv2.absdiff(input_frame, target_frame))))
    finally:
        input_capture.release()
        target_capture.release()
    if not diffs:
        raise ValueError("no frames decoded")
    return float(np.mean(diffs))


def assert_no_local_paths(value: Any) -> None:
    if isinstance(value, dict):
        for item in value.values():
            assert_no_local_paths(item)
    elif isinstance(value, list):
        for item in value:
            assert_no_local_paths(item)
    elif isinstance(value, str):
        if any(pattern.search(value) for pattern in LOCAL_PATH_PATTERNS):
            raise ValueError(f"metadata contains local path: {value}")


def audit_sample(sample_dir: Path, expected_commit: str) -> dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"not a sample directory: {sample_dir}")
    present = sorted(p.name for p in sample_dir.iterdir() if p.is_file())
    if present != sorted(REQUIRED_FILES):
        raise ValueError(f"{sample_dir.name} must contain exactly {REQUIRED_FILES}")
    files = {
        name: {"bytes": (sample_dir / name).stat().st_size, "sha256": sha256_file(sample_dir / name)}
        for name in REQUIRED_FILES
    }
    if any(record["bytes"] <= 0 for record in files.values()):
        raise ValueError(f"{sample_dir.name} has an empty canonical file")

    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError(f"{sample_dir.name} prompt is empty")

    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    assert_no_local_paths(metadata)

    media = {
        "input": video_properties(sample_dir / "input_video.mp4"),
        "target": video_properties(sample_dir / "target_video.mp4"),
    }
    for role, props in media.items():
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if props[key] != declared[key]:
                raise ValueError(f"{sample_dir.name} {role}.{key} differs from metadata")
        if abs(float(props["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{sample_dir.name} {role}.fps differs from metadata")
    if media["input"] != media["target"]:
        raise ValueError(f"{sample_dir.name} input and target media properties differ")

    difference = mean_absdiff(sample_dir / "input_video.mp4", sample_dir / "target_video.mp4")
    if difference <= 0:
        raise ValueError(f"{sample_dir.name} target is byte-decodable identical to input")

    return {
        "sample_id": sample_dir.name,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
        "media": media,
        "mean_absdiff": difference,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sample_dirs = sorted(
        p for p in args.samples_root.iterdir() if p.is_dir() and p.name.startswith("Task_471_")
    )
    if not sample_dirs:
        raise SystemExit("no Task_471 sample directories found")
    records = [audit_sample(sample_dir, args.expected_commit) for sample_dir in sample_dirs]
    fingerprints = [record["fingerprint"] for record in records]
    if len(fingerprints) != len(set(fingerprints)):
        raise SystemExit("duplicate sample fingerprints")

    report = {
        "schema": "task471-local-sample-audit/1",
        "status": "PASS",
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "payload_bytes": sum(record["bytes"] for sample in records for record in sample["files"].values()),
        "expected_commit": args.expected_commit,
        "samples": records,
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
