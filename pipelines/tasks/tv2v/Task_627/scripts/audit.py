#!/usr/bin/env python3
"""Independent formal-sample audit against publisher source frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import ImageChops, ImageStat

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.contracts import validate_sample
from src.pipeline.config import FRAME_COUNT, PROMPT
from src.pipeline.media import compose_bilateral, decode_window
from src.pipeline.source import build_candidates


def mean_absolute_error(left, right) -> float:
    if left.size != right.size:
        raise ValueError(f"image dimensions differ: {left.size} vs {right.size}")
    return sum(ImageStat.Stat(ImageChops.difference(left, right)).mean) / 3.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidates = {candidate.sample_id: candidate for candidate in build_candidates(args.source_root)}
    results = []
    fingerprints: set[str] = set()
    sample_dirs = sorted(path for path in args.sample_root.iterdir() if path.is_dir())
    if not sample_dirs:
        raise ValueError("sample root contains no sample directories")
    for sample_dir in sample_dirs:
        candidate = candidates.get(sample_dir.name)
        if candidate is None:
            raise ValueError(f"unexpected sample: {sample_dir.name}")
        metadata = validate_sample(sample_dir, args.expected_commit)
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8").rstrip("\n") != PROMPT:
            raise ValueError(f"prompt mismatch: {sample_dir.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        fingerprints.add(fingerprint)
        source_eye, _, _ = decode_window(candidate.episode.eye_video, candidate.start, FRAME_COUNT)
        source_left, _, _ = decode_window(candidate.episode.left_video, candidate.start, FRAME_COUNT)
        source_right, _, _ = decode_window(candidate.episode.right_video, candidate.start, FRAME_COUNT)
        output_input, _, _ = decode_window(sample_dir / "input_video.mp4", 0, FRAME_COUNT)
        output_target, _, _ = decode_window(sample_dir / "target_video.mp4", 0, FRAME_COUNT)
        input_mae = max(mean_absolute_error(expected, observed) for expected, observed in zip(source_eye, output_input, strict=True))
        target_mae = max(
            mean_absolute_error(compose_bilateral(left, right), observed)
            for left, right, observed in zip(source_left, source_right, output_target, strict=True)
        )
        if input_mae > 12.0 or target_mae > 12.0:
            raise ValueError(f"decoded source/output mismatch: {sample_dir.name}")
        results.append({"sample_id": sample_dir.name, "input_max_frame_mae": input_mae, "target_max_frame_mae": target_mae, "status": "PASS"})
    report = {
        "schema": "task627-audit-report/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "unique_fingerprints": len(fingerprints),
        "results": results,
        "status": "PASS",
    }
    if args.report.exists():
        raise FileExistsError(args.report)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "PASS", "samples": len(results)}, indent=2))


if __name__ == "__main__":
    main()
