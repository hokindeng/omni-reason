#!/usr/bin/env python3
"""Prove two Task 615 sample roots are byte-identical."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import sha256_file
from src.pipeline.config import DEFAULT_CONFIG, TASK_ID, TASK_NAME
from src.pipeline.pipeline import PipelineError

CANONICAL_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


def _sample_directories(root: Path) -> list[Path]:
    if not root.is_dir() or root.is_symlink():
        raise PipelineError(f"sample root is missing or unsafe: {root}")
    directories = sorted(path for path in root.iterdir() if path.is_dir())
    if any(path.is_symlink() for path in directories):
        raise PipelineError(f"sample root contains a symlinked directory: {root}")
    return directories


def _write_create_only(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except Exception:
        path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-root", required=True, type=Path)
    parser.add_argument("--right-root", required=True, type=Path)
    parser.add_argument("--expected-count", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if (
            args.expected_count <= 0
            or args.expected_count > DEFAULT_CONFIG.primary_count
        ):
            raise PipelineError("--expected-count is outside the primary sample range")
        left = _sample_directories(args.left_root)
        right = _sample_directories(args.right_root)
        left_ids = [path.name for path in left]
        right_ids = [path.name for path in right]
        if left_ids != right_ids or len(left_ids) != args.expected_count:
            raise PipelineError("sample IDs or expected sample count differ")
        for sample_id in left_ids:
            expected_names = set(CANONICAL_FILES)
            left_directory = args.left_root / sample_id
            right_directory = args.right_root / sample_id
            for directory in (left_directory, right_directory):
                names = {path.name for path in directory.iterdir()}
                if names != expected_names:
                    raise PipelineError(f"canonical files differ: {directory}")
            for filename in CANONICAL_FILES:
                left_path = left_directory / filename
                right_path = right_directory / filename
                if left_path.stat().st_size != right_path.stat().st_size or sha256_file(
                    left_path
                ) != sha256_file(right_path):
                    raise PipelineError(
                        f"byte reproduction differs: {sample_id}/{filename}"
                    )
        report = {
            "schema": "task-615-byte-reproduction/1",
            "task": f"{TASK_ID}_{TASK_NAME}",
            "result": "PASS",
            "sample_count": len(left_ids),
            "object_count": len(left_ids) * len(CANONICAL_FILES),
            "first_sample_id": left_ids[0],
            "last_sample_id": left_ids[-1],
        }
        _write_create_only(args.output, report)
    except (OSError, ValueError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
