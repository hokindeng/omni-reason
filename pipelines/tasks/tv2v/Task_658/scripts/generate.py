#!/usr/bin/env python3
"""Generate or safely resume canonical Task 658 samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit
from src.pipeline.pipeline import GenerateOptions, PipelineError, generate_dataset
from src.pipeline.source import write_json


def _head() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", required=True, type=Path)
    parser.add_argument("--candidate-summary", type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        commit = (
            resolve_clean_commit(REPOSITORY_ROOT)
            if args.formal
            else (args.expected_commit or _head())
        )
        if args.expected_commit is not None and commit != args.expected_commit:
            raise PipelineError("--expected-commit differs from producing HEAD")
        summary = generate_dataset(
            args.candidate_inventory,
            GenerateOptions(
                raw_root=args.raw_root,
                output_root=args.output_root,
                expected_commit=commit,
                limit=args.num_samples,
                sample_indices=tuple(args.sample_index),
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                formal=args.formal,
                candidate_summary=args.candidate_summary,
                fail_fast=args.fail_fast,
            ),
        )
        if args.report is not None:
            write_json(args.report, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if summary["rejected"] == 0 else 1
    except (
        OSError,
        ValueError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
