#!/usr/bin/env python3
"""Generate deterministic Task 370 canonical four-file samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import GenerateOptions, PipelineError, generate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Task 370 canonical samples.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--split", action="append", choices=("train", "test"), dest="splits")
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    try:
        if args.num_samples is not None and args.sample_index:
            raise PipelineError("--num-samples and --sample-index are mutually exclusive")
        repository_root = ROOT.parents[2]
        if args.formal:
            commit = resolve_clean_commit(repository_root)
        elif args.expected_commit:
            commit = args.expected_commit
        else:
            commit = subprocess.run(
                ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
        if args.expected_commit is not None and commit != args.expected_commit:
            raise PipelineError("--expected-commit differs from the clean formal HEAD")
        summary = generate_dataset(
            args.manifest,
            GenerateOptions(
                raw_root=args.raw_root,
                output_root=args.output_root,
                expected_commit=commit,
                source_inventory=args.source_inventory,
                formal=args.formal,
                limit=args.num_samples,
                sample_indices=tuple(args.sample_index),
                allowed_splits=tuple(args.splits or ("train", "test")),
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                fail_fast=args.fail_fast,
            ),
        )
        if args.audit_output is not None:
            if args.audit_output.exists():
                raise FileExistsError(f"refusing to overwrite {args.audit_output}")
            args.audit_output.parent.mkdir(parents=True, exist_ok=True)
            args.audit_output.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError, subprocess.SubprocessError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["rejected"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
