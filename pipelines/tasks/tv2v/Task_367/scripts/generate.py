#!/usr/bin/env python3
"""Generate deterministic Task 367 four-file samples."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import GenerateOptions, PipelineError, generate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Task 367 canonical four-file samples.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--videos-root", required=True, type=Path)
    parser.add_argument("--visible-annotations", required=True, type=Path)
    parser.add_argument("--amodal-annotations", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--split", action="append", choices=("train", "test"), dest="split_filters")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--expected-commit")
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--rejections-path", type=Path)
    args = parser.parse_args()
    try:
        if args.num_samples is not None and args.sample_index:
            raise PipelineError("--num-samples and --sample-index are mutually exclusive")
        commit = resolve_clean_commit(ROOT.parents[2]) if args.formal else args.expected_commit
        if commit is None:
            import subprocess

            commit = subprocess.run(
                ["git", "-C", str(ROOT.parents[2]), "rev-parse", "HEAD"],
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
                videos_root=args.videos_root,
                visible_annotations=args.visible_annotations,
                amodal_annotations=args.amodal_annotations,
                splits_path=args.splits,
                output_root=args.output_root,
                allowed_splits=tuple(args.split_filters or ("train", "test")),
                limit=args.num_samples,
                sample_indices=tuple(args.sample_index),
                fail_fast=args.fail_fast,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                expected_commit=commit,
                source_inventory=args.source_inventory,
                formal=args.formal,
                rejections_path=args.rejections_path,
            ),
        )
    except (OSError, ValueError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.audit_output is not None:
        if args.audit_output.exists():
            print(f"ERROR: refusing to overwrite {args.audit_output}", file=sys.stderr)
            return 1
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["rejected"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
