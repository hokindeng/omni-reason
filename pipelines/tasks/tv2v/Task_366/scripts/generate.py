#!/usr/bin/env python3
"""Generate local Task 366 four-file samples from a frozen selection."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def current_commit() -> str:
    commit = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError("repository HEAD is not a full lowercase commit")
    return commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-file",
        type=Path,
        help=(
            "Frozen JSON selection or full candidate inventory; default is "
            "<cache-dir>/task366-candidate-inventory.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/tmp/task366-frame-aligned-hand-skeleton-overlay"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "task366-interhand-overlay",
    )
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument(
        "--root-prefix",
        default=(
            "raw/2026-08-28_tv2v-rv2v-candidates/"
            "08_InterHand2.6M-30fps/extracted"
        ),
    )
    parser.add_argument("--profile", default="engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=positive_int, default=12)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    parser.add_argument(
        "--pipeline-commit",
        help="Explicit commit permitted only with --allow-dirty-local",
    )
    parser.add_argument(
        "--allow-dirty-local",
        action="store_true",
        help="Local engineering test only; forbidden for Validation or Final",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Compatibility no-op; generation never writes to S3",
    )
    args = parser.parse_args()
    if args.selection_file is None:
        args.selection_file = args.cache_dir / "task366-candidate-inventory.json"
    if not args.selection_file.is_file():
        parser.error(
            f"selection inventory not found: {args.selection_file}; run "
            "scripts/build_candidate_inventory.py first or pass --selection-file"
        )
    if not args.ffmpeg or not args.ffprobe:
        parser.error("ffmpeg and ffprobe are required")
    if args.pipeline_commit and not args.allow_dirty_local:
        parser.error("--pipeline-commit requires --allow-dirty-local")
    if args.allow_dirty_local:
        pipeline_commit = args.pipeline_commit or current_commit()
    else:
        if args.pipeline_commit:
            parser.error("formal commit override is forbidden")
        from core import resolve_clean_commit

        pipeline_commit = resolve_clean_commit(REPOSITORY_ROOT)

    from src.pipeline import TaskPipeline

    config = {
        "selection_file": args.selection_file,
        "output_root": args.output_root,
        "cache_dir": args.cache_dir,
        "pipeline_commit": pipeline_commit,
        "num_samples": args.num_samples,
        "bucket": args.bucket,
        "root_prefix": args.root_prefix,
        "profile": args.profile,
        "region": args.region,
        "workers": args.workers,
        "ffmpeg": args.ffmpeg,
        "ffprobe": args.ffprobe,
    }
    outputs = TaskPipeline(config).run()
    print(f"Generated, resumed, or validated {len(outputs)} sample(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
