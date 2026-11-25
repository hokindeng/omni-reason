#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.full import FULL_SPLITS, build_full_census, census_split


def main() -> None:
    parser = argparse.ArgumentParser()
    for split in FULL_SPLITS:
        parser.add_argument(f"--{split}-root", type=Path, required=True)
        parser.add_argument(f"--{split}-manifest", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing census: {args.output}")
    dirty = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    if not args.allow_dirty and dirty:
        raise SystemExit("formal census requires a clean worktree")
    head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if args.pipeline_commit != head:
        raise SystemExit("--pipeline-commit must equal clean git HEAD")
    reports = {}
    def progress(split: str, completed: int, total: int) -> None:
        print(
            f"census {split}: {completed}/{total} ({completed / total:.1%})",
            file=sys.stderr,
            flush=True,
        )

    for split in FULL_SPLITS:
        reports[split] = census_split(
            split=split,
            raw_root=getattr(args, f"{split}_root"),
            raw_manifest_path=getattr(args, f"{split}_manifest"),
            progress=progress,
        )
    census = build_full_census(reports, args.pipeline_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(census, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "FULL_CENSUS_FROZEN",
                "publisher_plot_count": census["publisher_plot_count"],
                "eligible_count": census["eligible_count"],
                "excluded_count": census["excluded_count"],
                "census_sha256": census["identity"]["census_sha256"],
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
