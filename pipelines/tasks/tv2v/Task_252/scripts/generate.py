from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals", help="comma-separated sparse canonical ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-raw-verification", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.skip_raw_verification and not args.allow_dirty:
        parser.error("--skip-raw-verification is allowed only for a non-formal smoke run")
    if args.workers < 1 or args.workers > 8:
        parser.error("--workers must be between 1 and 8")

    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        text=True,
    )
    if dirty and not args.allow_dirty:
        raise SystemExit("formal Validation/Full generation requires a clean worktree")
    head = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    commit = args.pipeline_commit or head
    if not COMMIT_RE.fullmatch(commit):
        raise SystemExit("--pipeline-commit must be a full lowercase Git SHA")
    if not args.allow_dirty and commit != head:
        raise SystemExit("formal --pipeline-commit must equal clean Git HEAD")
    ordinals = (
        [int(value) for value in args.ordinals.split(",")]
        if args.ordinals
        else None
    )
    result = generate(
        raw_root=args.raw_root,
        source_inventory=args.source_inventory,
        output_root=args.output_dir,
        commit=commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
        verify_raw=not args.skip_raw_verification,
        workers=args.workers,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
