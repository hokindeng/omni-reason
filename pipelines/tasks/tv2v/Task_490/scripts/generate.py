#!/usr/bin/env python3
"""Standard entry point for Task 490 IndEgo generation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate


def resolve_git_commit(repository_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.strip() or "failed to resolve git commit")
    commit = proc.stdout.strip()
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise SystemExit(f"invalid git commit: {commit}")
    return commit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=TASK_ROOT / "generated_samples")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument(
        "--candidate-indices",
        help=(
            "optional 1-based selection in the sorted matched census, "
            "comma-separated; omit for the first num-samples/full run"
        ),
    )
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    repository_root = TASK_ROOT.parents[2]
    pipeline_commit = args.pipeline_commit or resolve_git_commit(repository_root)
    candidate_indices = None
    if args.candidate_indices:
        try:
            candidate_indices = [int(value) for value in args.candidate_indices.split(",") if value]
        except ValueError as exc:
            raise SystemExit("--candidate-indices must be comma-separated integers") from exc
    generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        num_samples=args.num_samples,
        pipeline_commit=pipeline_commit,
        overwrite=args.overwrite,
        candidate_indices=candidate_indices,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
