#!/usr/bin/env python3
"""Generate a deterministic first-N Validation cohort from the canonical subset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.pipeline import generate


def _repository_root(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError("generator is not inside a Git worktree")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--settings-root",
        type=Path,
        required=True,
        help="directory extracted from the canonical settings.zip",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--num-samples",
        type=int,
        help="generate the deterministic first N candidates (default: all)",
    )
    args = parser.parse_args()
    repository_root = _repository_root(TASK_ROOT)
    pipeline_commit = resolve_clean_commit(repository_root)
    result = generate(
        args.source_root.resolve(),
        args.output_root.resolve(),
        pipeline_commit,
        settings_root=args.settings_root.resolve(),
        num_samples=args.num_samples,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
