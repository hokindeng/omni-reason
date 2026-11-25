#!/usr/bin/env python3
"""Standard Task 284 generation entrypoint."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import TaskPipeline  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Task 284 RV2V samples")
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--carry-forward-root", type=Path,
        help="immutable prior local output root bound by the carry-forward manifest",
    )
    parser.add_argument("--carry-forward-manifest", type=Path)
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument(
        "--workers", type=positive_int, default=1,
        help="parallel local sample encoders; publication remains in canonical order",
    )
    parser.add_argument("--publish-uri")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--allow-final-after-gate-b", action="store_true")
    parser.add_argument("--approved-merge-sha")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    values = {key: value for key, value in vars(args).items()
              if value is not None and key != "report"}
    rendered = json.dumps(TaskPipeline(values).run(), indent=2, ensure_ascii=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
