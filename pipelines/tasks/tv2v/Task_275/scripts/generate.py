#!/usr/bin/env python3
"""Standard entrypoint for Task 275 real-RGB video continuation."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import TaskPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Task 275 adjacent 81-to-81 RGB continuations"
    )
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--publish-uri")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    values = {key: value for key, value in vars(args).items() if value is not None and key != "report"}
    result = json.dumps(TaskPipeline(values).run(), indent=2, ensure_ascii=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
