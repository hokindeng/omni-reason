#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import TaskPipeline


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 100 TV2V samples"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        help=(
            "Bounded cache for exact-version TUM archives and DROID HDF5/MP4 "
            "objects; absent objects are downloaded read-only from S3"
        ),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument(
        "--publish-uri",
        help="Versioned Validation run prefix or authorized canonical Final prefix",
    )
    parser.add_argument(
        "--generation-run-id",
        help="64-hex Generation Run Manifest ID required for Validation publishing",
    )
    parser.add_argument(
        "--allow-final-after-gate-b",
        action="store_true",
        help="Permit canonical Final only after the Gate B implementation merge",
    )
    parser.add_argument(
        "--approved-merge-sha",
        help="Clean merged dev commit required for canonical Final generation",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect the immutable source and deterministic candidate roster only",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional new report path; existing files are never overwritten",
    )
    args = parser.parse_args()
    values = {
        key: value
        for key, value in vars(args).items()
        if value is not None and key != "report"
    }
    result = TaskPipeline(values).run()
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")

if __name__ == "__main__":
    main()
