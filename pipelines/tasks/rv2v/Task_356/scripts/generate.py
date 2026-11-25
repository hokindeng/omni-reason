#!/usr/bin/env python3
"""Standard Task_356 Action Genome pipeline entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ.get("TASK356_RAW_ROOT", "/work/task356/raw")),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("TASK356_OUTPUT_ROOT", "/work/task356/output")),
    )
    parser.add_argument("--download-raw", action="store_true")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--source-video", action="append")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--formal", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = generate(
        repository_root=REPOSITORY_ROOT,
        raw_root=args.raw_root,
        output_root=args.output_root,
        download_raw=args.download_raw,
        formal=args.formal,
        num_samples=args.num_samples,
        source_videos=args.source_video,
    )
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.audit_output.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        except FileExistsError as error:
            raise ValueError(
                f"refusing to overwrite audit output: {args.audit_output}"
            ) from error
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
