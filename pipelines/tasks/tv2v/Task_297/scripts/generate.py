#!/usr/bin/env python3
"""Standard Task 297 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--hand-contours-zip", type=Path, required=True)
    parser.add_argument("--endpoint-masks-zip", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", type=int, action="append")
    parser.add_argument("--audit-output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--formal", action="store_true")
    mode.add_argument("--allow-dirty-local", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = generate(
        repository_root=REPOSITORY_ROOT,
        candidate_inventory=args.candidate_inventory,
        video_root=args.video_root,
        hand_contours_zip=args.hand_contours_zip,
        endpoint_masks_zip=args.endpoint_masks_zip,
        output_root=args.output_root,
        formal=args.formal,
        num_samples=args.num_samples,
        sample_indexes=args.sample_index,
    )
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
