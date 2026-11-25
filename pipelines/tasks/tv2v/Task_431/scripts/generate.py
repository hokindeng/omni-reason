#!/usr/bin/env python3
"""Task 431 source preflight entry point; real generation remains fail closed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import plan_generation  # noqa: E402
from src.pipeline.generation import (  # noqa: E402
    GenerationError,
    generate_from_trusted_sources,
)


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_integer)
    selection.add_argument("--ordinals", help="comma-separated ascending canonical ordinals")
    parser.add_argument("--gaze-archive", type=Path)
    parser.add_argument("--source-video-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and args.census is None:
        parser.error("real generation requires --census")
    ordinals = None
    if args.ordinals is not None:
        try:
            ordinals = tuple(int(value) for value in args.ordinals.split(","))
        except ValueError:
            parser.error("--ordinals requires non-empty comma-separated integers")
    try:
        result = plan_generation(args.census, args.num_samples, ordinals=ordinals)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.dry_run:
        return
    if result["status"] != "READY_GATE_B_GENERATION":
        raise SystemExit(
            "real generation remains fail closed: " + str(result["status"])
        )
    missing = [
        name
        for name, value in (
            ("--gaze-archive", args.gaze_archive),
            ("--source-video-root", args.source_video_root),
            ("--output-root", args.output_root),
        )
        if value is None
    ]
    if missing:
        parser.error("real generation requires " + ", ".join(missing))
    try:
        generation = generate_from_trusted_sources(
            args.census,
            args.gaze_archive,
            args.source_video_root,
            args.output_root,
            num_samples=args.num_samples,
            ordinals=ordinals,
        )
    except (GenerationError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(generation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
