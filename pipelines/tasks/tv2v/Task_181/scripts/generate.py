#!/usr/bin/env python3
"""Generate deterministic Task 181 YouTube-VIS category-counting samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, Task181Pipeline, YouTubeVISSource  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def non_negative_indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Official YouTube-VIS 2021 train instances.json",
    )
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument(
        "--frames-root",
        type=Path,
        help="Extracted official train tree containing JPEGImages",
    )
    frames.add_argument(
        "--frames-archive",
        type=Path,
        help="Official ZIP containing the train JPEGImages tree",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PIPELINE_ROOT / "output",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=non_negative_indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument(
        "--formal",
        action="store_true",
        help="Require a clean worktree and bind Metadata 1.2 to exact HEAD",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Inspect the deterministic candidate inventory without writing samples",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional no-overwrite inventory/run JSON path",
    )
    parser.add_argument(
        "--allow-fixture-counts",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if (
        not args.audit_only
        and args.num_samples is None
        and args.sample_indices is None
        and not args.all_samples
    ):
        parser.error(
            "generation requires --num-samples, --sample-indices, or --all-samples"
        )
    return args


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        annotations=args.annotations.resolve(),
        frames_root=(
            args.frames_root.resolve() if args.frames_root is not None else None
        ),
        frames_archive=(
            args.frames_archive.resolve() if args.frames_archive is not None else None
        ),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        formal=args.formal,
        require_official_counts=not args.allow_fixture_counts,
    )
    with YouTubeVISSource(
        annotations=config.annotations,
        frames_root=config.frames_root,
        frames_archive=config.frames_archive,
        require_official_counts=config.require_official_counts,
    ) as source:
        pipeline = Task181Pipeline(config, source)
        candidates = pipeline.candidates()
        report = pipeline.inventory_report()
        report["execution"] = {
            "formal": config.formal,
            "local_worktree_dirty": pipeline.local_dirty,
            "generation_commit": pipeline.generation_commit,
            "selected_candidate_indices": [],
            "selected_sample_ids": [],
        }
        if not args.audit_only:
            selected = pipeline.select(
                candidates,
                num_samples=args.num_samples,
                sample_indices=args.sample_indices,
                all_samples=args.all_samples,
            )
            report["execution"]["selected_candidate_indices"] = [
                candidate.index for candidate in selected
            ]
            report["execution"]["selected_sample_ids"] = [
                candidate.sample_id for candidate in selected
            ]
            results = pipeline.generate(selected)
            report["execution"]["results"] = [
                {key: value for key, value in result.items() if key != "output"}
                for result in results
            ]
            for result in results:
                print(
                    f"{result['status']}\t{result['sample_id']}\t"
                    f"{result['stable_key']}\t{result['output']}"
                )
        if args.report is not None:
            pipeline.write_report(args.report.resolve(), report)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
