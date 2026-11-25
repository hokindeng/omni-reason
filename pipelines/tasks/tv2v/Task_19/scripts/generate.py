#!/usr/bin/env python3
"""Generate isolated Task_19 events as after-to-before V2V samples."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.oops import (
    DEFAULT_MAX_AFTER_SECONDS,
    DEFAULT_MAX_BEFORE_SECONDS,
    DEFAULT_MIN_SEGMENT_SECONDS,
    DEFAULT_OUTPUT_FPS,
    PipelineError,
    PipelineOptions,
    Task19OopsPipeline,
)


def non_negative(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def positive(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def scene_cut_threshold(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed <= 1.0:
        raise argparse.ArgumentTypeError("must lie in (0, 1]")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Partition Oops! sources at hard cuts and separated annotation clusters, "
            "drop unannotated partitions, and emit isolated Task_19 after-to-before "
            "four-file V2V samples. Reviewed event windows override automatic "
            "partitioning. Does not download raw data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-root", required=True, type=Path,
                        help="extracted Oops! source tree containing video files")
    parser.add_argument("--manifest", required=True, action="append", type=Path,
                        help="annotation manifest (JSON/JSONL/CSV/TSV); event_id plus event start/end may optionally provide a reviewed single-event override")
    parser.add_argument("--split-file", action="append", type=Path, default=[],
                        help="optional split list (repeatable); official train.txt/val.txt are auto-read beside transition_times.json")
    parser.add_argument("--filtered-list", action="append", type=Path, default=[],
                        help="official filtered_vids.txt (or train_filtered.txt/val_filtered.txt); auto-discovered beside official manifests and required for official runs")
    parser.add_argument("--manual-review-list", action="append", type=Path, default=[],
                        help="human-observed continuous-shot exception list (JSON/JSONL/CSV/TSV); matching sources are deferred rather than auto-emitted")
    parser.add_argument("--manual-review-queue", type=Path, default=None,
                        help="new JSON path for the machine-readable human-review queue; defaults under output-root when --manual-review-list is supplied")
    parser.add_argument("--person-content-review-list", action="append", type=Path, default=[],
                        help="versioned JSON/JSONL/CSV/TSV source review list; each record needs person_content_disposition=retain_internal|exclude and review_version. Required for official media generation, optional for --plan-only")
    parser.add_argument("--output-root", type=Path, default=Path("data/validation"),
                        help="new versioned parent directory for Task_19_oops_reverse_video samples")
    parser.add_argument("--summary-path", type=Path, default=None,
                        help="new JSON path for the complete run summary; refuses to overwrite an existing file")
    parser.add_argument("--transition-unit", choices=("auto", "seconds", "frames", "normalized"),
                        default="auto",
                        help="unit for numeric transition annotations; auto uses field names and [0,1]")
    parser.add_argument("--min-segment-seconds", type=positive, default=DEFAULT_MIN_SEGMENT_SECONDS,
                        help="reject a sample if either resulting segment is shorter")
    parser.add_argument("--max-before-seconds", type=positive, default=DEFAULT_MAX_BEFORE_SECONDS,
                        help="optional cap retaining the transition-adjacent tail of before")
    parser.add_argument("--max-after-seconds", type=positive, default=DEFAULT_MAX_AFTER_SECONDS,
                        help="optional cap retaining the transition-adjacent head of after")
    parser.add_argument("--boundary-gap-seconds", type=non_negative, default=0.0,
                        help="optional gap centred on the annotated transition")
    parser.add_argument("--output-fps", type=positive, default=DEFAULT_OUTPUT_FPS,
                        help="constant output FPS for encoded samples")
    parser.add_argument("--scene-cut-threshold", type=scene_cut_threshold, default=0.25,
                        help="FFmpeg scene-score threshold for automatic hard-cut boundaries")
    parser.add_argument("--annotation-cluster-seconds", type=positive, default=2.0,
                        help="maximum gap between annotations treated as one event within a scene")
    parser.add_argument("--limit", type=int, default=None,
                        help="max manifest records to consider; useful for smoke tests")
    parser.add_argument("--resume", action="store_true",
                        help="leave existing sample directories untouched and skip them")
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop on the first invalid source record instead of recording a skip")
    parser.add_argument("--plan-only", action="store_true",
                        help="probe/partition/filter sources and report eligible-event counts without encoding media or creating sample directories")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        summary = Task19OopsPipeline(
            PipelineOptions(
                raw_root=args.raw_root,
                manifests=tuple(args.manifest),
                output_root=args.output_root,
                split_files=tuple(args.split_file),
                filtered_lists=tuple(args.filtered_list),
                manual_review_lists=tuple(args.manual_review_list),
                manual_review_queue=args.manual_review_queue,
                person_content_review_lists=tuple(args.person_content_review_list),
                transition_unit=args.transition_unit,
                min_segment_seconds=args.min_segment_seconds,
                max_before_seconds=args.max_before_seconds,
                max_after_seconds=args.max_after_seconds,
                boundary_gap_seconds=args.boundary_gap_seconds,
                output_fps=args.output_fps,
                scene_cut_threshold=args.scene_cut_threshold,
                annotation_cluster_seconds=args.annotation_cluster_seconds,
                limit=args.limit,
                resume=args.resume,
                fail_fast=args.fail_fast,
                plan_only=args.plan_only,
            )
        ).run()
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    rendered_summary = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    if args.summary_path is not None:
        try:
            args.summary_path.parent.mkdir(parents=True, exist_ok=True)
            with args.summary_path.open("x", encoding="utf-8") as handle:
                handle.write(rendered_summary)
                handle.write("\n")
        except OSError as exc:
            print(f"ERROR: cannot write summary {args.summary_path}: {exc}", file=sys.stderr)
            return 2
    print(rendered_summary)
    return 0 if args.plan_only or summary["written"] or summary["resumed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
