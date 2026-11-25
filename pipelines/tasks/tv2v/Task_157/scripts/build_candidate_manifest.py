#!/usr/bin/env python3
"""Build the complete deterministic Task 157 candidate manifest from frozen Raw."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import DERIVATION_RULE_VERSION  # noqa: E402
from src.pipeline.contact import assess_intervals_file, load_json  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    cache_paths,
    canonical_file_sha256,
    load_source_inventory,
    obtain_asset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download-raw", action="store_true")
    parser.add_argument("--aws-profile")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def _assess_record(arguments: tuple[Any, Path, bool, str | None]) -> list[Any]:
    record, raw_cache, download_raw, aws_profile = arguments
    paths = cache_paths(raw_cache, record)
    sparse_path = obtain_asset(
        record.sparse_annotations,
        paths["sparse_annotations"],
        download_raw=download_raw,
        profile=aws_profile,
    )
    dense_path = obtain_asset(
        record.dense_annotations,
        paths["dense_annotations"],
        download_raw=download_raw,
        profile=aws_profile,
    )
    return assess_intervals_file(load_json(sparse_path), dense_path)


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    records = load_source_inventory(args.source_inventory)
    candidates = []
    rejection_counts: Counter[str] = Counter()
    assessed_count = 0
    eligible_frames = 0
    source_summaries = []
    work = [
        (record, args.raw_cache, args.download_raw, args.aws_profile)
        for record in records
    ]
    if args.workers == 1:
        results = map(_assess_record, work)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=args.workers)
        results = executor.map(_assess_record, work)
    try:
        for record, assessments in zip(records, results, strict=True):
            assessed_count += len(assessments)
            eligible = [item for item in assessments if item.eligible]
            eligible_frames += sum(item.frame_count for item in eligible)
            for item in assessments:
                rejection_counts.update(item.rejection_reasons)
            source_summaries.append(
                {
                    "split": record.split,
                    "video_id": record.video_id,
                    "assessed_intervals": len(assessments),
                    "eligible_intervals": len(eligible),
                }
            )
            for item in eligible:
                component_counts = list(item.frame_entity_components.values())
                candidates.append(
                    {
                        "index": len(candidates),
                        "candidate_id": (
                            f"{record.video_id}/{item.interpolation_id}/"
                            f"{item.start_frame}-{item.end_frame}"
                        ),
                        "split": record.split,
                        "video_id": record.video_id,
                        "interpolation_id": item.interpolation_id,
                        "subsequence_id": item.subsequence,
                        "start_frame": item.start_frame,
                        "end_frame": item.end_frame,
                        "frame_count": item.frame_count,
                        "left_state_kind": item.left_state.kind,
                        "right_state_kind": item.right_state.kind,
                        "left_contact_name": (
                            item.left_state.contact.name
                            if item.left_state.contact is not None
                            else None
                        ),
                        "right_contact_name": (
                            item.right_state.contact.name
                            if item.right_state.contact is not None
                            else None
                        ),
                        "has_on_hand_glove": bool(
                            item.left_state.on_hand_gloves
                            or item.right_state.on_hand_gloves
                        ),
                        "min_object_component_count": min(component_counts),
                        "max_object_component_count": max(component_counts),
                        "object_component_count_changed": (
                            min(component_counts) != max(component_counts)
                        ),
                    }
                )
            print(
                f"assessed {len(source_summaries)}/{len(records)} source videos",
                flush=True,
            )
    finally:
        if executor is not None:
            executor.shutdown()
    report = {
        "schema_version": "task157-candidate-manifest/1",
        "derivation_rule_version": DERIVATION_RULE_VERSION,
        "source_inventory_sha256": canonical_file_sha256(args.source_inventory),
        "order": "split train then val, video_id lexical, sparse start frame, interpolation_id",
        "summary": {
            "source_videos": len(records),
            "assessed_intervals": assessed_count,
            "eligible_intervals": len(candidates),
            "eligible_frames_including_anchors": eligible_frames,
            "rejection_counts": dict(sorted(rejection_counts.items())),
        },
        "sources": source_summaries,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
