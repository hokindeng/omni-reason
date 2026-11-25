#!/usr/bin/env python3
"""Independent four-file, Metadata, media, and relationship audit for Task 278."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config
from src.pipeline.sample_io import validate_task_sample
from src.pipeline.sources import (
    build_candidates,
    create_s3_client,
    load_selection,
    load_sources,
    selection_episode_ids,
)


def _load_size_ceiling_exclusions(
    paths: list[Path],
    *,
    expected_commit: str,
) -> dict[str, dict[str, Any]]:
    exclusions: dict[str, dict[str, Any]] = {}
    required_exclusion_keys = {
        "reason",
        "allowed_common_qps",
        "input_video_bytes_at_final_qp",
        "target_video_bytes_at_final_qp",
        "per_video_size_ceiling_bytes",
    }
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        if (
            result.get("schema") != "task278-generation-result/1"
            or result.get("result") != "PASS"
            or result.get("producing_commit") != expected_commit
        ):
            raise ValueError(f"invalid or drifted generation result: {path}")
        records = result.get("records")
        if not isinstance(records, list):
            raise TypeError(f"generation result records are invalid: {path}")
        if any(not isinstance(record, dict) for record in records):
            raise TypeError(f"generation result record is not an object: {path}")
        excluded_records = [
            record
            for record in records
            if record.get("status") == "EXCLUDED_SIZE_CEILING"
        ]
        expected_counts = {
            "processed_candidate_count": len(records),
            "materialized_sample_count": len(records) - len(excluded_records),
            "excluded_size_ceiling_count": len(excluded_records),
        }
        if result.get("requested_candidate_count") != len(records) or result.get(
            "output_counts"
        ) != expected_counts:
            raise ValueError(f"generation result counts are invalid: {path}")
        for record in excluded_records:
            sample_id = record.get("sample_id")
            candidate_index = record.get("candidate_index")
            if (
                not isinstance(sample_id, str)
                or not sample_id
                or type(candidate_index) is not int
                or candidate_index < 0
            ):
                raise ValueError(f"invalid size-ceiling exclusion identity: {path}")
            if sample_id in exclusions:
                raise ValueError(f"duplicate size-ceiling exclusion: {sample_id}")
            exclusion = record.get("exclusion")
            if not isinstance(exclusion, dict) or set(exclusion) != (
                required_exclusion_keys
            ):
                raise ValueError(f"invalid size-ceiling exclusion: {sample_id}")
            input_bytes = exclusion["input_video_bytes_at_final_qp"]
            target_bytes = exclusion["target_video_bytes_at_final_qp"]
            if (
                exclusion["reason"] != "encoded-pair-exceeds-size-ceiling"
                or exclusion["allowed_common_qps"]
                != list(config.OUTPUT_QP_CANDIDATES)
                or exclusion["per_video_size_ceiling_bytes"]
                != config.OUTPUT_MAX_BYTES
                or type(input_bytes) is not int
                or type(target_bytes) is not int
                or min(input_bytes, target_bytes) <= 0
                or max(input_bytes, target_bytes) <= config.OUTPUT_MAX_BYTES
            ):
                raise ValueError(f"drifted size-ceiling exclusion: {sample_id}")
            if record.get("local_audit") is not None or record.get(
                "published_objects"
            ) != []:
                raise ValueError(f"excluded candidate has output evidence: {sample_id}")
            exclusions[sample_id] = record
    return exclusions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--raw-local-root", type=Path)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--generation-result",
        type=Path,
        action="append",
        default=[],
        help="Generation result containing any audited size-ceiling exclusions",
    )
    args = parser.parse_args()

    client = create_s3_client(args.aws_profile)
    selected_episode_ids = (
        selection_episode_ids(args.selection_file) if args.selection_file else None
    )
    sources, source_inventory_sha256 = load_sources(
        client=client,
        cache_root=args.cache_root / "raw",
        raw_local_root=args.raw_local_root,
        episode_ids=selected_episode_ids,
    )
    candidates, census = build_candidates(sources)
    if args.selection_file:
        selected = load_selection(args.selection_file, candidates)
    else:
        selected = [
            (candidate, "complete deterministic census") for candidate in candidates
        ]
    selected_by_id = {
        candidate.sample_id: candidate for candidate, _reason in selected
    }
    exclusions = _load_size_ceiling_exclusions(
        args.generation_result,
        expected_commit=args.expected_commit,
    )
    unknown_exclusions = sorted(set(exclusions) - set(selected_by_id))
    if unknown_exclusions:
        raise ValueError(
            f"generation results exclude unselected samples: {unknown_exclusions}"
        )
    for sample_id, record in exclusions.items():
        if record["candidate_index"] != selected_by_id[sample_id].index:
            raise ValueError(f"exclusion candidate identity drifted: {sample_id}")
    expected_dirs = set(selected_by_id) - set(exclusions)
    hidden_dirs = sorted(
        path.name
        for path in args.output_root.iterdir()
        if path.is_dir() and path.name.startswith(".")
    )
    if hidden_dirs:
        raise ValueError(f"partial or hidden sample directories remain: {hidden_dirs}")
    observed_dirs = {
        path.name
        for path in args.output_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    if observed_dirs != expected_dirs:
        raise ValueError(
            f"sample directory set mismatch: {sorted(observed_dirs ^ expected_dirs)}"
        )

    records = []
    total_bytes = 0
    for candidate, reason in selected:
        if candidate.sample_id in exclusions:
            if (args.output_root / candidate.sample_id).exists():
                raise ValueError(
                    f"excluded candidate has a sample directory: {candidate.sample_id}"
                )
            continue
        sample_dir = args.output_root / candidate.sample_id
        record = validate_task_sample(
            sample_dir,
            expected_commit=args.expected_commit,
            candidate=candidate,
        )
        total_bytes += sum(path.stat().st_size for path in sample_dir.iterdir())
        records.append({**record, "selection_reason": reason})
    audit = {
        "schema": "task278-local-audit/1",
        "result": "PASS",
        "expected_commit": args.expected_commit,
        "source_inventory_sha256": source_inventory_sha256,
        "candidate_count": census["candidate_count"],
        "selected_candidate_count": len(selected),
        "sample_count": len(records),
        "materialized_sample_count": len(records),
        "excluded_size_ceiling_count": len(exclusions),
        "four_file_count": len(records) * 4,
        "fully_decoded_video_count": len(records) * 2,
        "video_frame_count": len(records) * 2 * 81,
        "payload_bytes": total_bytes,
        "samples": records,
        "exclusions": [
            exclusions[candidate.sample_id]
            for candidate, _reason in selected
            if candidate.sample_id in exclusions
        ],
    }
    body = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
