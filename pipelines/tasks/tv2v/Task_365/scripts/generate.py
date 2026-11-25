#!/usr/bin/env python3
"""Generate Task 365 samples from staged Something-Something V2 Raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.annotations import (  # noqa: E402
    build_candidate_inventory,
    canonical_sha256,
    candidates_from_inventory,
)
from src.pipeline.pipeline import generate_sample  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--candidate-inventory", type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    selectors = sum(
        bool(value)
        for value in (args.num_samples, args.sample_index, args.video_id, args.selection)
    )
    if selectors > 1:
        raise ValueError(
            "--num-samples, --sample-index, --video-id, and --selection are mutually exclusive"
        )
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.formal:
        if args.source_inventory is None:
            raise ValueError("--formal requires --source-inventory")
        if resolve_clean_commit(REPOSITORY_ROOT) != args.expected_commit:
            raise ValueError("--expected-commit differs from clean formal HEAD")
    if args.candidate_inventory is None:
        inventory = build_candidate_inventory(args.raw_root / "labels" / "labels")
    else:
        inventory = json.loads(args.candidate_inventory.read_text(encoding="utf-8"))
    candidates = candidates_from_inventory(
        inventory,
        enforce_counts=args.formal,
    )
    candidate_by_index = {candidate.index: candidate for candidate in candidates}
    selection_digest = None
    if args.selection is not None:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        rows = selection.get("samples")
        if (
            selection.get("schema_version") != "task-365-gate-b-selection/2"
            or selection.get("task")
            != {"id": "Task_365", "name": "clip_action_recognition_overlay"}
            or selection.get("candidate_inventory_sha256")
            != inventory.get("inventory_sha256")
            or not isinstance(rows, list)
            or not rows
        ):
            raise ValueError("selection identity or candidate inventory is invalid")
        indexes = []
        for order, row in enumerate(rows):
            if (
                not isinstance(row, dict)
                or row.get("order") != order
                or not isinstance(row.get("index"), int)
                or row["index"] not in candidate_by_index
            ):
                raise ValueError("selection row order/index is invalid")
            candidate = candidate_by_index[row["index"]]
            if (row.get("source_index"), row.get("video_id"), row.get("split")) != (
                candidate.source_index,
                candidate.video_id,
                candidate.split,
            ):
                raise ValueError("selection row differs from the frozen candidate")
            indexes.append(row["index"])
        selection_digest = canonical_sha256(selection)
    elif args.video_id:
        by_video_id = {candidate.video_id: candidate.index for candidate in candidates}
        missing = [video_id for video_id in args.video_id if video_id not in by_video_id]
        if missing:
            raise ValueError(f"video IDs are not eligible: {missing}")
        indexes = [by_video_id[video_id] for video_id in args.video_id]
    elif args.sample_index:
        indexes = args.sample_index
    elif args.num_samples is not None:
        indexes = [candidate.index for candidate in candidates[: args.num_samples]]
    else:
        indexes = [candidate.index for candidate in candidates]
    if any(index not in candidate_by_index for index in indexes):
        raise IndexError("sample index is outside the candidate inventory")
    if len(set(indexes)) != len(indexes):
        raise ValueError("sample indexes must be unique")
    results = [
        generate_sample(
            candidate_by_index[index],
            raw_root=args.raw_root,
            output_root=args.output_root,
            expected_commit=args.expected_commit,
            source_inventory=args.source_inventory,
            annotation_sha256=inventory.get("annotation_sha256"),
            formal=args.formal,
        )
        for index in indexes
    ]
    audit = {
        "schema_version": "task-365-generation-audit/1",
        "expected_commit": args.expected_commit,
        "formal": args.formal,
        "candidate_inventory_sha256": inventory.get("inventory_sha256"),
        "selection_sha256": selection_digest,
        "selected_indexes": indexes,
        "result_count": len(results),
        "results": results,
    }
    if args.audit_output is not None:
        if args.audit_output.exists():
            raise FileExistsError(f"refusing to overwrite {args.audit_output}")
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
