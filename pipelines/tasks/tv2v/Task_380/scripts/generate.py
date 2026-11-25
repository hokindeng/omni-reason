#!/usr/bin/env python3
"""Generate deterministic Task 380 samples from extracted MARS v1.0 Raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.annotations import load_frame_labels  # noqa: E402
from src.pipeline.candidates import (  # noqa: E402
    discover_recordings,
    load_candidate_inventory,
    select_candidates,
)
from src.pipeline.pipeline import (  # noqa: E402
    generate_sample,
    source_member_identities,
)
from src.pipeline.pose import load_pose  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--index", action="append", type=int, default=[])
    parser.add_argument("--expected-commit")
    parser.add_argument("--s3-inventory", type=Path)
    parser.add_argument("--candidate-inventory", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.num_samples is not None and args.index:
        parser.error("use either --num-samples or repeated --index")
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.formal:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.expected_commit and args.expected_commit != commit:
            raise ValueError("--expected-commit differs from clean repository HEAD")
        if args.s3_inventory is None:
            raise ValueError("formal generation requires --s3-inventory")
        if args.candidate_inventory is None:
            raise ValueError("formal generation requires --candidate-inventory")
    else:
        commit = args.expected_commit or "0" * 40
    candidates, inventory = discover_recordings(args.raw_root)
    if args.candidate_inventory:
        candidates, candidate_inventory = load_candidate_inventory(
            args.candidate_inventory,
            expected_raw_inventory_sha256=inventory["inventory_sha256"],
        )
        candidate_inventory_sha256 = candidate_inventory["candidate_inventory_sha256"]
    else:
        candidate_inventory_sha256 = None
    if args.index:
        selected = select_candidates(candidates, args.index)
    elif args.num_samples is not None:
        selected = candidates[: args.num_samples]
    else:
        selected = candidates
    if args.dry_run:
        summary = {
            "status": "dry-run",
            "inventory_sha256": inventory["inventory_sha256"],
            "candidate_count": len(candidates),
            "post_pose_qc": args.candidate_inventory is not None,
            "candidate_inventory_sha256": candidate_inventory_sha256,
            "selected_count": len(selected),
            "selected_indexes": [candidate.index for candidate in selected],
        }
        print(json.dumps(summary, indent=2))
        return 0
    results = []
    cache_key = None
    pose_payload = None
    labels = None
    identities = None
    for candidate in selected:
        if candidate.recording_key != cache_key:
            pose_payload = load_pose(args.raw_root / candidate.pose_relative_path)
            labels = load_frame_labels(
                args.raw_root / candidate.annotation_relative_path,
                candidate.source_seq_frames,
            )
            identities = source_member_identities(candidate, args.raw_root)
            cache_key = candidate.recording_key
        results.append(
            generate_sample(
                candidate,
                raw_root=args.raw_root,
                output_root=args.output_root,
                expected_commit=commit,
                member_identities=identities,
                pose_payload=pose_payload,
                frame_labels=labels,
                s3_inventory=args.s3_inventory,
                formal=args.formal,
            )
        )
    report = {
        "schema_version": "task-380-generation-report/1",
        "pipeline_commit": commit,
        "formal": args.formal,
        "source_inventory_sha256": inventory["inventory_sha256"],
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "selected_indexes": [candidate.index for candidate in selected],
        "result_count": len(results),
        "results": results,
    }
    if args.report:
        if args.report.exists():
            raise FileExistsError(f"refusing to overwrite {args.report}")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
