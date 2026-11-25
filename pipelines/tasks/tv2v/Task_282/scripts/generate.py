#!/usr/bin/env python3
"""Generate deterministic real EPIC-KITCHENS-100 Task 282 samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.annotations import load_candidate_inventory
from src.pipeline.pipeline import generate_candidate, select_candidates
from src.pipeline.source import load_source_inventory
from src.pipeline.video import VideoResolver


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different audit: {path}")
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument(
        "--sample-index", type=non_negative, action="append", default=[]
    )
    parser.add_argument("--expected-commit")
    parser.add_argument(
        "--formal", action="store_true", help="Require a clean exact producing commit"
    )
    args = parser.parse_args()
    if not args.formal:
        parser.error("real-data generation requires --formal")

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit does not equal clean repository HEAD")
    inventory, candidates = load_candidate_inventory(args.candidate_inventory.resolve())
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        selected_indexes=args.sample_index,
    )
    source_inventory, source_objects = load_source_inventory(
        args.source_inventory.resolve(),
        expected_candidate_inventory_sha256=inventory["candidate_inventory_sha256"],
    )
    required_video_ids = {candidate.video_id for candidate in selected}
    if set(source_objects) != required_video_ids:
        raise ValueError(
            "source inventory must cover exactly the selected source videos"
        )
    expected_source_selection = {
        "candidate_indices": [candidate.index for candidate in selected],
        "sample_ids": [candidate.sample_id for candidate in selected],
    }
    if source_inventory.get("selection") != expected_source_selection:
        raise ValueError("source inventory selection differs from generation selection")
    resolver = VideoResolver(args.raw_root.resolve(), source_objects=source_objects)
    results = [
        generate_candidate(
            candidate,
            resolver=resolver,
            output_root=args.output_root.resolve(),
            commit=commit,
        )
        for candidate in selected
    ]
    fingerprints = [row["sample_fingerprint"] for row in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("generated samples contain duplicate logical fingerprints")
    audit = {
        "schema_version": "task282-generation-audit/1",
        "task": {
            "id": "Task_282",
            "name": "action_prediction_overlay",
            "modality": "v2v",
        },
        "formal": True,
        "generation_commit": commit,
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "source_inventory_sha256": source_inventory["source_inventory_sha256"],
        "candidate_count": len(candidates),
        "selected_clip_sample_count": len(selected),
        "selected_unique_source_video_count": len(
            {candidate.video_id for candidate in selected}
        ),
        "selected_action_clip_count": sum(
            candidate.action_clip_count for candidate in selected
        ),
        "selection": {
            "mode": (
                "first-n"
                if args.num_samples is not None
                else "explicit-indices"
                if args.sample_index
                else "full"
            ),
            "num_samples": args.num_samples,
            "candidate_indices": [candidate.index for candidate in selected],
            "sample_ids": [candidate.sample_id for candidate in selected],
        },
        "states": {
            state: sum(row["state"] == state for row in results)
            for state in ("generated", "verified-existing")
        },
        "results": results,
        "valid": True,
    }
    write_new(args.audit_output.resolve(), audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
