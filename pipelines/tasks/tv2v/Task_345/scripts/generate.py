#!/usr/bin/env python3
"""Generate deterministic Task 345 samples from a complete inventory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.inventory import load_inventory  # noqa: E402
from src.pipeline.media import SourceResolver  # noqa: E402
from src.pipeline.pipeline import generate_candidate, select_candidates  # noqa: E402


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
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument("--sample-index", type=non_negative, action="append", default=[])
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if not args.formal:
        parser.error("real-data generation requires --formal")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit differs from clean repository HEAD")
    inventory, candidates = load_inventory(args.candidate_inventory.resolve())
    selected = select_candidates(candidates, num_samples=args.num_samples,
                                 selected_indexes=args.sample_index)
    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    resolver = SourceResolver(raw_root)
    results = [
        generate_candidate(
            candidate, resolver=resolver, output_root=output_root, commit=commit,
        )
        for candidate in selected
    ]
    fingerprints = [item["sample_fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("generated samples contain duplicate logical fingerprints")
    audit = {
        "schema_version": "task345-generation-audit/1",
        "task": {"id": "Task_345", "name": "activitynet_caption_guided_event_clip_extraction", "modality": "v2v"},
        "formal": True, "generation_commit": commit,
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "candidate_count": len(candidates),
        "selection": {"candidate_indices": [item.index for item in selected],
                      "sample_ids": [item.sample_id for item in selected]},
        "states": {state: sum(row["state"] == state for row in results)
                   for state in ("generated", "verified-existing")},
        "results": results, "valid": True,
    }
    write_new(args.audit_output.resolve(), audit)
    print(json.dumps({key: audit[key] for key in (
        "schema_version", "generation_commit", "candidate_inventory_sha256",
        "candidate_count", "selection", "states", "valid",
    )}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, subprocess.CalledProcessError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
