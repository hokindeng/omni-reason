#!/usr/bin/env python3
"""Generate deterministic Task 279 local Pilot or formal samples."""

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
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import generate_candidate  # noqa: E402
from src.pipeline.selection import load_candidate_inventory, select_candidates  # noqa: E402
from src.pipeline.source import audit_source, load_source_inventory  # noqa: E402


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing audit symlink: {path}")
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different audit: {path}")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hdf5", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument("--sample-index", type=non_negative, action="append", default=[])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-preflight", action="store_true")
    mode.add_argument("--formal", action="store_true")
    parser.add_argument("--expected-commit")
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit does not equal clean repository HEAD")
    source_inventory = None
    candidate_inventory = None
    if args.formal:
        if args.candidate_inventory is None or args.source_inventory is None:
            parser.error("--formal requires --candidate-inventory and --source-inventory")
        candidate_inventory = load_candidate_inventory(
            args.candidate_inventory.resolve(), require_formal=True
        )
        source_inventory = load_source_inventory(args.source_inventory.resolve())
    elif args.candidate_inventory is not None or args.source_inventory is not None:
        parser.error("formal inventories are accepted only with --formal")
    source_audit = audit_source(args.source_hdf5.resolve(), args.annotation.resolve())
    selected = select_candidates(
        num_samples=args.num_samples,
        indexes=args.sample_index,
    )
    results = [
        generate_candidate(
            candidate,
            source_hdf5=args.source_hdf5.resolve(),
            annotation_path=args.annotation.resolve(),
            output_root=args.output_root.resolve(),
            commit=commit,
            source_inventory=source_inventory,
        )
        for candidate in selected
    ]
    fingerprints = [row["sample_fingerprint"] for row in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("generated samples contain duplicate fingerprints")
    audit = {
        "schema_version": "task279-generation-audit/1",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "formal": args.formal,
        "scope": (
            candidate_inventory["scope"]
            if candidate_inventory is not None
            else "single-episode-overlapping-local-preflight"
        ),
        "generation_commit": commit,
        "candidate_inventory_sha256": (
            candidate_inventory["candidate_inventory_sha256"]
            if candidate_inventory is not None
            else None
        ),
        "source_inventory_sha256": (
            source_inventory.source_inventory_sha256
            if source_inventory is not None
            else None
        ),
        "source_audit": source_audit.safe_record(),
        "selection": {
            "mode": (
                "first-n"
                if args.num_samples is not None
                else "explicit-indexes"
                if args.sample_index
                else "all-frozen-pilot-candidates"
            ),
            "candidate_indexes": [candidate.index for candidate in selected],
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
