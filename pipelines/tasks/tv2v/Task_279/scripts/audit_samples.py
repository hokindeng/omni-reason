#!/usr/bin/env python3
"""Independently audit Task 279 sample directories against exact source identity."""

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
from src.pipeline.models import CANDIDATES  # noqa: E402
from src.pipeline.pipeline import validate_sample_dir  # noqa: E402
from src.pipeline.selection import load_candidate_inventory  # noqa: E402
from src.pipeline.source import load_source_inventory  # noqa: E402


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
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit does not equal clean repository HEAD")
    candidate_inventory = None
    source_inventory = None
    if args.formal:
        if args.candidate_inventory is None or args.source_inventory is None:
            parser.error("--formal requires --candidate-inventory and --source-inventory")
        candidate_inventory = load_candidate_inventory(
            args.candidate_inventory.resolve(), require_formal=True
        )
        source_inventory = load_source_inventory(args.source_inventory.resolve())
    elif args.candidate_inventory is not None or args.source_inventory is not None:
        parser.error("formal inventories are accepted only with --formal")
    by_id = {candidate.sample_id: candidate for candidate in CANDIDATES}
    entries = sorted(args.sample_root.resolve().iterdir(), key=lambda item: item.name)
    if not entries or any(not item.is_dir() or item.is_symlink() for item in entries):
        raise ValueError("sample root must contain only real sample directories")
    results = []
    for directory in entries:
        candidate = by_id.get(directory.name)
        if candidate is None:
            raise ValueError(f"unknown sample directory: {directory.name}")
        results.append(
            validate_sample_dir(
                directory,
                candidate=candidate,
                source_hdf5=args.source_hdf5.resolve(),
                annotation_path=args.annotation.resolve(),
                expected_commit=commit,
                source_inventory=source_inventory,
            )
        )
    fingerprints = [row["sample_fingerprint"] for row in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("audited samples contain duplicate fingerprints")
    audit = {
        "schema_version": "task279-independent-sample-audit/1",
        "generation_commit": commit,
        "sample_count": len(results),
        "formal": args.formal,
        "scope": (
            candidate_inventory["scope"]
            if candidate_inventory is not None
            else "single-episode-overlapping-local-preflight"
        ),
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
