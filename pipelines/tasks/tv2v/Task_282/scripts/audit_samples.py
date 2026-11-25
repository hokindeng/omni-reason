#!/usr/bin/env python3
"""Independently revalidate Task 282 samples against staged official Raw."""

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
from src.pipeline.pipeline import CANONICAL_FILES, validate_sample_dir
from src.pipeline.source import load_source_inventory
from src.pipeline.video import VideoResolver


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
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit")
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit does not equal clean repository HEAD")
    inventory, candidates = load_candidate_inventory(args.candidate_inventory.resolve())
    by_sample_id = {candidate.sample_id: candidate for candidate in candidates}
    sample_root = args.sample_root.resolve()
    entries = sorted(sample_root.iterdir(), key=lambda path: path.name)
    if not entries:
        raise ValueError("sample root is empty")
    if any(not path.is_dir() or path.is_symlink() for path in entries):
        raise ValueError("sample root may contain only real sample directories")
    source_inventory, source_objects = load_source_inventory(
        args.source_inventory.resolve(),
        expected_candidate_inventory_sha256=inventory["candidate_inventory_sha256"],
    )
    required_video_ids = {
        by_sample_id[directory.name].video_id for directory in entries
    }
    if set(source_objects) != required_video_ids:
        raise ValueError(
            "source inventory must cover exactly the audited source videos"
        )
    expected_source_selection = {
        "candidate_indices": [by_sample_id[path.name].index for path in entries],
        "sample_ids": [path.name for path in entries],
    }
    if source_inventory.get("selection") != expected_source_selection:
        raise ValueError("source inventory selection differs from audited samples")
    resolver = VideoResolver(args.raw_root.resolve(), source_objects=source_objects)
    results = []
    for directory in entries:
        candidate = by_sample_id.get(directory.name)
        if candidate is None:
            raise ValueError(f"unknown sample directory: {directory.name}")
        if {path.name for path in directory.iterdir()} != CANONICAL_FILES:
            raise ValueError(f"non-canonical sample contents: {directory}")
        results.append(
            validate_sample_dir(
                directory,
                candidate=candidate,
                resolver=resolver,
                expected_commit=commit,
            )
        )
    fingerprints = [row["sample_fingerprint"] for row in results]
    narration_ids = [row["narration_id"] for row in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate logical sample fingerprint")
    if len(narration_ids) != len(set(narration_ids)):
        raise ValueError("duplicate official action-clip identity")
    audit = {
        "schema_version": "task282-independent-sample-audit/1",
        "generation_commit": commit,
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "source_inventory_sha256": source_inventory["source_inventory_sha256"],
        "sample_count": len(results),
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
