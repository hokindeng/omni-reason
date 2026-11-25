#!/usr/bin/env python3
"""Audit an exact Task 345 four-file sample set against its inventory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit, validate_metadata_set  # noqa: E402
from src.pipeline.inventory import load_inventory  # noqa: E402
from src.pipeline.media import SourceResolver, probe_cadence  # noqa: E402
from src.pipeline.pipeline import validate_sample_dir  # noqa: E402

SAMPLE_ID = re.compile(r"^Task_345_activitynet_caption_guided_event_clip_extraction_[0-9]{9}$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    inventory, candidates = load_inventory(args.candidate_inventory.resolve())
    by_id = {candidate.sample_id: candidate for candidate in candidates}
    root = args.sample_root.resolve()
    directories = sorted(root.iterdir(), key=lambda item: item.name)
    if args.expected_count is not None and len(directories) != args.expected_count:
        raise ValueError("sample count differs from --expected-count")
    if not directories or any(not item.is_dir() or item.is_symlink()
                              or not SAMPLE_ID.fullmatch(item.name) for item in directories):
        raise ValueError("sample root contains a non-canonical entry")
    resolver = SourceResolver(args.raw_root.resolve())
    results = []
    for directory in directories:
        candidate = by_id.get(directory.name)
        if candidate is None:
            raise ValueError(f"sample is outside inventory: {directory.name}")
        result = validate_sample_dir(
            directory, candidate=candidate, resolver=resolver, expected_commit=commit,
        )
        result["decoded_cadence"] = {
            role: probe_cadence(directory / file_name).to_dict()
            for role, file_name in (
                ("input", "input_video.mp4"), ("target", "target_video.mp4")
            )
        }
        results.append(result)
    metadata_audit = validate_metadata_set(
        [directory / "metadata.json" for directory in directories], expected_commit=commit,
    )
    report = {
        "schema_version": "task345-sample-audit/2", "generation_commit": commit,
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "sample_count": len(results), "metadata_audit": metadata_audit,
        "results": results, "valid": True,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"refusing to overwrite different audit: {destination}")
    destination.write_text(payload, encoding="utf-8")
    print(json.dumps({"generation_commit": commit, "sample_count": len(results),
                      "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
                      "valid": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, subprocess.CalledProcessError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
