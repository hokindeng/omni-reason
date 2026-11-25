#!/usr/bin/env python3
"""Read-only audit of frozen Task 293 source/candidate artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_FORMAL_CANDIDATE_INVENTORY_SHA256,
    EXPECTED_FORMAL_SOURCE_MANIFEST_SHA256,
)
from src.pipeline.manifests import (  # noqa: E402
    load_candidate_inventory,
    load_source_manifest,
    select_candidates,
)
from src.pipeline.pipeline import prepare_candidate  # noqa: E402
from src.pipeline.source import SourceResolver  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-preflight", dest="formal", action="store_false")
    mode.add_argument("--formal", dest="formal", action="store_true")
    parser.set_defaults(formal=True)
    parser.add_argument(
        "--expected-source-manifest-sha256",
        default=EXPECTED_FORMAL_SOURCE_MANIFEST_SHA256,
    )
    parser.add_argument(
        "--expected-candidate-inventory-sha256",
        default=EXPECTED_FORMAL_CANDIDATE_INVENTORY_SHA256,
    )
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    source = load_source_manifest(args.source_manifest, require_formal=args.formal)
    inventory = load_candidate_inventory(
        args.candidate_inventory,
        source_manifest=source,
        require_formal=args.formal,
    )
    expected_digests = (
        args.expected_source_manifest_sha256,
        args.expected_candidate_inventory_sha256,
    )
    if args.formal and any(value is None for value in expected_digests):
        parser.error("--formal requires both expected manifest digests")
    if (
        args.expected_source_manifest_sha256 is not None
        and args.expected_source_manifest_sha256 != source.source_manifest_sha256
    ):
        raise ValueError("source manifest differs from the expected frozen digest")
    if (
        args.expected_candidate_inventory_sha256 is not None
        and args.expected_candidate_inventory_sha256
        != inventory.candidate_inventory_sha256
    ):
        raise ValueError("candidate inventory differs from the expected frozen digest")
    selected = select_candidates(inventory, num_samples=args.num_samples)
    resolver = SourceResolver(args.raw_root, source)
    records = []
    for candidate in selected:
        prepared = prepare_candidate(
            candidate,
            source_manifest=source,
            resolver=resolver,
            ffprobe=args.ffprobe,
        )
        records.append(
            {
                "sample_id": candidate.sample_id,
                "episode_id": candidate.episode_id,
                "boundary_frame": candidate.boundary_frame,
                "prompt_sha256": prepared.prompt.sha256,
                "timestamp_alignment": prepared.timestamp_alignment,
                "valid": True,
            }
        )
    print(
        json.dumps(
            {
                "schema_version": "task293-source-audit/1",
                "formal": args.formal,
                "result_class": (
                    "formal-valid" if args.formal else "local-preflight-valid"
                ),
                "source_scope": source.scope,
                "candidate_scope": inventory.scope,
                "source_formal_ready": source.formal_ready,
                "candidate_formal_ready": inventory.formal_ready,
                "source_formal_blockers": list(source.formal_blockers),
                "candidate_formal_blockers": list(inventory.formal_blockers),
                "source_manifest_sha256": source.source_manifest_sha256,
                "candidate_inventory_sha256": inventory.candidate_inventory_sha256,
                "records": records,
                "valid": True,
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
