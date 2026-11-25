#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    _expected_sample_id,
    _load_inventory,
    validate_generated_sample,
)


def _parse_indices(value: str) -> list[int]:
    try:
        indices = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from error
    if not indices or indices != sorted(set(indices)) or indices[0] < 0:
        raise argparse.ArgumentTypeError("indices must be strictly increasing and unique")
    return indices


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--expected-count", type=int)
    selection.add_argument("--expected-indices", type=_parse_indices)
    args = parser.parse_args()

    inventory = _load_inventory(args.inventory)
    cohort_count = len(inventory["sources"])
    if args.expected_count is not None:
        if not 1 <= args.expected_count <= cohort_count:
            raise ValueError("expected count is outside the frozen cohort")
        indices = list(range(args.expected_count))
    else:
        indices = args.expected_indices
        assert indices is not None
        if indices[-1] >= cohort_count:
            raise ValueError("expected indices include an out-of-range value")

    roots = sorted(
        path for path in args.dataset.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    expected_names = [_expected_sample_id(index) for index in indices]
    if [root.name for root in roots] != expected_names:
        raise ValueError("dataset sample IDs differ from requested full-cohort indices")

    fingerprints: set[str] = set()
    raw_identities: set[tuple[str, str]] = set()
    raw_hashes: set[str] = set()
    decoded_hashes: set[str] = set()
    prompt_hashes: set[str] = set()
    releases: set[str] = set()
    regime_types: set[str] = set()
    sequences: set[str] = set()
    splits: set[str] = set()
    for root, index in zip(roots, indices, strict=True):
        source = inventory["sources"][index]
        metadata = validate_generated_sample(
            root,
            expected_commit=args.expected_commit,
            expected_source=source,
            expected_sample_id=_expected_sample_id(index),
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate logical sample fingerprint")
        fingerprints.add(fingerprint)
        prompt_hash = hashlib.sha256((root / "prompt.txt").read_bytes()).hexdigest()
        prompt_hashes.add(prompt_hash)
        for role in ("input_frames", "target_frames"):
            for frame in metadata["optional"][role]:
                # ``archive_member`` is source-local for decoded video frames (for example,
                # many different ChronoMagic videos legitimately contain
                # ``decoded-frame-000000288``).  The versioned Raw object identity is its
                # release plus complete relative key.
                raw_identity = (frame["release_id"], frame["relative_key"])
                if raw_identity in raw_identities:
                    raise ValueError("versioned Raw object reused across generated samples")
                if frame["sha256"] in raw_hashes:
                    raise ValueError("byte-identical Raw frame reused across generated samples")
                decoded_hash = frame["quality"]["decoded_pixel_sha256"]
                if decoded_hash in decoded_hashes:
                    raise ValueError("decoded-identical frame reused across generated samples")
                raw_identities.add(raw_identity)
                raw_hashes.add(frame["sha256"])
                decoded_hashes.add(decoded_hash)
        releases.add(source["release_id"])
        regime_types.add(source["regime"]["type"])
        sequences.add(f"{source['release_id']}:{source['sequence_id']}")
        splits.add(source["split"])

    print(
        json.dumps(
            {
                "schema": "task37-dataset-audit/7",
                "status": "PASS",
                "samples": len(roots),
                "source_frames": len(raw_identities),
                "raw_sha256_values": len(raw_hashes),
                "decoded_frame_hashes": len(decoded_hashes),
                "prompt_template_sha256_values": len(prompt_hashes),
                "indices": indices,
                "release_strata": sorted(releases),
                "regime_strata": sorted(regime_types),
                "sequence_strata": sorted(sequences),
                "split_strata": sorted(splits),
                "expected_commit": args.expected_commit,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
