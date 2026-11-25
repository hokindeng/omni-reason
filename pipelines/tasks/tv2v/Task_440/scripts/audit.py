#!/usr/bin/env python3
"""Read-only audit of a local Task_440 sample population."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.generator import validate_sample, write_report  # noqa: E402

SAMPLE_RE = re.compile(rf"^{config.TASK_ID}_{config.TASK_NAME}_([0-9]{{9}})$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--deep-media", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices: list[int] = []
    unexpected: list[str] = []
    for item in args.dataset_root.iterdir():
        match = SAMPLE_RE.fullmatch(item.name)
        if not match or not item.is_dir():
            unexpected.append(item.name)
        else:
            indices.append(int(match.group(1)))
    if unexpected:
        raise ValueError(f"unexpected dataset-root entries: {sorted(unexpected)}")
    indices.sort()
    if args.expected_count is not None and len(indices) != args.expected_count:
        raise ValueError("sample count differs from --expected-count")
    if args.expected_count == config.EXPECTED_FULL_SAMPLES and indices != list(
        range(config.EXPECTED_FULL_SAMPLES)
    ):
        raise ValueError(
            "Full audit requires the exact continuous candidate population"
        )
    samples = [
        validate_sample(
            args.dataset_root / config.sample_id(index),
            index=index,
            commit=args.expected_commit,
            deep_media=args.deep_media,
        )
        for index in indices
    ]
    fingerprints = [str(item["fingerprint"]) for item in samples]
    sources = [str(item["candidate_id"]) for item in samples]
    if len(set(fingerprints)) != len(samples) or len(set(sources)) != len(samples):
        raise ValueError("duplicate logical identity")
    report = {
        "schema": "task440-dataset-audit/1",
        "status": "PASS",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "expected_commit": args.expected_commit,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * 4,
        "payload_bytes": sum(int(item["payload_bytes"]) for item in samples),
        "unique_fingerprint_count": len(set(fingerprints)),
        "unique_source_count": len(set(sources)),
        "materials": dict(
            sorted(Counter(str(item["material"]) for item in samples).items())
        ),
        "load_types": dict(
            sorted(Counter(str(item["load_type"]) for item in samples).items())
        ),
        "intensities": dict(
            sorted(Counter(str(item["intensity"]) for item in samples).items())
        ),
        "deep_media": args.deep_media,
        "samples": samples,
    }
    write_report(args.output, report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "samples"},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
