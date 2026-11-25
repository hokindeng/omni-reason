#!/usr/bin/env python3
"""Select eight deterministic EF/split Coverage units from the full census."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.pipeline import load_source_report
from src.pipeline.source import (
    Candidate,
    accepted_candidates,
    candidate_record,
    canonical_json_sha256,
    load_feasibility_census,
    load_candidates,
)


def _rank(candidate: Candidate) -> bytes:
    return hashlib.sha256(f"task616-gate-b:{candidate.file_name}".encode("ascii")).digest()


def _choose(
    candidates: list[Candidate],
    selected: set[int],
    predicate,
) -> Candidate:
    members = [item for item in candidates if item.ordinal not in selected and predicate(item)]
    if not members:
        raise ValueError("complete census cannot satisfy a Gate B Coverage stratum")
    return min(members, key=lambda item: (_rank(item), item.ordinal))


def select_validation(candidates: list[Candidate]) -> list[tuple[Candidate, str]]:
    specs = (
        ("train_very_reduced", lambda x: x.split == "TRAIN" and 10 <= x.ef < 30),
        ("val_very_reduced", lambda x: x.split == "VAL" and 10 <= x.ef < 30),
        ("test_reduced", lambda x: x.split == "TEST" and 30 <= x.ef < 40),
        ("train_mildly_reduced", lambda x: x.split == "TRAIN" and 40 <= x.ef < 50),
        ("val_low_preserved", lambda x: x.split == "VAL" and 50 <= x.ef < 60),
        ("test_preserved", lambda x: x.split == "TEST" and 60 <= x.ef < 70),
        ("train_high", lambda x: x.split == "TRAIN" and 70 <= x.ef <= 90),
        ("test_high", lambda x: x.split == "TEST" and 70 <= x.ef <= 90),
    )
    selected: set[int] = set()
    result: list[tuple[Candidate, str]] = []
    for stratum, predicate in specs:
        candidate = _choose(candidates, selected, predicate)
        selected.add(candidate.ordinal)
        result.append((candidate, stratum))
    return sorted(result, key=lambda item: item[0].ordinal)


def _write_new_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--feasibility-census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = load_source_report(args.source_report.resolve())
    source_candidates = load_candidates(args.source_root.resolve())
    feasibility = load_feasibility_census(
        args.feasibility_census.resolve(),
        source_census_sha256=report["census_sha256"],
        segmentation_model_sha256=report["segmentation_model"]["sha256"],
        candidates=source_candidates,
    )
    candidates = accepted_candidates(source_candidates, feasibility)
    selected = select_validation(candidates)
    value = {
        "schema_version": "task616-gate-b-selection/2",
        "source_census_sha256": report["census_sha256"],
        "feasibility_census_sha256": feasibility["feasibility_census_sha256"],
        "expected_full_units": feasibility["accepted_full_units"],
        "count": len(selected),
        "ordinals": [candidate.ordinal for candidate, _ in selected],
        "samples": [
            {"candidate": candidate_record(candidate), "coverage_stratum": stratum}
            for candidate, stratum in selected
        ],
    }
    value["selection_sha256"] = canonical_json_sha256(value)
    _write_new_json(args.output.resolve(), value)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
