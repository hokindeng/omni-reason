#!/usr/bin/env python3
"""Validate the complete finite Task_662 candidate population without rendering."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.physics import validate_candidate_physics  # noqa: E402


def main() -> int:
    defects: Counter[str] = Counter()
    scenarios: Counter[str] = Counter()
    shifts: Counter[int] = Counter()
    palettes: Counter[str] = Counter()
    variants: Counter[int] = Counter()
    candidate_ids: set[str] = set()
    sample_ids: set[str] = set()
    fingerprints: set[str] = set()
    for index in range(config.EXPECTED_FULL_SAMPLES):
        candidate = config.candidate_mapping(index)
        validate_candidate_physics(index, "formal")
        defects[candidate.defect] += 1
        scenarios[candidate.scenario] += 1
        shifts[candidate.timing_shift_frames] += 1
        palettes[candidate.palette.key] += 1
        variants[candidate.variant] += 1
        candidate_ids.add(config.candidate_id(index))
        sample_ids.add(config.sample_id(index))
        fingerprints.add(config.candidate_configuration_sha256(index, "formal"))
    expected = config.EXPECTED_FULL_SAMPLES
    if not all(len(values) == expected for values in (candidate_ids, sample_ids, fingerprints)):
        raise ValueError("candidate, sample, or configuration identity is not unique")
    report = {
        "schema": "task662-candidate-scan/1",
        "expected_candidates": expected,
        "unique_candidate_ids": len(candidate_ids),
        "unique_sample_ids": len(sample_ids),
        "unique_configuration_digests": len(fingerprints),
        "defects": dict(sorted(defects.items())),
        "scenarios": dict(sorted(scenarios.items())),
        "timing_shift_frames": dict(sorted(shifts.items())),
        "palettes": dict(sorted(palettes.items())),
        "variant_count": len(variants),
        "variant_frequency_values": sorted(set(variants.values())),
        "gate_b_review_indices": list(config.GATE_B_REVIEW_INDICES),
        "status": "PASS",
    }
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
