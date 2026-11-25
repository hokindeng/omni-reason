#!/usr/bin/env python3
"""Inventory stable-anchor intervals and freeze a midpoint-weighted audit sample."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    AUDIT_PASS_RATE,
    AUDIT_SAMPLE_SIZE,
    AUDIT_SELECTION_SEED,
    CONTACT_LABEL_PROVENANCE,
    CONTACT_MASK_SCOPE,
    DERIVATION_RULE_VERSION,
)
from src.pipeline.contact import assess_intervals, load_json, weighted_audit_sample  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse-json", type=Path, required=True)
    parser.add_argument("--dense-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=AUDIT_SAMPLE_SIZE)
    parser.add_argument("--seed", default=AUDIT_SELECTION_SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sparse = load_json(args.sparse_json)
    dense = load_json(args.dense_zip)
    assessments = assess_intervals(sparse, dense)
    rejection_counts = Counter(
        reason for item in assessments for reason in item.rejection_reasons
    )
    selected = weighted_audit_sample(assessments, args.sample_size, args.seed)
    report = {
        "schema_version": "task157-gate-a-contact-audit/2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "derivation_rule_version": DERIVATION_RULE_VERSION,
        "contact_label_provenance": CONTACT_LABEL_PROVENANCE,
        "contact_mask_scope": CONTACT_MASK_SCOPE,
        "selection_seed": args.seed,
        "selection_method": "sha256 exponential-race weighted without replacement",
        "selection_population": "eligible non-anchor dense frames only",
        "midpoint_weight_formula": "1 + 3 * (1 - abs(2*p - 1))",
        "go_no_go": {
            "minimum_reviewed_frames": AUDIT_SAMPLE_SIZE,
            "minimum_unweighted_pass_rate": AUDIT_PASS_RATE,
            "reviewed_frames": 0,
            "passed_frames": 0,
            "unweighted_pass_rate": None,
            "decision": "PENDING_MANUAL_REVIEW",
        },
        "source": {
            "sparse_json": str(args.sparse_json),
            "dense_zip": str(args.dense_zip),
        },
        "summary": {
            "assessed_intervals": len(assessments),
            "eligible_intervals": sum(item.eligible for item in assessments),
            "eligible_frames": sum(item.frame_count for item in assessments if item.eligible),
            "eligible_non_anchor_frames": sum(
                max(item.frame_count - 2, 0) for item in assessments if item.eligible
            ),
            "rejection_counts": dict(sorted(rejection_counts.items())),
        },
        "intervals": [item.to_json() for item in assessments],
        "selected_frames": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"Selected {len(selected)} frames; manual GO/NO-GO review remains pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
