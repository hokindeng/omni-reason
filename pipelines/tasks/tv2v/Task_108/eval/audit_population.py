#!/usr/bin/env python3
"""Audit the exact Task 108 stride-1 Raw candidate population."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.generate import load_config
from src.pipeline.population import (
    audit_population,
    build_population_configs,
    verify_exclusion_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groundtruth", required=True, type=Path)
    parser.add_argument("--case-spec", type=Path)
    parser.add_argument("--pinned-config", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_population(args.groundtruth)
    if args.case_spec:
        case_spec = json.loads(args.case_spec.read_text(encoding="utf-8"))
        report["verified_exclusion_cases"] = verify_exclusion_cases(
            report,
            case_spec,
        )
    if args.pinned_config:
        configs = build_population_configs(
            report,
            [load_config(path) for path in args.pinned_config],
        )
        report["annotation_eligible_population"] = {
            "ordering": (
                "pinned sample_number order, followed by remaining audited "
                "annotation-eligible candidate IDs in sequence/track/start order"
            ),
            "sample_count": len(configs),
            "first_sample_number": int(configs[0]["sample_number"]),
            "last_sample_number": int(configs[-1]["sample_number"]),
            "candidate_ids_in_sample_number_order": [
                config["candidate_id"] for config in configs
            ],
        }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
