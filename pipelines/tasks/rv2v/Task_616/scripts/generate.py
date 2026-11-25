#!/usr/bin/env python3
"""Generate all, first-N, or selected Task 616 samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.git import resolve_clean_commit
from src.pipeline.pipeline import generate_sample, load_source_report
from src.pipeline.source import (
    accepted_candidates,
    canonical_json_sha256,
    load_feasibility_census,
    load_candidates,
    select_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--feasibility-census", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--ordinals", nargs="+", type=int)
    group.add_argument("--selection", type=Path)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    report = load_source_report(args.source_report.resolve())
    source_candidates = load_candidates(args.source_root.resolve())
    feasibility = load_feasibility_census(
        args.feasibility_census.resolve(),
        source_census_sha256=report["census_sha256"],
        segmentation_model_sha256=report["segmentation_model"]["sha256"],
        candidates=source_candidates,
    )
    candidates = accepted_candidates(source_candidates, feasibility)
    ordinals = args.ordinals
    if args.selection is not None:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if (
            selection.get("schema_version") != "task616-gate-b-selection/2"
            or selection.get("source_census_sha256") != report["census_sha256"]
            or selection.get("feasibility_census_sha256")
            != feasibility["feasibility_census_sha256"]
            or selection.get("expected_full_units")
            != feasibility["accepted_full_units"]
        ):
            parser.error("selection does not bind the accepted generation census")
        claimed = selection.get("selection_sha256")
        unsigned = dict(selection)
        unsigned.pop("selection_sha256", None)
        if claimed != canonical_json_sha256(unsigned):
            parser.error("selection_sha256 is invalid")
        ordinals = selection["ordinals"]
    selected = select_candidates(
        candidates, num_samples=args.num_samples, ordinals=ordinals
    )
    generated = resumed = 0
    for candidate in selected:
        destination, was_resumed = generate_sample(
            candidate,
            source_root=args.source_root.resolve(),
            source_report=report,
            weights_path=args.weights.resolve(),
            output_root=args.output_root.resolve(),
            commit=commit,
            feasibility_census_sha256=feasibility[
                "feasibility_census_sha256"
            ],
            device=args.device,
            batch_size=args.batch_size,
        )
        generated += int(not was_resumed)
        resumed += int(was_resumed)
        print(json.dumps({"sample": str(destination), "resumed": was_resumed}), flush=True)
    print(
        json.dumps(
            {
                "schema_version": "task616-generation-summary/1",
                "selected": len(selected),
                "generated": generated,
                "resumed": resumed,
                "ordinals": [item.ordinal for item in selected],
                "pipeline_commit": commit,
                "feasibility_census_sha256": feasibility[
                    "feasibility_census_sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
