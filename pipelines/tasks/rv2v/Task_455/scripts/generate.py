#!/usr/bin/env python3
"""Generate the deterministic first N or all eligible Task 455 samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate_sample  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    load_gate_b_selection,
    plan_candidates,
    resolve_layout,
    select_candidates,
    verify_source_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--source-report",
        type=Path,
        default=PIPELINE_ROOT / "reference" / "raw-source-v2.json",
    )
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--num-samples", type=int)
    selection_group.add_argument("--ordinals", nargs="+", type=int)
    selection_group.add_argument("--selection", type=Path)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    expected_report = json.loads(args.source_report.read_text(encoding="utf-8"))
    ordinals = (
        load_gate_b_selection(
            args.selection.resolve(),
            source_census_sha256=expected_report["census_sha256"],
        )
        if args.selection is not None
        else args.ordinals
    )
    verify_source_report(args.source_h5.resolve(), expected_report)
    with h5py.File(args.source_h5.resolve(), "r", swmr=True) as handle:
        layout = resolve_layout(handle)
        candidates, _ = plan_candidates(handle, layout)
        try:
            selected = select_candidates(
                candidates,
                num_samples=args.num_samples,
                ordinals=ordinals,
            )
        except ValueError as error:
            parser.error(str(error))
        generated = 0
        skipped = 0
        for candidate in selected:
            destination, resumed = generate_sample(
                handle,
                layout,
                candidate,
                output_root=args.output_root.resolve(),
                commit=commit,
            )
            skipped += int(resumed)
            generated += int(not resumed)
            print(
                json.dumps(
                    {"sample": str(destination), "resumed": resumed}, sort_keys=True
                )
            )
    print(
        json.dumps(
            {
                "schema_version": "task455-generation-summary/1",
                "selected": len(selected),
                "generated": generated,
                "resumed": skipped,
                "selected_ordinals": [candidate.ordinal for candidate in selected],
                "pipeline_commit": commit,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
