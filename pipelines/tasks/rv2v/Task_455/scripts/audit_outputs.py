#!/usr/bin/env python3
"""Audit a complete deterministic Task 455 local output cohort."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline.audit import audit_output_set  # noqa: E402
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
    parser.add_argument("--output", type=Path)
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
            candidates = select_candidates(
                candidates,
                num_samples=args.num_samples,
                ordinals=ordinals,
            )
        except ValueError as error:
            parser.error(str(error))
        report = audit_output_set(
            handle,
            layout,
            candidates,
            output_root=args.output_root.resolve(),
            commit=commit,
        )
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            encoded = payload.encode("utf-8")
            written = 0
            while written < len(encoded):
                count = os.write(descriptor, encoded[written:])
                if count <= 0:
                    raise OSError("short write while creating output audit")
                written += count
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
