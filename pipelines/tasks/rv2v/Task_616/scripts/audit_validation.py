#!/usr/bin/env python3
"""Reconstruct and byte-compare every formal Gate B Validation sample."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import validate_sample_directory
from core.git import resolve_clean_commit
from src.pipeline.media import sha256_file
from src.pipeline.pipeline import generate_sample, load_source_report
from src.pipeline.source import (
    accepted_candidates,
    canonical_json_sha256,
    load_candidates,
    load_feasibility_census,
    select_candidates,
)


def _inventory(root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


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
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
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
    records = []
    with tempfile.TemporaryDirectory(prefix="task616-reconstruction-") as directory:
        reconstruction_root = Path(directory)
        selected = select_candidates(candidates, ordinals=selection["ordinals"])
        for candidate in selected:
            formal = args.validation_root.resolve() / candidate.sample_id
            validate_sample_directory(formal, expected_commit=commit)
            rebuilt, resumed = generate_sample(
                candidate,
                source_root=args.source_root.resolve(),
                source_report=report,
                weights_path=args.weights.resolve(),
                output_root=reconstruction_root,
                commit=commit,
                feasibility_census_sha256=feasibility[
                    "feasibility_census_sha256"
                ],
                device=args.device,
                batch_size=args.batch_size,
            )
            formal_inventory = _inventory(formal)
            if resumed or formal_inventory != _inventory(rebuilt):
                raise ValueError(f"byte reconstruction mismatch: {candidate.sample_id}")
            records.append(
                {
                    "sample_id": candidate.sample_id,
                    "status": "PASS",
                    "objects": formal_inventory,
                }
            )
    payload_object_count = sum(len(item["objects"]) for item in records)
    payload_bytes = sum(
        int(record["bytes"])
        for item in records
        for record in item["objects"]
    )
    if payload_object_count != 40:
        raise ValueError("formal Validation must contain exactly 40 payload objects")
    value = {
        "schema_version": "task616-gate-b-machine-audit/2",
        "status": "PASS",
        "pipeline_commit": commit,
        "source_census_sha256": report["census_sha256"],
        "feasibility_census_sha256": feasibility[
            "feasibility_census_sha256"
        ],
        "selection_sha256": selection["selection_sha256"],
        "sample_count": len(records),
        "payload_object_count": payload_object_count,
        "payload_bytes": payload_bytes,
        "expected_full_units": feasibility["accepted_full_units"],
        "checks": {
            "canonical_five_part_shape": "PASS",
            "metadata_contract": "PASS",
            "clean_exact_commit": "PASS",
            "byte_identical_reconstruction": "PASS",
        },
        "samples": records,
    }
    value["audit_sha256"] = canonical_json_sha256(value)
    _write_new_json(args.output.resolve(), value)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
