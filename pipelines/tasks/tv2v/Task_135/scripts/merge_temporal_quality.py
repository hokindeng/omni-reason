#!/usr/bin/env python3
"""Merge complete deterministic shards from Task 135 temporal measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

from measure_spatial_quality import _load_candidates  # noqa: E402
from src.pipeline.temporal import TEMPORAL_MEASUREMENTS_SCHEMA  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge complete Task 135 temporal-measurement shards"
    )
    parser.add_argument("--inventory", action="append", required=True, type=Path)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != serialized:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    candidates, inventory_identities = _load_candidates(args.inventory)
    reports = [_load_object(path) for path in args.input]
    reference = reports[0]
    invariant_fields = (
        "method",
        "runtime",
        "implementation",
        "inputs",
        "inventory_candidate_count",
        "selected_dataset_candidate_count",
        "selected_datasets",
    )
    selected_datasets = reference.get("selected_datasets")
    if (
        not isinstance(selected_datasets, list)
        or not selected_datasets
        or not set(selected_datasets) <= {"SDSD", "DID"}
    ):
        raise ValueError("input reports have invalid selected_datasets")
    expected_candidates = [
        row for row in candidates if row["dataset"] in set(selected_datasets)
    ]
    expected_keys = [str(row["stable_key"]) for row in expected_candidates]
    measurements: dict[str, dict[str, object]] = {}
    shard_indexes: set[int] = set()
    shard_count: int | None = None
    merge_inputs: list[dict[str, object]] = []
    for path, report in zip(args.input, reports):
        if report.get("schema_version") != TEMPORAL_MEASUREMENTS_SCHEMA:
            raise ValueError(f"{path.name}: unsupported report schema")
        if any(report.get(field) != reference.get(field) for field in invariant_fields):
            raise ValueError(f"{path.name}: shard invariant fields differ")
        inputs = report.get("inputs")
        if (
            not isinstance(inputs, dict)
            or inputs.get("inventories") != inventory_identities
        ):
            raise ValueError(
                f"{path.name}: report is not bound to canonical inventories"
            )
        selection = report.get("selection")
        if not isinstance(selection, dict):
            raise ValueError(f"{path.name}: missing shard selection")
        count = selection.get("shard_count")
        index = selection.get("shard_index")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
            or isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < count
            or selection.get("first_n") is not None
        ):
            raise ValueError(f"{path.name}: invalid shard selection")
        if shard_count is None:
            shard_count = count
        if count != shard_count or index in shard_indexes:
            raise ValueError(f"{path.name}: inconsistent or duplicate shard")
        shard_indexes.add(index)
        rows = report.get("measurements")
        if not isinstance(rows, list):
            raise ValueError(f"{path.name}: measurements must be a list")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: invalid measurement row")
            key = row.get("candidate_key")
            if not isinstance(key, str) or not key:
                raise ValueError(f"{path.name}: invalid measurement identity")
            if key in measurements:
                raise ValueError(f"{path.name}: duplicate measurement identity")
            measurements[key] = row
        merge_inputs.append(
            {
                "file": path.name,
                "sha256": _sha256(path),
                "selection": selection,
                "measured_candidate_count": report.get("measured_candidate_count"),
            }
        )
    if shard_count is None or shard_indexes != set(range(shard_count)):
        raise ValueError("input reports do not cover every shard index")
    if set(measurements) != set(expected_keys):
        raise ValueError("shards do not exactly cover selected candidates")
    ordered = [measurements[key] for key in expected_keys]
    output = {
        **{
            field: reference[field]
            for field in (
                "schema_version",
                "method",
                "runtime",
                "implementation",
                "inputs",
                "inventory_candidate_count",
                "selected_dataset_candidate_count",
                "selected_datasets",
            )
        },
        "coverage_complete_for_selected_candidates": True,
        "covers_full_inventory": len(expected_candidates) == len(candidates),
        "covers_selected_datasets": True,
        "selection": {"merged_shard_count": shard_count},
        "merge_implementation": {
            "file": "scripts/merge_temporal_quality.py",
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "merge_inputs": sorted(
            merge_inputs,
            key=lambda item: int(item["selection"]["shard_index"]),  # type: ignore[index]
        ),
        "measured_candidate_count": len(ordered),
        "temporal_indeterminate_candidate_count": sum(
            bool(row.get("temporal_alignment_indeterminate")) for row in ordered
        ),
        "temporal_nonzero_offset_candidate_count": sum(
            row.get("best_offset_frames") not in (None, 0)
            and not bool(row.get("temporal_alignment_indeterminate"))
            for row in ordered
        ),
        "hard_cut_mismatch_candidate_count": sum(
            bool(row.get("hard_cut_mismatch_offsets")) for row in ordered
        ),
        "mixed_scene_candidate_count": sum(
            bool(row.get("mixed_scene_offsets")) for row in ordered
        ),
        "error_candidate_count": sum(bool(row.get("error_codes")) for row in ordered),
        "measurements": ordered,
    }
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "schema_version": TEMPORAL_MEASUREMENTS_SCHEMA,
                "selected_datasets": selected_datasets,
                "merged_shard_count": shard_count,
                "measured_candidate_count": len(ordered),
                "temporal_indeterminate_candidate_count": output[
                    "temporal_indeterminate_candidate_count"
                ],
                "temporal_nonzero_offset_candidate_count": output[
                    "temporal_nonzero_offset_candidate_count"
                ],
                "hard_cut_mismatch_candidate_count": output[
                    "hard_cut_mismatch_candidate_count"
                ],
                "mixed_scene_candidate_count": output["mixed_scene_candidate_count"],
                "error_candidate_count": output["error_candidate_count"],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
