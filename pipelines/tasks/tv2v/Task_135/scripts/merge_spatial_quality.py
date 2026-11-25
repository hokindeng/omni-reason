#!/usr/bin/env python3
"""Merge complete deterministic shards from Task 135 spatial measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import WINDOW_FRAMES  # noqa: E402
from src.pipeline.measurement import SPATIAL_MEASUREMENTS_SCHEMA  # noqa: E402

INVENTORY_SCHEMA = "task-135-two-source-inventory/2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge complete Task 135 spatial-measurement shards"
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


def _load_inventory(
    paths: list[Path],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    candidates: list[dict[str, object]] = []
    identities: list[dict[str, object]] = []
    observed: set[str] = set()
    for path in paths:
        payload = _load_object(path)
        if payload.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError(f"{path.name}: unsupported inventory schema")
        rows = payload.get("candidates")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path.name}: inventory has no candidates")
        datasets = {row.get("dataset") for row in rows if isinstance(row, dict)}
        if len(datasets) != 1:
            raise ValueError(f"{path.name}: inventory must contain one dataset")
        dataset = next(iter(datasets))
        if dataset not in {"SDSD", "DID"} or dataset in observed:
            raise ValueError(f"{path.name}: duplicate or unsupported dataset")
        observed.add(dataset)
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: candidate must be an object")
            key = row.get("stable_key")
            if not isinstance(key, str) or not key:
                raise ValueError(f"{path.name}: invalid candidate stable_key")
            candidates.append(row)
        identities.append(
            {
                "dataset": dataset,
                "file": path.name,
                "sha256": _sha256(path),
                "candidate_count": len(rows),
            }
        )
    if observed != {"SDSD", "DID"}:
        raise ValueError("inventories must cover exactly SDSD and DID")
    order = {"SDSD": 0, "DID": 1}
    candidates.sort(
        key=lambda row: (
            order[str(row["dataset"])],
            str(row["stratum"]),
            0 if row["split"] == "train" else 1,
            int(
                "".join(
                    character
                    for character in str(row["pair_id"])
                    if character.isdigit()
                )
                or -1
            ),
            int(row["input_start_frame"]),
        )
    )
    identities.sort(key=lambda item: order[str(item["dataset"])])
    keys = [str(row["stable_key"]) for row in candidates]
    if len(keys) != len(set(keys)):
        raise ValueError("inventories contain duplicate candidate stable_key")
    return candidates, identities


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
    candidates, inventory_identities = _load_inventory(args.inventory)
    canonical_inventory_input = inventory_identities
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
        "unmeasured_final_quality_fields",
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
    measurements: dict[tuple[str, int], dict[str, object]] = {}
    shard_indexes: set[int] = set()
    shard_count: int | None = None
    merge_inputs: list[dict[str, object]] = []
    for path, report in zip(args.input, reports):
        if report.get("schema_version") != SPATIAL_MEASUREMENTS_SCHEMA:
            raise ValueError(f"{path.name}: unsupported report schema")
        if report.get("final_quality_metrics_complete") is not False:
            raise ValueError(f"{path.name}: invalid final-quality claim")
        if any(report.get(field) != reference.get(field) for field in invariant_fields):
            raise ValueError(f"{path.name}: shard invariant fields differ")
        inputs = report.get("inputs")
        if (
            not isinstance(inputs, dict)
            or inputs.get("inventories") != canonical_inventory_input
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
            offset = row.get("frame_offset")
            if (
                not isinstance(key, str)
                or isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < WINDOW_FRAMES
            ):
                raise ValueError(f"{path.name}: invalid measurement identity")
            identity = (key, offset)
            if identity in measurements:
                raise ValueError(f"{path.name}: duplicate measurement identity")
            measurements[identity] = row
        merge_inputs.append(
            {
                "file": path.name,
                "sha256": _sha256(path),
                "selection": selection,
                "measured_candidate_count": report.get("measured_candidate_count"),
                "measured_frame_pair_count": report.get("measured_frame_pair_count"),
            }
        )
    if shard_count is None or shard_indexes != set(range(shard_count)):
        raise ValueError("input reports do not cover every shard index")
    expected_identities = [
        (key, offset) for key in expected_keys for offset in range(WINDOW_FRAMES)
    ]
    if set(measurements) != set(expected_identities):
        raise ValueError("shards do not exactly cover selected candidate frames")
    ordered = [measurements[identity] for identity in expected_identities]
    output = {
        **{
            field: reference[field]
            for field in (
                "schema_version",
                "final_quality_metrics_complete",
                "unmeasured_final_quality_fields",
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
        "merge_inputs": sorted(
            merge_inputs,
            key=lambda item: int(item["selection"]["shard_index"]),  # type: ignore[index]
        ),
        "measured_candidate_count": len(expected_candidates),
        "measured_frame_pair_count": len(ordered),
        "decode_failure_frame_pair_count": sum(
            not bool(row.get("decode_ok")) for row in ordered
        ),
        "geometry_mismatch_frame_pair_count": sum(
            row.get("geometry_match") is False for row in ordered
        ),
        "measurements": ordered,
    }
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "schema_version": SPATIAL_MEASUREMENTS_SCHEMA,
                "selected_datasets": selected_datasets,
                "merged_shard_count": shard_count,
                "measured_candidate_count": len(expected_candidates),
                "measured_frame_pair_count": len(ordered),
                "decode_failure_frame_pair_count": output[
                    "decode_failure_frame_pair_count"
                ],
                "geometry_mismatch_frame_pair_count": output[
                    "geometry_mismatch_frame_pair_count"
                ],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
