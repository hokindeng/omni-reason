#!/usr/bin/env python3
"""Extend the Task 135 crop plan with complete expanded-crop pilot evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

MACHINE_SCHEMA = "task-135-machine-quality-upper-bound/2"
BASE_PLAN_SCHEMA = "task-135-candidate-output-crop-plan/1"
PILOT_SCHEMA = "task-135-expanded-crop-salvage-pilot/1"
PLAN_SCHEMA = "task-135-candidate-output-crop-plan/1"
DEFAULT_FRACTION = 0.90
ALLOWED_ALTERNATE_FRACTIONS = (1.00, 0.85, 0.80, 0.75, 0.70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--machine-report", required=True, type=Path)
    parser.add_argument("--pilot", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top level must be an object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"refusing to overwrite different plan: {path}")
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_base_rows(base: dict[str, object]) -> list[dict[str, object]]:
    if (
        base.get("schema_version") != BASE_PLAN_SCHEMA
        or base.get("default_output_crop_fraction") != DEFAULT_FRACTION
    ):
        raise ValueError("unsupported base crop plan")
    rows = base.get("candidates")
    if not isinstance(rows, list) or base.get("candidate_count") != len(rows):
        raise ValueError("base crop-plan candidates do not reconcile")
    observed: set[str] = set()
    validated: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid base crop-plan row")
        stable_key = row.get("stable_key")
        fraction = row.get("output_crop_fraction")
        if (
            not isinstance(stable_key, str)
            or stable_key in observed
            or fraction not in ALLOWED_ALTERNATE_FRACTIONS
            or fraction == 1.00
        ):
            raise ValueError("invalid base crop-plan candidate")
        observed.add(stable_key)
        validated.append(dict(row))
    return validated


def main() -> int:
    args = parse_args()
    base = _load(args.base_plan)
    base_rows = _validate_base_rows(base)
    base_keys = {str(row["stable_key"]) for row in base_rows}

    machine = _load(args.machine_report)
    if machine.get("schema_version") != MACHINE_SCHEMA:
        raise ValueError("unsupported machine report")
    machine_rows = machine.get("candidates")
    if not isinstance(machine_rows, list):
        raise ValueError("machine report has no candidates")
    p95_only_keys = {
        str(row["stable_key"])
        for row in machine_rows
        if isinstance(row, dict)
        and row.get("machine_exclusion_reasons") == ["alignment_local_p95"]
    }
    if len(p95_only_keys) != 35:
        raise ValueError("machine report must contain exactly 35 p95-only candidates")

    pilot_rows: dict[str, dict[str, object]] = {}
    pilot_inputs: list[dict[str, object]] = []
    shard_indexes: set[int] = set()
    shard_count: int | None = None
    expected_machine_input = {
        "file": args.machine_report.name,
        "sha256": _sha256(args.machine_report),
    }
    for path in args.pilot:
        pilot = _load(path)
        if pilot.get("schema_version") != PILOT_SCHEMA:
            raise ValueError(f"{path.name}: unsupported pilot")
        count = pilot.get("shard_count")
        index = pilot.get("shard_index")
        inputs = pilot.get("inputs")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < count
            or not isinstance(inputs, dict)
            or inputs.get("machine_report") != expected_machine_input
        ):
            raise ValueError(f"{path.name}: invalid pilot identity")
        if shard_count is None:
            shard_count = count
        if count != shard_count or index in shard_indexes:
            raise ValueError(f"{path.name}: duplicate or inconsistent shard")
        shard_indexes.add(index)
        rows = pilot.get("candidates")
        if not isinstance(rows, list):
            raise ValueError(f"{path.name}: pilot has no candidates")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(
                row.get("stable_key"), str
            ):
                raise ValueError(f"{path.name}: invalid candidate")
            stable_key = str(row["stable_key"])
            if stable_key in pilot_rows:
                raise ValueError(f"{path.name}: duplicate candidate")
            pilot_rows[stable_key] = row
        pilot_inputs.append(
            {
                "file": path.name,
                "sha256": _sha256(path),
                "shard_index": index,
                "candidate_count": len(rows),
            }
        )
    if shard_count is None or shard_indexes != set(range(shard_count)):
        raise ValueError("pilot shards are incomplete")
    if set(pilot_rows) != p95_only_keys:
        raise ValueError("pilot candidate scope differs from machine report")

    added_rows: list[dict[str, object]] = []
    for stable_key, row in sorted(pilot_rows.items()):
        selected = row.get("largest_passing_crop_fraction")
        if selected is None:
            continue
        try:
            fraction = float(str(selected))
        except ValueError as error:
            raise ValueError(f"{stable_key}: invalid selected fraction") from error
        results = row.get("crop_results")
        selected_result = (
            results.get(f"{fraction:.2f}") if isinstance(results, dict) else None
        )
        if (
            fraction != 1.00
            or not isinstance(selected_result, dict)
            or selected_result.get("passes_all_60_frames") is not True
            or selected_result.get("failed_frame_count") != 0
            or stable_key in base_keys
        ):
            raise ValueError(f"{stable_key}: selected crop does not fully pass")
        added_rows.append(
            {
                "stable_key": stable_key,
                "dataset": row.get("dataset"),
                "output_crop_fraction": fraction,
                "selection_basis": (
                    "largest tested crop passes all 60 unchanged spatial thresholds "
                    "without geometric warping"
                ),
            }
        )
    if len(added_rows) != 2:
        raise ValueError(f"expected 2 added candidates, observed {len(added_rows)}")

    plan_rows = sorted(base_rows + added_rows, key=lambda row: str(row["stable_key"]))
    output = {
        "schema_version": PLAN_SCHEMA,
        "default_output_crop_fraction": DEFAULT_FRACTION,
        "allowed_fallback_output_crop_fractions": list(
            ALLOWED_ALTERNATE_FRACTIONS
        ),
        "fallback_entry_condition": ["alignment_local_p95"],
        "candidate_count": len(plan_rows),
        "dataset_counts": {
            dataset: sum(row.get("dataset") == dataset for row in plan_rows)
            for dataset in ("SDSD", "DID")
        },
        "implementation": {
            "file": f"scripts/{Path(__file__).name}",
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "base_plan": {
                "file": args.base_plan.name,
                "sha256": _sha256(args.base_plan),
                "candidate_count": len(base_rows),
            },
            "machine_report": expected_machine_input,
            "expanded_pilot_shards": sorted(
                pilot_inputs, key=lambda row: int(row["shard_index"])
            ),
        },
        "candidates": plan_rows,
    }
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA,
                "candidate_count": len(plan_rows),
                "added_candidate_count": len(added_rows),
                "dataset_counts": output["dataset_counts"],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
