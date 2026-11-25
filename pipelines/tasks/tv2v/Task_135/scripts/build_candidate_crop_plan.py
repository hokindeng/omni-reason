#!/usr/bin/env python3
"""Build the hash-bound Task 135 candidate output-crop plan from complete pilots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

MACHINE_SCHEMA = "task-135-machine-quality-upper-bound/2"
PILOT_SCHEMA = "task-135-adaptive-crop-salvage-pilot/1"
PLAN_SCHEMA = "task-135-candidate-output-crop-plan/1"
DEFAULT_FRACTION = 0.90
ALLOWED_FRACTIONS = (0.85, 0.80, 0.75, 0.70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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


def main() -> int:
    args = parse_args()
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
    if len(p95_only_keys) != 45:
        raise ValueError("machine report must contain exactly 45 p95-only candidates")

    candidates: dict[str, dict[str, object]] = {}
    shard_indexes: set[int] = set()
    shard_count: int | None = None
    pilot_inputs: list[dict[str, object]] = []
    for path in args.pilot:
        pilot = _load(path)
        if pilot.get("schema_version") != PILOT_SCHEMA:
            raise ValueError(f"{path.name}: unsupported pilot")
        count = pilot.get("shard_count")
        index = pilot.get("shard_index")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < count
        ):
            raise ValueError(f"{path.name}: invalid shard identity")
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
            if stable_key in candidates:
                raise ValueError(f"{path.name}: duplicate candidate")
            candidates[stable_key] = row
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
    if set(candidates) != p95_only_keys:
        raise ValueError("pilot candidate scope differs from machine report")

    plan_rows: list[dict[str, object]] = []
    for stable_key, row in sorted(candidates.items()):
        selected = row.get("largest_passing_crop_fraction")
        if selected is None:
            continue
        try:
            fraction = float(str(selected))
        except ValueError as error:
            raise ValueError(f"{stable_key}: invalid selected fraction") from error
        results = row.get("crop_results")
        if (
            fraction not in ALLOWED_FRACTIONS
            or not isinstance(results, dict)
            or not isinstance(results.get(f"{fraction:.2f}"), dict)
            or results[f"{fraction:.2f}"].get("passes_all_60_frames") is not True
            or results[f"{fraction:.2f}"].get("failed_frame_count") != 0
        ):
            raise ValueError(f"{stable_key}: selected crop does not fully pass")
        plan_rows.append(
            {
                "stable_key": stable_key,
                "dataset": row.get("dataset"),
                "output_crop_fraction": fraction,
                "selection_basis": (
                    "largest tested crop below 0.90 that passes all 60 unchanged "
                    "spatial thresholds without geometric warping"
                ),
            }
        )
    if len(plan_rows) != 10:
        raise ValueError(f"expected 10 planned candidates, observed {len(plan_rows)}")
    output = {
        "schema_version": PLAN_SCHEMA,
        "default_output_crop_fraction": DEFAULT_FRACTION,
        "allowed_fallback_output_crop_fractions": list(ALLOWED_FRACTIONS),
        "fallback_entry_condition": ["alignment_local_p95"],
        "candidate_count": len(plan_rows),
        "dataset_counts": {
            dataset: sum(row["dataset"] == dataset for row in plan_rows)
            for dataset in ("SDSD", "DID")
        },
        "implementation": {
            "file": f"scripts/{Path(__file__).name}",
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "machine_report": {
                "file": args.machine_report.name,
                "sha256": _sha256(args.machine_report),
            },
            "pilot_shards": sorted(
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
                "dataset_counts": output["dataset_counts"],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
