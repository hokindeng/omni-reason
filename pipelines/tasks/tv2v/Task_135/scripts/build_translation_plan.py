#!/usr/bin/env python3
"""Build the hash-bound Task 135 candidate/frame translation plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

PILOT_SCHEMA = "task-135-translation-salvage-pilot/1"
PLAN_SCHEMA = "task-135-candidate-translation-plan/1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    shard_count: int | None = None
    shard_indexes: set[int] = set()
    pilot_inputs: list[dict[str, object]] = []
    machine_input: object = None
    metrics_input: object = None
    measurements: dict[tuple[str, int], dict[str, object]] = {}
    for path in args.pilot:
        pilot = _load(path)
        count = pilot.get("shard_count")
        index = pilot.get("shard_index")
        inputs = pilot.get("inputs")
        if (
            pilot.get("schema_version") != PILOT_SCHEMA
            or pilot.get("minimum_failing_frames_per_candidate") != 1
            or pilot.get("maximum_failing_frames_per_candidate") != 30
            or pilot.get("minimum_phase_response") != 0.30
            or pilot.get("target_candidate_count") != 79
            or pilot.get("target_frame_count") != 921
            or isinstance(count, bool)
            or not isinstance(count, int)
            or isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < count
            or not isinstance(inputs, dict)
        ):
            raise ValueError(f"{path.name}: invalid pilot")
        if shard_count is None:
            shard_count = count
            machine_input = inputs.get("machine_report")
            metrics_input = inputs.get("frame_metrics")
        if (
            count != shard_count
            or index in shard_indexes
            or inputs.get("machine_report") != machine_input
            or inputs.get("frame_metrics") != metrics_input
        ):
            raise ValueError(f"{path.name}: inconsistent pilot identity")
        shard_indexes.add(index)
        rows = pilot.get("measurements")
        if not isinstance(rows, list):
            raise ValueError(f"{path.name}: pilot has no measurements")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: invalid measurement")
            stable_key = row.get("candidate_key")
            offset = row.get("frame_offset")
            if (
                not isinstance(stable_key, str)
                or isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < 60
                or (stable_key, offset) in measurements
            ):
                raise ValueError(f"{path.name}: invalid measurement identity")
            measurements[(stable_key, offset)] = row
        pilot_inputs.append(
            {
                "file": path.name,
                "sha256": _sha256(path),
                "shard_index": index,
                "measurement_count": len(rows),
            }
        )
    if shard_count is None or shard_indexes != set(range(shard_count)):
        raise ValueError("pilot shards are incomplete")
    if len(measurements) != 921:
        raise ValueError("pilot shards must contain exactly 921 measurements")

    by_candidate: dict[str, list[dict[str, object]]] = defaultdict(list)
    for (stable_key, _), row in sorted(measurements.items()):
        by_candidate[stable_key].append(row)
    if len(by_candidate) != 79:
        raise ValueError("pilot shards must contain exactly 79 candidates")
    plan_rows: list[dict[str, object]] = []
    for stable_key, rows in sorted(by_candidate.items()):
        if not all(row.get("translation_safe_and_passing") is True for row in rows):
            continue
        fractions = {float(row["output_crop_fraction"]) for row in rows}
        datasets = {str(row["dataset"]) for row in rows}
        if len(fractions) != 1 or len(datasets) != 1:
            raise ValueError(f"{stable_key}: inconsistent pilot candidate")
        plan_rows.append(
            {
                "stable_key": stable_key,
                "dataset": next(iter(datasets)),
                "output_crop_fraction": next(iter(fractions)),
                "frame_offsets": sorted(int(row["frame_offset"]) for row in rows),
                "selection_basis": (
                    "every failing frame passes unchanged spatial thresholds after "
                    "the safety-bounded pure translation"
                ),
            }
        )
    frame_count = sum(len(row["frame_offsets"]) for row in plan_rows)
    if len(plan_rows) != 4 or frame_count != 11:
        raise ValueError(
            f"expected 4 candidates/11 frames, observed {len(plan_rows)}/{frame_count}"
        )
    output = {
        "schema_version": PLAN_SCHEMA,
        "candidate_count": len(plan_rows),
        "frame_count": frame_count,
        "dataset_counts": {
            dataset: sum(row["dataset"] == dataset for row in plan_rows)
            for dataset in ("SDSD", "DID")
        },
        "implementation": {
            "file": f"scripts/{Path(__file__).name}",
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "machine_report": machine_input,
            "frame_metrics": metrics_input,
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
                "frame_count": frame_count,
                "dataset_counts": output["dataset_counts"],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
