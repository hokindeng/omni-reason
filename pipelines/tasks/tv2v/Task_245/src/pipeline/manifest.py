"""Deterministic The Well trajectory plan and 10,368-candidate manifest."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from .config import (
    CUBE_SIZE,
    CUBES_PER_AXIS,
    DATASET_SLUG,
    EXPECTED_CANDIDATES,
    EXPECTED_QUERIES,
    GRID_SIZE,
    SOURCE_CONFIGURATION,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    SOURCE_SHARDS,
    SOURCE_TIME_STEP,
    SOURCE_TIME_STEPS,
    TIME_FRAMES,
    TIME_WINDOW_STARTS,
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_query_plan() -> list[dict[str, Any]]:
    """Select 40 publisher-train, seven validation, and seven test runs."""
    plan: list[dict[str, Any]] = []
    for shard in SOURCE_SHARDS:
        hub_split = str(shard.get("hub_split", shard["split"]))
        for trajectory_index in range(int(shard["selected_trajectory_count"])):
            descriptor = {
                "schema_version": "task245-the-well-query/1",
                "repository": SOURCE_REPOSITORY,
                "revision": SOURCE_REVISION,
                "source_path": shard["path"],
                "source_shard_sha256": shard["sha256"],
                "source_shard_bytes": shard["bytes"],
                "source_split": hub_split,
                "task_split": shard["split"],
                "dataset": DATASET_SLUG,
                "configuration": SOURCE_CONFIGURATION,
                "hdf5_dataset": "t1_fields/velocity",
                "hdf5_axis_order": "trajectory,time,x,y,z,component(x,y,z)",
                "trajectory_index": trajectory_index,
                "trajectory_count_in_shard": shard["trajectory_count"],
                "time_start": 0,
                "time_end": SOURCE_TIME_STEPS - 1,
                "spatial_grid_shape": [GRID_SIZE, GRID_SIZE, GRID_SIZE],
            }
            query_sha256 = sha256_value(descriptor)
            plan.append(
                {
                    **descriptor,
                    "query_id": query_sha256[:24],
                    "query_sha256": query_sha256,
                }
            )
    if len(plan) != EXPECTED_QUERIES:
        raise AssertionError(
            f"query plan must contain {EXPECTED_QUERIES} trajectories"
        )
    return plan


def build_candidates(query_plan: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    occupied: set[tuple[str, int, int, int, int]] = set()
    for query in query_plan:
        simulation_id = (
            f"{DATASET_SLUG}/{query['source_split']}/"
            f"{Path(query['source_path']).stem}/trajectory_{query['trajectory_index']:03d}"
        )
        for time_window_index, time_start in enumerate(TIME_WINDOW_STARTS):
            time_end = time_start + TIME_FRAMES - 1
            for local_z in range(CUBES_PER_AXIS):
                for local_y in range(CUBES_PER_AXIS):
                    for local_x in range(CUBES_PER_AXIS):
                        x_start = local_x * CUBE_SIZE
                        y_start = local_y * CUBE_SIZE
                        z_start = local_z * CUBE_SIZE
                        x_end = x_start + CUBE_SIZE - 1
                        y_end = y_start + CUBE_SIZE - 1
                        z_end = z_start + CUBE_SIZE - 1
                        cell = (
                            simulation_id,
                            time_start,
                            x_start,
                            y_start,
                            z_start,
                        )
                        if cell in occupied:
                            raise AssertionError("duplicate simulation/space/time candidate")
                        occupied.add(cell)
                        logical_id = (
                            f"{simulation_id}/t{time_start:03d}-{time_end:03d}/"
                            f"x{x_start:02d}-{x_end:02d}_y{y_start:02d}-{y_end:02d}_"
                            f"z{z_start:02d}-{z_end:02d}"
                        )
                        ordinal = len(candidates)
                        candidates.append(
                            {
                                "schema_version": "task245-candidate/2",
                                "ordinal": ordinal,
                                "sample_id": (
                                    "Task_245_fluid_vorticity_field_visualization_"
                                    f"{ordinal:09d}"
                                ),
                                "logical_sample_id": logical_id,
                                "simulation_id": simulation_id,
                                "split": query["task_split"],
                                "source_split": query["source_split"],
                                "source_path": query["source_path"],
                                "trajectory_index": query["trajectory_index"],
                                "time_window_index": time_window_index,
                                "time_start": time_start,
                                "time_end": time_end,
                                "physical_time_start": round(
                                    time_start * SOURCE_TIME_STEP, 12
                                ),
                                "physical_time_end": round(
                                    time_end * SOURCE_TIME_STEP, 12
                                ),
                                "x_start": x_start,
                                "x_end": x_end,
                                "y_start": y_start,
                                "y_end": y_end,
                                "z_start": z_start,
                                "z_end": z_end,
                                "query_id": query["query_id"],
                                "query_sha256": query["query_sha256"],
                            }
                        )
    if len(candidates) != EXPECTED_CANDIDATES:
        raise AssertionError(
            f"expected {EXPECTED_CANDIDATES} candidates, found {len(candidates)}"
        )
    if [row["ordinal"] for row in candidates] != list(range(EXPECTED_CANDIDATES)):
        raise AssertionError("candidate ordinals must be continuous")
    if len({row["logical_sample_id"] for row in candidates}) != EXPECTED_CANDIDATES:
        raise AssertionError("logical sample IDs must be unique")
    assert_space_time_disjoint(candidates)
    return candidates


def assert_space_time_disjoint(candidates: Iterable[dict[str, Any]]) -> None:
    """Prove non-overlap independently inside every simulation trajectory."""
    by_simulation: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_simulation.setdefault(candidate["simulation_id"], []).append(candidate)
    for simulation_id, simulation_rows in by_simulation.items():
        by_time: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for candidate in simulation_rows:
            interval = (int(candidate["time_start"]), int(candidate["time_end"]))
            by_time.setdefault(interval, []).append(candidate)
        intervals = sorted(by_time)
        for left, right in zip(intervals, intervals[1:]):
            if left[1] >= right[0]:
                raise AssertionError(
                    f"time windows overlap in {simulation_id}: {left} and {right}"
                )
        for interval, group in by_time.items():
            if len(group) != CUBES_PER_AXIS**3:
                raise AssertionError(
                    f"incomplete spatial partition in {simulation_id} at {interval}"
                )
            for index, left in enumerate(group):
                for right in group[index + 1 :]:
                    overlaps_x = (
                        left["x_start"] <= right["x_end"]
                        and right["x_start"] <= left["x_end"]
                    )
                    overlaps_y = (
                        left["y_start"] <= right["y_end"]
                        and right["y_start"] <= left["y_end"]
                    )
                    overlaps_z = (
                        left["z_start"] <= right["z_end"]
                        and right["z_start"] <= left["z_end"]
                    )
                    if overlaps_x and overlaps_y and overlaps_z:
                        raise AssertionError(
                            f"spatial cubes overlap in {simulation_id} at {interval}"
                        )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return {"path": str(path), "count": count, "sha256": sha256_file(path)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object at {path}:{line_number}")
            rows.append(row)
    return rows
