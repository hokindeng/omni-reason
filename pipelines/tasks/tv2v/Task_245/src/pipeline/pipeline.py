"""Generate Task 245 four-file samples from acquired The Well trajectories."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core.sample import TaskSample, validate_sample, write_sample

from .config import (
    CANDIDATE_MANIFEST_SHA256,
    CUBE_SIZE,
    DATASET_NAME,
    FPS,
    GRID_SPACING,
    HEIGHT,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    S3_RAW_PREFIX,
    SOURCE_CONFIGURATION,
    SOURCE_LICENSE,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    TASK,
    TIME_FRAMES,
    WIDTH,
)
from .manifest import build_candidates, build_query_plan, load_jsonl, sha256_file
from .renderer import compute_vorticity, render_pair
from .the_well import validate_inventory_record


def _select_candidates(
    records: list[dict[str, Any]],
    *,
    num_samples: int | None,
    ordinals: list[int] | None,
) -> list[dict[str, Any]]:
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        return records[:num_samples]
    if ordinals is None:
        return records
    if len(set(ordinals)) != len(ordinals) or any(value < 0 for value in ordinals):
        raise ValueError("ordinals must contain unique non-negative integers")
    by_ordinal = {int(record["ordinal"]): record for record in records}
    missing = set(ordinals) - set(by_ordinal)
    if missing:
        raise ValueError(f"unknown ordinals: {sorted(missing)}")
    return [by_ordinal[value] for value in ordinals]


def _crop_cube(field: np.ndarray, candidate: dict[str, Any]) -> np.ndarray:
    z0 = int(candidate["z_start"])
    y0 = int(candidate["y_start"])
    x0 = int(candidate["x_start"])
    cropped = field[
        :,
        z0 : z0 + CUBE_SIZE,
        y0 : y0 + CUBE_SIZE,
        x0 : x0 + CUBE_SIZE,
        :,
    ]
    expected = (TIME_FRAMES, CUBE_SIZE, CUBE_SIZE, CUBE_SIZE, 3)
    if cropped.shape != expected:
        raise ValueError(
            f"candidate {candidate['sample_id']} crop {cropped.shape} differs from {expected}"
        )
    return np.ascontiguousarray(cropped, dtype=np.float32)


def generate(
    candidate_manifest: Path,
    raw_inventory: Path,
    raw_root: Path,
    output_root: Path,
    commit: str,
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> dict[str, Any]:
    candidate_manifest_sha256 = sha256_file(candidate_manifest)
    if candidate_manifest_sha256 != CANDIDATE_MANIFEST_SHA256:
        raise ValueError("candidate manifest does not match the frozen Task 245 census")
    all_candidates = load_jsonl(candidate_manifest)
    if all_candidates != build_candidates(build_query_plan()):
        raise ValueError("candidate manifest content does not match the deterministic plan")
    candidates = _select_candidates(
        all_candidates, num_samples=num_samples, ordinals=ordinals
    )
    inventory_rows = load_jsonl(raw_inventory)
    inventory_by_query = {row["query_id"]: row for row in inventory_rows}
    if len(inventory_by_query) != len(inventory_rows):
        raise ValueError("raw inventory contains duplicate query IDs")
    raw_inventory_sha256 = sha256_file(raw_inventory)
    processed = 0
    skipped = 0
    output_ids: list[str] = []
    cached_query_id: str | None = None
    cached_velocity_trajectory: np.ndarray | None = None
    cached_window_key: tuple[str, int] | None = None
    cached_velocity_window: np.ndarray | None = None
    cached_vorticity_window: np.ndarray | None = None
    for candidate in candidates:
        query_id = candidate["query_id"]
        inventory = inventory_by_query.get(query_id)
        if inventory is None:
            raise ValueError(f"raw inventory is missing query {query_id}")
        if inventory["query_sha256"] != candidate["query_sha256"]:
            raise ValueError(f"query digest mismatch for {candidate['sample_id']}")
        if query_id != cached_query_id:
            cached_velocity_trajectory = validate_inventory_record(inventory, raw_root)
            cached_query_id = query_id
            cached_window_key = None
        assert cached_velocity_trajectory is not None
        window_key = (query_id, int(candidate["time_start"]))
        if window_key != cached_window_key:
            t0 = int(candidate["time_start"])
            cached_velocity_window = np.ascontiguousarray(
                cached_velocity_trajectory[t0 : t0 + TIME_FRAMES], dtype=np.float32
            )
            cached_vorticity_window = compute_vorticity(cached_velocity_window)
            cached_window_key = window_key
        assert cached_velocity_window is not None and cached_vorticity_window is not None
        velocity_cube = _crop_cube(cached_velocity_window, candidate)
        vorticity_cube = _crop_cube(cached_vorticity_window, candidate)
        with tempfile.TemporaryDirectory(prefix=f"{candidate['sample_id']}.") as name:
            temporary = Path(name)
            render_stats = render_pair(
                velocity_cube,
                vorticity_cube,
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
                time_start=int(candidate["time_start"]),
            )
            source = {
                "dataset": DATASET_NAME,
                "split": candidate["split"],
                "sample_id": candidate["logical_sample_id"],
                "uri": f"{S3_RAW_PREFIX}/trajectories/{query_id}.npy",
            }
            optional = {
                "simulation_id": candidate["simulation_id"],
                "source_repository": SOURCE_REPOSITORY,
                "source_revision": SOURCE_REVISION,
                "source_license": SOURCE_LICENSE,
                "source_configuration": SOURCE_CONFIGURATION,
                "source_split": candidate["source_split"],
                "source_path": candidate["source_path"],
                "trajectory_index": candidate["trajectory_index"],
                "time_window_index": candidate["time_window_index"],
                "time_index_range_inclusive": [
                    candidate["time_start"],
                    candidate["time_end"],
                ],
                "normalized_time_range": [
                    candidate["physical_time_start"],
                    candidate["physical_time_end"],
                ],
                "spatial_cube_grid_indices_inclusive": {
                    "x": [candidate["x_start"], candidate["x_end"]],
                    "y": [candidate["y_start"], candidate["y_end"]],
                    "z": [candidate["z_start"], candidate["z_end"]],
                },
                "query_id": query_id,
                "query_sha256": candidate["query_sha256"],
                "source_shard_sha256": inventory["source_shard_sha256"],
                "raw_npy_sha256": inventory["npy_sha256"],
                "raw_array_sha256": inventory["array_sha256"],
                "candidate_manifest_sha256": candidate_manifest_sha256,
                "raw_inventory_sha256": raw_inventory_sha256,
                "source_array_order": "time,z,y,x,component(x,y,z)",
                "source_grid_indexing": "zero-based-inclusive",
                "source_boundary_condition": "OPEN",
                "grid_spacing_xyz": [round(GRID_SPACING, 12)] * 3,
                "input_encoding": "speed magnitude and projected velocity arrows",
                "target_encoding": "vorticity magnitude and projected vorticity arrows",
                "slice_planes": ["XY", "XZ", "YZ"],
                "center_slice_index_zero_based": CUBE_SIZE // 2,
                **render_stats,
            }
            status, destination = write_sample(
                TaskSample(
                    sample_id=candidate["sample_id"],
                    input_video=temporary / "input_video.mp4",
                    target_video=temporary / "target_video.mp4",
                    prompt=PROMPT,
                    task=TASK,
                    source=source,
                    pipeline={
                        "name": PIPELINE_NAME,
                        "version": PIPELINE_VERSION,
                        "commit": commit,
                    },
                    optional=optional,
                ),
                output_root,
            )
        metadata = validate_sample(destination, commit, candidate["sample_id"])
        for role in ("input", "target"):
            media = metadata["media"][role]
            if (
                media["num_frames"] != TIME_FRAMES
                or media["width"] != WIDTH
                or media["height"] != HEIGHT
                or abs(float(media["fps"]) - FPS) > 1e-9
            ):
                raise ValueError(f"wrong {role} media contract: {candidate['sample_id']}")
        processed += status == "written"
        skipped += status == "skipped"
        output_ids.append(candidate["sample_id"])
    return {
        "candidate_count": len(candidates),
        "processed": processed,
        "skipped": skipped,
        "failed": 0,
        "sample_ids": output_ids,
    }
