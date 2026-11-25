#!/usr/bin/env python3
"""Census all 2,544 deterministic windows without decoding camera images."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    CAMERA_NAME,
    FRAME_COUNT,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PEDESTRIAN_CATEGORIES,
    WINDOWS_PER_LOG,
)
from src.pipeline.render import project_renderable_actor  # noqa: E402
from src.pipeline.risk import build_risk_lookup  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    Candidate,
    candidate_inventory,
    load_log,
    pair_camera_timestamps,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_camera_timestamps(
    inventory_path: Path, summary_path: Path
) -> dict[tuple[str, str], list[int]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if _sha256(inventory_path) != summary["upstream_inventory_sha256"]:
        raise ValueError("upstream inventory SHA-256 differs from frozen summary")
    result: dict[tuple[str, str], list[int]] = {}
    marker = f"/sensors/cameras/{CAMERA_NAME}/"
    with inventory_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            relative_key = str(json.loads(line)["relative_key"])
            if marker not in relative_key or not relative_key.endswith(".jpg"):
                continue
            parts = relative_key.split("/")
            if parts[:2] != ["av2", "sensor"] or len(parts) != 8:
                raise ValueError(f"unexpected camera inventory key: {relative_key}")
            split, log_id = parts[2], parts[3]
            result.setdefault((split, log_id), []).append(int(Path(parts[-1]).stem))
    for key, timestamps in result.items():
        ordered = sorted(set(timestamps))
        if len(ordered) != len(timestamps) or len(ordered) < 300:
            raise ValueError(f"incomplete or duplicate camera timestamps for {key}")
        result[key] = ordered
    expected_logs = sum(int(value) for value in summary["log_counts"].values())
    if len(result) != expected_logs:
        raise ValueError("camera inventory log count differs from frozen summary")
    return result


def census_log(
    raw_root: str,
    split: str,
    log_id: str,
    first_ordinal: int,
    camera_timestamps: list[int],
) -> list[dict[str, object]]:
    log = load_log(Path(raw_root), split, log_id, camera_timestamps)
    rows_by_timestamp: dict[int, list[dict[str, object]]] = {}
    for row in log.annotations:
        rows_by_timestamp.setdefault(int(row["timestamp_ns"]), []).append(row)
    risks = build_risk_lookup(log.annotations, log.poses)
    records: list[dict[str, object]] = []
    for window_index in range(WINDOWS_PER_LOG):
        start = window_index * FRAME_COUNT
        annotation_timestamps = log.annotation_timestamps[start : start + FRAME_COUNT]
        paired_timestamps = pair_camera_timestamps(
            annotation_timestamps, camera_timestamps
        )
        risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}
        actor_types = {"vehicle": 0, "pedestrian": 0}
        distinct_tracks: set[str] = set()
        finite_ttc: list[float] = []
        rendered_distances: list[float] = []
        projected_box_areas: list[float] = []
        frame_counts: list[int] = []
        frames_with_pedestrian = 0
        for annotation_timestamp, camera_timestamp in zip(
            annotation_timestamps, paired_timestamps
        ):
            frame_count = 0
            frame_has_pedestrian = False
            for row in rows_by_timestamp[annotation_timestamp]:
                projected_actor = project_renderable_actor(
                    row,
                    log.poses[annotation_timestamp],
                    log.poses[camera_timestamp],
                    log.camera,
                )
                if projected_actor is None:
                    continue
                frame_count += 1
                rendered_distances.append(
                    float(np.hypot(float(row["tx_m"]), float(row["ty_m"])))
                )
                visible_width = max(
                    0.0,
                    min(projected_actor.box_right, OUTPUT_WIDTH)
                    - max(projected_actor.box_left, 0.0),
                )
                visible_height = max(
                    0.0,
                    min(projected_actor.box_bottom, OUTPUT_HEIGHT)
                    - max(projected_actor.box_top, 0.0),
                )
                projected_box_areas.append(visible_width * visible_height)
                track_uuid = str(row["track_uuid"])
                distinct_tracks.add(track_uuid)
                actor_type = (
                    "pedestrian"
                    if str(row["category"]) in PEDESTRIAN_CATEGORIES
                    else "vehicle"
                )
                actor_types[actor_type] += 1
                frame_has_pedestrian = (
                    frame_has_pedestrian or actor_type == "pedestrian"
                )
                risk = risks[(annotation_timestamp, track_uuid)]
                risk_counts[risk.level] += 1
                if risk.ttc_seconds is not None:
                    finite_ttc.append(risk.ttc_seconds)
            frame_counts.append(frame_count)
            frames_with_pedestrian += int(frame_has_pedestrian)
        rendered_actor_frames = sum(frame_counts)
        records.append(
            {
                "schema": "task438-candidate-census/1",
                "ordinal": first_ordinal + window_index,
                "sample_id": (
                    "Task_438_time_to_collision_risk_visualization_"
                    f"{first_ordinal + window_index:09d}"
                ),
                "split": split,
                "log_id": log_id,
                "window_index": window_index,
                "annotation_start_timestamp_ns": annotation_timestamps[0],
                "annotation_end_timestamp_ns": annotation_timestamps[-1],
                "maximum_pair_offset_ms": round(
                    max(
                        abs(first - second)
                        for first, second in zip(
                            annotation_timestamps, paired_timestamps
                        )
                    )
                    / 1e6,
                    6,
                ),
                "rendered_actor_frame_count": rendered_actor_frames,
                "mean_rendered_actors_per_frame": round(
                    rendered_actor_frames / FRAME_COUNT, 3
                ),
                "peak_rendered_actors_in_frame": max(frame_counts),
                "distinct_rendered_actor_count": len(distinct_tracks),
                "actor_type_frame_counts": actor_types,
                "frames_with_pedestrian": frames_with_pedestrian,
                "risk_actor_frame_counts": risk_counts,
                "minimum_ttc_seconds": (
                    round(min(finite_ttc), 3) if finite_ttc else None
                ),
                "minimum_rendered_actor_distance_m": (
                    round(min(rendered_distances), 3) if rendered_distances else None
                ),
                "maximum_visible_projected_box_area_px2": (
                    round(max(projected_box_areas), 3) if projected_box_areas else None
                ),
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    camera_timestamps = load_camera_timestamps(args.inventory, args.summary)
    candidates = candidate_inventory(args.raw_root, args.summary, require_full=True)
    tasks = []
    for first_ordinal in range(0, len(candidates), WINDOWS_PER_LOG):
        candidate: Candidate = candidates[first_ordinal]
        tasks.append(
            (
                str(args.raw_root),
                candidate.split,
                candidate.log_id,
                first_ordinal,
                camera_timestamps[(candidate.split, candidate.log_id)],
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{args.output.name}.", dir=args.output.parent
    )
    try:
        with os.fdopen(temporary_fd, "w", encoding="utf-8", newline="\n") as handle:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                for per_log in executor.map(census_log, *zip(*tasks)):
                    for record in per_log:
                        handle.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
        Path(temporary_name).replace(args.output)
    finally:
        temporary = Path(temporary_name)
        if temporary.exists():
            temporary.unlink()
    print(
        json.dumps(
            {
                "schema": "task438-candidate-census-result/1",
                "candidate_count": len(candidates),
                "output": str(args.output),
                "sha256": _sha256(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
