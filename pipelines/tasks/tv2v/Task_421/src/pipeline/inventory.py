from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .config import (
    DATASET,
    DATASET_REVISION,
    DATASET_SUBSET,
    EPISODES,
    GARMENT_STRATA,
    HEIGHT,
    NATIVE_FPS,
    SOURCE_FRAMES,
    WIDTH,
    WRIST_VIEWS,
)

CAMERAS = {
    "top": "observation.images.top_rgb",
    "left": "observation.images.left_rgb",
    "right": "observation.images.right_rgb",
}


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def garment_stratum(episode_index: int) -> str:
    for start, stop, name in GARMENT_STRATA:
        if start <= episode_index < stop:
            return name
    raise ValueError(f"episode index outside canonical LeHome census: {episode_index}")


def _video_fields(camera: str) -> tuple[str, str, str, str]:
    key = CAMERAS[camera]
    return (
        f"videos/{key}/file_index",
        f"videos/{key}/chunk_index",
        f"videos/{key}/from_timestamp",
        f"videos/{key}/to_timestamp",
    )


def _video_path(root: Path, camera: str, chunk: int, file_index: int) -> Path:
    return (
        root
        / DATASET_SUBSET
        / "videos"
        / CAMERAS[camera]
        / f"chunk-{chunk:03d}"
        / f"file-{file_index:03d}.mp4"
    )


def build_inventory(source_root: Path, raw_manifest: dict[str, Any]) -> dict[str, Any]:
    episode_file = (
        source_root
        / DATASET_SUBSET
        / "meta"
        / "episodes"
        / "chunk-000"
        / "file-000.parquet"
    )
    if not episode_file.is_file():
        raise FileNotFoundError(episode_file)
    table = pq.read_table(episode_file)
    rows = table.to_pylist()
    if len(rows) != EPISODES:
        raise ValueError(f"expected {EPISODES} episodes, found {len(rows)}")
    if [int(row["episode_index"]) for row in rows] != list(range(EPISODES)):
        raise ValueError("episode_index must be the dense canonical range 0..999")
    if sum(int(row["length"]) for row in rows) != SOURCE_FRAMES:
        raise ValueError("source frame census differs from publisher metadata")

    manifest_paths = {item["relative_path"] for item in raw_manifest["objects"]}
    episodes: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for row in rows:
        episode = int(row["episode_index"])
        length = int(row["length"])
        if length <= 0:
            raise ValueError(f"episode {episode} has no frames")
        views: dict[str, Any] = {}
        durations = []
        for camera in CAMERAS:
            file_field, chunk_field, from_field, to_field = _video_fields(camera)
            file_index = int(row[file_field])
            chunk_index = int(row[chunk_field])
            start = float(row[from_field])
            stop = float(row[to_field])
            expected_duration = length / NATIVE_FPS
            if start < 0 or stop <= start or abs((stop - start) - expected_duration) > 1e-5:
                raise ValueError(f"episode {episode} {camera} timing disagrees with 30 FPS length")
            video_path = _video_path(source_root, camera, chunk_index, file_index)
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            relative = video_path.relative_to(source_root).as_posix()
            if relative not in manifest_paths:
                raise ValueError(f"Raw manifest does not bind {relative}")
            views[camera] = {
                "relative_path": relative,
                "chunk_index": chunk_index,
                "file_index": file_index,
                "from_timestamp": start,
                "to_timestamp": stop,
            }
            durations.append(stop - start)
        if max(durations) - min(durations) > 1e-9:
            raise ValueError(f"episode {episode} camera durations are not synchronized")
        base = {
            "episode_index": episode,
            "garment_stratum": garment_stratum(episode),
            "task": list(row["tasks"]),
            "length": length,
            "fps": NATIVE_FPS,
            "width": WIDTH,
            "height": HEIGHT,
            "views": views,
        }
        episodes.append(base)
        for view in WRIST_VIEWS:
            candidates.append(
                {
                    "candidate_index": len(candidates),
                    "episode_index": episode,
                    "garment_stratum": base["garment_stratum"],
                    "target_view": view,
                    "length": length,
                    "fps": NATIVE_FPS,
                    "width": WIDTH,
                    "height": HEIGHT,
                    "input": views["top"],
                    "target": views[view],
                }
            )

    inventory: dict[str, Any] = {
        "schema_version": "task421-lehome-source-inventory/1",
        "inventory_scope": "complete-upstream-release",
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "dataset_subset": DATASET_SUBSET,
        "source_license": "Apache-2.0",
        "native_fps": NATIVE_FPS,
        "episode_count": len(episodes),
        "source_frame_count": sum(row["length"] for row in episodes),
        "candidate_count": len(candidates),
        "garment_strata": {
            name: sum(row["garment_stratum"] == name for row in episodes)
            for _, _, name in GARMENT_STRATA
        },
        "target_views": {
            view: sum(row["target_view"] == view for row in candidates)
            for view in WRIST_VIEWS
        },
        "raw_manifest_sha256": canonical_sha256(raw_manifest),
        "raw_objects": raw_manifest["objects"],
        "episodes": episodes,
        "candidates": candidates,
    }
    inventory["inventory_sha256"] = canonical_sha256(inventory)
    return inventory


def select_gate_b(inventory: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = inventory["candidates"]
    selected: list[dict[str, Any]] = []
    for start, stop, stratum in GARMENT_STRATA:
        midpoint = start + (stop - start) // 2
        for view in WRIST_VIEWS:
            matches = [
                row
                for row in candidates
                if row["episode_index"] == midpoint and row["target_view"] == view
            ]
            if len(matches) != 1:
                raise ValueError(f"cannot select exactly one {stratum}/{view} Gate B sample")
            selected.append(matches[0])
    if len(selected) != 8:
        raise AssertionError("Gate B must contain exactly eight samples")
    return selected
