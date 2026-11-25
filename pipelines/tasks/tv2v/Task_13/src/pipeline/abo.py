from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path

from .config import PipelineConfig


def eligible_spins(metadata_path: Path, config: PipelineConfig) -> list[tuple[str, list[dict[str, str]]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with gzip.open(metadata_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped[row["spin_id"]].append(row)
    eligible = []
    expected = list(range(config.abo_source_frames))
    for spin_id in sorted(grouped):
        rows = sorted(grouped[spin_id], key=lambda row: int(row["azimuth"]))
        if [int(row["azimuth"]) for row in rows] != expected:
            continue
        if any(min(int(row["height"]), int(row["width"])) < config.abo_short_edge_min for row in rows):
            continue
        if any(
            max(int(row["height"]), int(row["width"]))
            / min(int(row["height"]), int(row["width"])) > config.abo_aspect_max
            for row in rows
        ):
            continue
        eligible.append((spin_id, rows))
    return eligible


def plans(config: PipelineConfig, n_views: int) -> dict[str, list[int]]:
    config.validate_n_views(n_views)
    centers = [round(index * config.abo_source_frames / n_views) % config.abo_source_frames
               for index in range(n_views)]
    small_arc = []
    for center in centers:
        for delta in range(-config.abo_arc_half_indices, config.abo_arc_half_indices + 1):
            small_arc.extend([(center + delta) % config.abo_source_frames] * config.repeat)
    return {"centers": centers, "small_arc": small_arc, "target": list(range(0, 72, 2))}


def local_frame_paths(frame_dir: Path, spin_id: str) -> list[Path]:
    paths = [Path(frame_dir) / f"{spin_id}_{index:02d}.jpg" for index in range(72)]
    missing = [path for path in paths if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        raise ValueError(f"abo_missing_or_empty_frame:{missing[0].name}")
    return paths
