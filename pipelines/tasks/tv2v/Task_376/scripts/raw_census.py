#!/usr/bin/env python3
"""Scan the complete train source fields on approved remote compute."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.candidates import build_candidates
from src.pipeline.config import (
    G0_M_S2,
    RAW_STORE_URI,
    T2M_RANGE_CELSIUS,
    Z500_RANGE_METERS,
)
from src.pipeline.zarr_reader import WeatherBenchReader

TRAIN_TIMESTEPS = 5296 * 16


def _hist_quantile(histogram: np.ndarray, edges: np.ndarray, q: float) -> float:
    target = q * histogram.sum()
    index = int(np.searchsorted(np.cumsum(histogram), target, side="left"))
    index = min(max(index, 0), len(edges) - 2)
    return float((edges[index] + edges[index + 1]) / 2.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default=RAW_STORE_URI)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    reader = WeatherBenchReader(args.raw_root)
    z_edges = np.linspace(3000.0, 7000.0, 4001)
    t_edges = np.linspace(-120.0, 80.0, 4001)
    chunk_count = TRAIN_TIMESTEPS // 8

    def scan(chunk_index: int):
        geo, _ = reader._decode(
            "geopotential", f"{chunk_index}.0.0.0", (8, 13, 240, 121)
        )
        t2m, _ = reader._decode(
            "2m_temperature", f"{chunk_index}.0.0", (8, 240, 121)
        )
        z = np.asarray(geo[:, reader.level_index] / G0_M_S2, dtype=np.float32)
        t = np.asarray(t2m - 273.15, dtype=np.float32)
        z_valid = z[np.isfinite(z)]
        t_valid = t[np.isfinite(t)]
        return {
            "z_hist": np.histogram(z_valid, bins=z_edges)[0],
            "t_hist": np.histogram(t_valid, bins=t_edges)[0],
            "z_min": float(z_valid.min(initial=np.inf)),
            "z_max": float(z_valid.max(initial=-np.inf)),
            "t_min": float(t_valid.min(initial=np.inf)),
            "t_max": float(t_valid.max(initial=-np.inf)),
            "z_invalid": int(z.size - z_valid.size),
            "t_invalid": int(t.size - t_valid.size),
            "z_below": int(np.count_nonzero(z_valid < Z500_RANGE_METERS[0])),
            "z_above": int(np.count_nonzero(z_valid > Z500_RANGE_METERS[1])),
            "t_below": int(np.count_nonzero(t_valid < T2M_RANGE_CELSIUS[0])),
            "t_above": int(np.count_nonzero(t_valid > T2M_RANGE_CELSIUS[1])),
            "count": int(z.size),
        }

    z_hist = np.zeros(len(z_edges) - 1, dtype=np.int64)
    t_hist = np.zeros(len(t_edges) - 1, dtype=np.int64)
    totals = {
        "z_min": np.inf,
        "z_max": -np.inf,
        "t_min": np.inf,
        "t_max": -np.inf,
        "z_invalid": 0,
        "t_invalid": 0,
        "z_below": 0,
        "z_above": 0,
        "t_below": 0,
        "t_above": 0,
        "count": 0,
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(scan, range(chunk_count)):
            z_hist += result.pop("z_hist")
            t_hist += result.pop("t_hist")
            totals["z_min"] = min(totals["z_min"], result.pop("z_min"))
            totals["z_max"] = max(totals["z_max"], result.pop("z_max"))
            totals["t_min"] = min(totals["t_min"], result.pop("t_min"))
            totals["t_max"] = max(totals["t_max"], result.pop("t_max"))
            for key, value in result.items():
                totals[key] += value
    count = totals["count"]
    candidates = build_candidates()
    report = {
        "schema": "task376-raw-census/1",
        "raw_root": args.raw_root,
        "time_count": int(reader.time.size),
        "time_step_hours": sorted(set(np.diff(reader.time).tolist())),
        "first_time_hours_since_1959_01_01": int(reader.time[0]),
        "last_time_hours_since_1959_01_01": int(reader.time[-1]),
        "pressure_levels_hpa": reader.level.tolist(),
        "longitude_count": int(reader.longitude.size),
        "latitude_count": int(reader.latitude.size),
        "canonical_window_count": len(candidates),
        "split_counts": {
            split: sum(candidate.split == split for candidate in candidates)
            for split in ("train", "val", "test")
        },
        "train_field_value_count_per_variable": count,
        "z500_height_m": {
            "min": totals["z_min"],
            "max": totals["z_max"],
            "approx_quantiles_p001_p01_p50_p99_p999": [
                _hist_quantile(z_hist, z_edges, q) for q in (0.001, 0.01, 0.5, 0.99, 0.999)
            ],
            "invalid_count": totals["z_invalid"],
            "display_range": list(Z500_RANGE_METERS),
            "below_display_fraction": totals["z_below"] / count,
            "above_display_fraction": totals["z_above"] / count,
        },
        "t2m_celsius": {
            "min": totals["t_min"],
            "max": totals["t_max"],
            "approx_quantiles_p001_p01_p50_p99_p999": [
                _hist_quantile(t_hist, t_edges, q) for q in (0.001, 0.01, 0.5, 0.99, 0.999)
            ],
            "invalid_count": totals["t_invalid"],
            "display_range": list(T2M_RANGE_CELSIUS),
            "below_display_fraction": totals["t_below"] / count,
            "above_display_fraction": totals["t_above"] / count,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
