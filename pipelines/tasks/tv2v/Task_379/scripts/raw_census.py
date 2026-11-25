#!/usr/bin/env python3
"""Census the extracted official test release and derive quality strata."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.source import SEN12MSTestSource  # noqa: E402


def _gate_b_ordinals(records: list[dict[str, object]]) -> list[int]:
    if not records:
        return []
    chosen: list[int] = []
    for region in ("africa", "america", "asiaEast", "asiaWest", "europa"):
        values = [item for item in records if item["region"] == region]
        if values:
            values.sort(
                key=lambda item: (
                    abs(float(item["maximum_native_cloud_fraction"]) - 0.08),
                    int(item["ordinal"]),
                )
            )
            chosen.append(int(values[0]["ordinal"]))
    extremes = [
        max(records, key=lambda item: float(item["maximum_native_cloud_fraction"])),
        max(records, key=lambda item: int(item["maximum_acquisition_day_offset"])),
        max(records, key=lambda item: int(item["temporal_span_indices"])),
        min(records, key=lambda item: float(item["maximum_native_cloud_fraction"])),
    ]
    for item in extremes:
        ordinal = int(item["ordinal"])
        if ordinal not in chosen:
            chosen.append(ordinal)
        if len(chosen) == 8:
            break
    if len(chosen) < 8:
        for item in records:
            ordinal = int(item["ordinal"])
            if ordinal not in chosen:
                chosen.append(ordinal)
            if len(chosen) == 8:
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--allow-partial-raw", action="store_true")
    args = parser.parse_args()
    source = SEN12MSTestSource(args.raw_root, allow_partial=args.allow_partial_raw)
    candidates, inventory = source.inventory()
    result: dict[str, object] = {
        "schema": "task379-raw-census/1",
        "inventory": inventory,
    }
    if args.quality:
        accepted = []
        excluded = []
        for candidate in candidates:
            selection = source.selection(candidate)
            if selection is None:
                excluded.append(candidate.ordinal)
                continue
            fractions = [item.native_cloud_fraction for item in selection.observations]
            offsets = [item.acquisition_day_offset for item in selection.observations]
            indices = [item.time_index for item in selection.observations]
            accepted.append(
                {
                    "ordinal": candidate.ordinal,
                    "sample_id": candidate.sample_id,
                    "source_id": candidate.source_id,
                    "region": candidate.region,
                    "selected_time_indices": indices,
                    "minimum_native_cloud_fraction": round(min(fractions), 8),
                    "maximum_native_cloud_fraction": round(max(fractions), 8),
                    "mean_native_cloud_fraction": round(statistics.fmean(fractions), 8),
                    "maximum_acquisition_day_offset": max(offsets),
                    "temporal_span_indices": max(indices) - min(indices),
                }
            )
        result.update(
            {
                "accepted_count": len(accepted),
                "excluded_count": len(excluded),
                "excluded_ordinals": excluded,
                "accepted": accepted,
                "gate_b_ordinals": _gate_b_ordinals(accepted),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
