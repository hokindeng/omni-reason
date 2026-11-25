#!/usr/bin/env python3
"""Classify Task 37 endpoint thumbnails for genuine visible plant regions.

This deliberately emits REVIEW rather than PASS for samples without a detected
Input plant. A separate stage-aware decision must establish whether the Target
is still germination-only before a pre-emergence Input can be accepted.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROLES = ("input_first", "input_last", "target_first", "target_last")


def plant_components(path: Path) -> dict[str, Any]:
    with Image.open(path) as opened:
        image = opened.convert("RGB").resize((256, 144), Image.Resampling.BOX)
    pixels = np.asarray(image, dtype=np.int16)
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    excess_green = 2 * green - red - blue
    saturation = pixels.max(axis=2) - pixels.min(axis=2)
    mask = (
        (green >= 45)
        & (excess_green >= 18)
        & (green * 100 >= red * 104)
        & (green * 100 >= blue * 104)
    )
    seen = np.zeros(mask.shape, dtype=bool)
    height, width = mask.shape
    components: list[dict[str, Any]] = []
    for seed_y, seed_x in np.argwhere(mask):
        if seen[seed_y, seed_x]:
            continue
        queue = deque([(int(seed_y), int(seed_x))])
        seen[seed_y, seed_x] = True
        points_y: list[int] = []
        points_x: list[int] = []
        while queue:
            y, x = queue.pop()
            points_y.append(y)
            points_x.append(x)
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if delta_y == 0 and delta_x == 0:
                        continue
                    next_y = y + delta_y
                    next_x = x + delta_x
                    if (
                        0 <= next_y < height
                        and 0 <= next_x < width
                        and mask[next_y, next_x]
                        and not seen[next_y, next_x]
                    ):
                        seen[next_y, next_x] = True
                        queue.append((next_y, next_x))
        point_y = np.asarray(points_y, dtype=np.int16)
        point_x = np.asarray(points_x, dtype=np.int16)
        component_width = int(point_x.max() - point_x.min() + 1)
        component_height = int(point_y.max() - point_y.min() + 1)
        area = len(points_y)
        aspect = max(
            component_width / component_height,
            component_height / component_width,
        )
        components.append(
            {
                "area_at_256x144": area,
                "width_at_256x144": component_width,
                "height_at_256x144": component_height,
                "aspect_ratio": round(float(aspect), 6),
                "mean_excess_green": round(
                    float(excess_green[point_y, point_x].mean()), 6
                ),
                "mean_saturation": round(
                    float(saturation[point_y, point_x].mean()), 6
                ),
            }
        )
    components.sort(key=lambda item: item["area_at_256x144"], reverse=True)
    qualifying = [
        component
        for component in components
        if component["area_at_256x144"] >= 10
        and component["width_at_256x144"] >= 3
        and component["height_at_256x144"] >= 3
        and component["aspect_ratio"] <= 4.0
        and component["mean_excess_green"] >= 30.0
        and component["mean_saturation"] >= 30.0
    ]
    return {
        "mask_fraction": round(float(mask.mean()), 8),
        "qualifying_component_count": len(qualifying),
        "qualifying_pixel_count_at_256x144": sum(
            item["area_at_256x144"] for item in qualifying
        ),
        "largest_components": components[:5],
        "largest_qualifying_components": qualifying[:5],
        "visible_plant_candidate": bool(qualifying),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--endpoint-audit", type=Path, required=True)
    parser.add_argument("--old-visible-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    endpoint_audit = json.loads(args.endpoint_audit.read_text())
    old_audit = json.loads(args.old_visible_audit.read_text())
    if len(inventory["sources"]) != 1000 or endpoint_audit["endpoint_count"] != 4000:
        raise ValueError("expected exactly 1,000 samples and 4,000 endpoint rows")
    endpoint_root = args.endpoint_audit.parent
    endpoints = {
        (row["index"], row["role"]): row for row in endpoint_audit["rows"]
    }
    old_rows = {row["source_id"]: row for row in old_audit["samples"]}
    rows: list[dict[str, Any]] = []
    for source in inventory["sources"]:
        index = source["index"]
        metrics = {}
        for role in ROLES:
            endpoint = endpoints[index, role]
            metrics[role] = plant_components(endpoint_root / endpoint["thumbnail"])
        annotation_override = None
        if source["release_id"] == "mendeley-germpred-v2":
            annotation = old_rows.get(source["source_id"])
            if annotation is None:
                raise ValueError(
                    "missing source-identity-bound GermPred annotation: "
                    f"{source['source_id']}"
                )
            annotation_override = {
                "method": "germpred-pg-el-annotation",
                "input_first_germinated_count": annotation[
                    "input_first_germinated_count"
                ],
                "input_last_germinated_count": annotation[
                    "input_last_germinated_count"
                ],
            }
        input_visible = (
            metrics["input_first"]["visible_plant_candidate"]
            or metrics["input_last"]["visible_plant_candidate"]
            or bool(
                annotation_override
                and annotation_override["input_first_germinated_count"] > 0
                and annotation_override["input_last_germinated_count"] > 0
            )
        )
        rows.append(
            {
                "index": index,
                "source_id": source["source_id"],
                "release_id": source["release_id"],
                "semantic_profile": source["semantic_profile"],
                "crop": source["crop"],
                "input_visibility": (
                    "VISIBLE_PLANT_CANDIDATE"
                    if input_visible
                    else "NO_VISIBLE_PLANT_REQUIRES_STAGE_REVIEW"
                ),
                "status": "MEASURED_NOT_FINAL",
                "annotation_override": annotation_override,
                "endpoints": metrics,
            }
        )
    counts = Counter(row["input_visibility"] for row in rows)
    release_counts = Counter(
        (row["release_id"], row["input_visibility"]) for row in rows
    )
    payload = {
        "schema": "task37-stage-aware-visible-input-classification/1",
        "status": "MEASURED_NOT_FINAL",
        "policy": {
            "grown_target_requires_visible_input": True,
            "pre_emergence_input_allowed_only_for_germination_only_target": True,
            "no_visible_input_is_not_automatically_passed": True,
        },
        "sample_count": len(rows),
        "counts": dict(sorted(counts.items())),
        "counts_by_release": [
            {"release_id": key[0], "classification": key[1], "count": count}
            for key, count in sorted(release_counts.items())
        ],
        "samples": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "output": str(args.output), **counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
