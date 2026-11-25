from __future__ import annotations

from collections import defaultdict
from typing import Any

from .census import digest


SPLIT_QUOTAS = {"train": 3, "validation": 3, "test": 2}


def select_gate_b_candidates(
    inventory: dict[str, Any],
    census: dict[str, Any],
) -> dict[str, Any]:
    records = inventory["records"]
    candidates = census["candidates"]
    by_sequence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_sequence[candidate["sequence"]].append(candidate)

    selected: list[dict[str, Any]] = []
    selected_sources: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        quota = SPLIT_QUOTAS[split]
        eligible = [
            row
            for row in records
            if row["split"] == split and row["candidate_count"] >= quota
        ]
        if not eligible:
            raise ValueError(f"no Gate B source can satisfy split quota: {split}")
        source = min(
            eligible,
            key=lambda row: (
                sum(
                    row["assets"][kind]["bytes"]
                    for kind in (
                        "images_rectified_left",
                        "images_rectified_right",
                        "disparity_image",
                    )
                ),
                row["sequence"],
            ),
        )
        rows = by_sequence[source["sequence"]]
        indexes = (
            [0]
            if quota == 1
            else sorted(
                {
                    round(index * (len(rows) - 1) / (quota - 1))
                    for index in range(quota)
                }
            )
        )
        if len(indexes) != quota:
            raise ValueError(f"Gate B selection collapsed duplicate indexes: {split}")
        selected.extend(rows[index] for index in indexes)
        selected_sources.append(
            {
                "sequence": source["sequence"],
                "split": split,
                "archive_bytes": sum(
                    source["assets"][kind]["bytes"]
                    for kind in (
                        "images_rectified_left",
                        "images_rectified_right",
                        "disparity_image",
                    )
                ),
                "selected_candidate_ordinals": [
                    rows[index]["ordinal"] for index in indexes
                ],
            }
        )

    selected.sort(key=lambda row: row["ordinal"])
    value = {
        "schema_version": "task394-gate-b-selection/1",
        "selection_policy": (
            "smallest complete official source archive per internal split, then "
            "evenly spaced complete windows; fixed quotas train=3 validation=3 test=2"
        ),
        "coverage_unit_count": len(selected),
        "source_sequence_count": len(selected_sources),
        "sources": selected_sources,
        "candidates": selected,
    }
    value["selection_sha256"] = digest(value)
    return value
