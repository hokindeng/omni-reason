#!/usr/bin/env python3
"""Choose eight deterministic, risk-stratified Gate B records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import sample_id
from src.pipeline.source import load_manifest


CATEGORIES = (
    "financial_reports",
    "government_tenders",
    "laws_and_regulations",
    "manuals",
    "patents",
    "scientific_articles",
)


def features(record: dict[str, Any]) -> dict[str, int]:
    annotations = record["annotations"]
    roles = {item["category"] for item in annotations}
    areas = [float(item["bbox"][2]) * float(item["bbox"][3]) for item in annotations]
    return {
        "annotations": len(annotations),
        "role_diversity": len(roles),
        "tables": sum(item["category"] == "Table" for item in annotations),
        "pictures": sum(item["category"] == "Picture" for item in annotations),
        "rare_roles": sum(
            item["category"] in {"Formula", "Footnote", "Title"}
            for item in annotations
        ),
        "small_boxes": sum(area < 1025 * 1025 * 0.002 for area in areas),
        "large_visuals": sum(
            item["category"] in {"Picture", "Table"}
            and area > 1025 * 1025 * 0.15
            for item, area in zip(annotations, areas)
        ),
        "clipped_boxes": sum(
            float(item["bbox"][0]) < 0
            or float(item["bbox"][1]) < 0
            or float(item["bbox"][0]) + float(item["bbox"][2]) > 1025
            or float(item["bbox"][1]) + float(item["bbox"][3]) > 1025
            for item in annotations
        ),
    }


def choose(
    records: list[dict[str, Any]],
    excluded: set[int],
) -> dict[str, Any]:
    available = [record for record in records if record["ordinal"] not in excluded]
    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    category_weights: dict[str, tuple[str, ...]] = {
        "financial_reports": ("tables", "annotations", "role_diversity"),
        "government_tenders": ("annotations", "role_diversity", "small_boxes"),
        "laws_and_regulations": ("small_boxes", "annotations", "clipped_boxes"),
        "manuals": ("pictures", "large_visuals", "role_diversity"),
        "patents": ("rare_roles", "role_diversity", "annotations"),
        "scientific_articles": ("rare_roles", "annotations", "role_diversity"),
    }

    def add(stratum: str, reason: str, candidates: list[dict[str, Any]], keys: tuple[str, ...]) -> None:
        candidates = [item for item in candidates if item["ordinal"] not in used]
        if not candidates:
            raise ValueError(f"no unused candidate for {stratum}")
        record = max(
            candidates,
            key=lambda item: tuple(features(item)[key] for key in keys)
            + (-int(item["ordinal"]),),
        )
        observed = features(record)
        used.add(record["ordinal"])
        selected.append(
            {
                "ordinal": record["ordinal"],
                "sample_id": sample_id(record["ordinal"]),
                "stratum": stratum,
                "reason": reason,
                "doc_category": record["doc_category"],
                "features": observed,
                "present_roles": sorted(
                    {item["category"] for item in record["annotations"]}
                ),
            }
        )

    for category in CATEGORIES:
        add(
            f"category-{category}",
            f"category coverage with high-risk {', '.join(category_weights[category])}",
            [item for item in available if item["doc_category"] == category],
            category_weights[category],
        )
    add(
        "global-dense-layout",
        "highest remaining annotation count and role diversity",
        available,
        ("annotations", "role_diversity", "small_boxes"),
    )
    add(
        "global-rare-boundary-layout",
        "rare roles, clipped boxes, and diverse layout coverage",
        available,
        ("rare_roles", "clipped_boxes", "role_diversity", "annotations"),
    )
    return {
        "schema_version": "task239-validation-selection/1",
        "policy": "six document categories plus dense and rare/boundary risk strata",
        "excluded_ordinals": sorted(excluded),
        "sample_count": len(selected),
        "ordinals": [item["ordinal"] for item in selected],
        "samples": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exclude-ordinals", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    excluded = {
        int(value) for value in args.exclude_ordinals.split(",") if value.strip()
    }
    result = choose(load_manifest(args.manifest), excluded)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
