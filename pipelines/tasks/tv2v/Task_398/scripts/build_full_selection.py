#!/usr/bin/env python3
"""Create the deterministic, archive-covering 10k Task 398 Full selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TARGET = 10_000
SEED = "task398-full-v021-10k-stratified-2026-09-11"
REQUIRED_ARCHIVES = {"backup.tar.gz", "backup2.tar.gz"}
EXPECTED_CANDIDATE_INVENTORY_SHA256 = (
    "592d4fd94cf4dbced8f79da243ea6ede4138dc19b588311023c869119002374c"
)
EXPECTED_SELECTION_SHA256 = (
    "8970b534dbcf718621d3b5240f1cfca6a088a841dd0a7cd2cf88aa4c2bc7db12"
)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def resolution_bucket(item: dict[str, Any]) -> str:
    w, h = int(item["declared_width"]), int(item["declared_height"])
    if w >= 1920 or h >= 1080:
        return "uhd"
    if w >= 1280 or h >= 720:
        return "hd"
    if w >= 640 or h >= 480:
        return "sd"
    return "small"


def mos_bucket(item: dict[str, Any], bounds: list[float]) -> str:
    value = float(item["mos"])
    for index, bound in enumerate(bounds):
        if value <= bound:
            return f"q{index:02d}"
    return f"q{len(bounds):02d}"


def proportional_counts(total: int, weights: dict[str, int]) -> dict[str, int]:
    if not weights or total < 0 or total > sum(weights.values()):
        raise ValueError("invalid proportional allocation")
    raw = {key: total * value / sum(weights.values()) for key, value in weights.items()}
    counts = {key: min(weights[key], math.floor(value)) for key, value in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(weights, key=lambda key: (-(raw[key] - math.floor(raw[key])), key))
    for key in order:
        if remaining == 0:
            break
        if counts[key] < weights[key]:
            counts[key] += 1
            remaining -= 1
    if remaining:
        raise ValueError("could not allocate requested selection")
    return counts


def rank(item: dict[str, Any]) -> str:
    payload = f"{SEED}|{item['index']}|{item['source_name']}".encode()
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    inventory = json.loads(args.candidate_inventory.read_text(encoding="utf-8"))
    if inventory.get("candidate_inventory_sha256") != EXPECTED_CANDIDATE_INVENTORY_SHA256:
        raise ValueError("candidate inventory differs from the frozen Task 398 census")
    candidates = list(inventory["candidates"])
    if len(candidates) < TARGET:
        raise ValueError("candidate inventory is smaller than target")
    mos_values = sorted(float(item["mos"]) for item in candidates)
    bounds = [mos_values[math.ceil(len(mos_values) * q / 10) - 1] for q in range(1, 10)]
    for item in candidates:
        item["_archive"] = item["source_name"].split("/", 1)[0] + ".tar.gz"
        item["_mos_bucket"] = mos_bucket(item, bounds)
        item["_resolution_bucket"] = resolution_bucket(item)
        item["_rank"] = rank(item)

    forced = [item for item in candidates if item["_archive"] in REQUIRED_ARCHIVES]
    selected: list[dict[str, Any]] = list(forced)
    remaining = [item for item in candidates if item not in forced]
    need = TARGET - len(selected)

    # Allocate the non-forced remainder proportionally across the combined
    # annotation/split/MOS-decile/resolution strata, then rank within strata.
    strata: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in remaining:
        key = (item["annotation_file"], item["split"], item["_mos_bucket"], item["_resolution_bucket"])
        strata[key].append(item)
    sizes = {canonical(key): len(values) for key, values in strata.items()}
    allocations = proportional_counts(need, sizes)
    for key, values in strata.items():
        amount = allocations[canonical(key)]
        selected.extend(sorted(values, key=lambda item: item["_rank"])[:amount])

    # Repair rounding-induced archive holes while preserving the total count.
    selected_indices = {item["index"] for item in selected}
    missing_archives = sorted({item["_archive"] for item in candidates} - {item["_archive"] for item in selected})
    for archive in missing_archives:
        replacement = min(
            (item for item in candidates if item["_archive"] == archive and item["index"] not in selected_indices),
            key=lambda item: item["_rank"],
        )
        removable = min(
            (item for item in selected if item["_archive"] not in REQUIRED_ARCHIVES and item["index"] not in {x["index"] for x in forced}),
            key=lambda item: item["_rank"],
            default=None,
        )
        if removable is None:
            raise ValueError("cannot repair archive coverage")
        selected.remove(removable)
        selected.append(replacement)
        selected_indices.add(replacement["index"])

    if len(selected) != TARGET or len({item["index"] for item in selected}) != TARGET:
        raise ValueError("selection cardinality or uniqueness failed")
    selected.sort(key=lambda item: item["index"])
    clean = [{key: value for key, value in item.items() if not key.startswith("_")} for item in selected]
    output = {
        "schema_version": "task-398-full-selection/1",
        "task": {"id": "Task_398", "name": "perceptual_video_quality_score_visualization"},
        "selection_policy": "forced-risk-archives-plus-proportional-annotation-split-mos-decile-resolution-strata",
        "seed": SEED,
        "source_candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "target_count": TARGET,
        "forced_archives": sorted(REQUIRED_ARCHIVES),
        "candidates": clean,
    }
    output["selection_sha256"] = digest(output)
    if output["selection_sha256"] != EXPECTED_SELECTION_SHA256:
        raise ValueError("10k Full selection differs from the frozen Task 398 selection")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "task-398-full-selection-summary/1",
        "selection_sha256": output["selection_sha256"],
        "candidate_count": TARGET,
        "annotation_file_counts": dict(sorted(Counter(item["annotation_file"] for item in clean).items())),
        "split_counts": dict(sorted(Counter(item["split"] for item in clean).items())),
        "archive_count": len({item["source_name"].split("/", 1)[0] for item in clean}),
        "archive_counts": dict(sorted(Counter(item["source_name"].split("/", 1)[0] for item in clean).items())),
        "mos_decile_counts": dict(sorted(Counter(mos_bucket(item, bounds) for item in clean).items())),
        "resolution_bucket_counts": dict(sorted(Counter(resolution_bucket(item) for item in clean).items())),
    }
    summary["summary_sha256"] = digest(summary)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
