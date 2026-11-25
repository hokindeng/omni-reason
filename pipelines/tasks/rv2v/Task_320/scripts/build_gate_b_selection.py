#!/usr/bin/env python3
"""Build Task320's deterministic eight-unit Gate B Validation selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.config import (  # noqa: E402
    POPULATION_KEY,
    POPULATION_SHA256,
    POPULATION_VERSION_ID,
    SELECTED_OBJECT_INVENTORY_SHA256,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
)
from pipeline.selection import validate_population_manifest  # noqa: E402

SCHEMA = "task320-gate-b-validation-selection/2"
SELECTION_SALT = "task320-gate-b-near-81-frames-v2"
TARGET_FRAME_COUNT = 81
MIN_FRAME_COUNT = 70
MAX_FRAME_COUNT = 91
DATASETS = ("ARCTIC", "EgoDex", "HO-Cap", "HOI4D", "OakInk2")
REQUIRED_STRATA = tuple(
    sorted(
        [f"dataset:{item.lower()}" for item in DATASETS]
        + ["frames:70-91", "scope:hand-arm", "scope:hand-only"]
    )
)
RAW_NAMES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


class SelectionError(RuntimeError):
    """The sealed population cannot satisfy the formal Coverage contract."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def source_order(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        ("hand-only", "hand-arm").index(str(row["replacement_scope"])),
        str(row["embodiment_id"]),
        str(row["source_dataset"]),
        str(row["source_path"]),
        int(row["first_source_tick"]),
        int(row["last_source_tick"]),
        str(row["sample_id"]),
    )


def strata_for(row: dict[str, Any]) -> list[str]:
    dataset = str(row["source_dataset"]).lower()
    scope = str(row["replacement_scope"])
    strata = {
        f"dataset:{dataset}",
        f"scope:{scope}",
    }
    if MIN_FRAME_COUNT <= int(row["frame_count"]) <= MAX_FRAME_COUNT:
        strata.add(f"frames:{MIN_FRAME_COUNT}-{MAX_FRAME_COUNT}")
    return sorted(strata)


def stable_rank(row: dict[str, Any]) -> str:
    return hashlib.sha256(
        f"{SELECTION_SALT}\0{row['sample_id']}".encode("utf-8")
    ).hexdigest()


def _choose(
    candidates: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    uncovered: set[str],
) -> dict[str, Any]:
    selected_ids = {str(item["sample_id"]) for item in selected}
    selected_embodiments = {str(item["embodiment_id"]) for item in selected}
    dataset_counts = Counter(str(item["source_dataset"]) for item in selected)
    eligible = [item for item in candidates if str(item["sample_id"]) not in selected_ids]
    if not eligible:
        raise SelectionError("formal Validation candidate pool is exhausted")

    def score(item: dict[str, Any]) -> tuple[Any, ...]:
        uncovered_gain = len(set(strata_for(item)) & uncovered)
        new_embodiment = str(item["embodiment_id"]) not in selected_embodiments
        return (
            -uncovered_gain,
            -int(new_embodiment),
            abs(int(item["frame_count"]) - TARGET_FRAME_COUNT),
            dataset_counts[str(item["source_dataset"])],
            stable_rank(item),
        )

    return min(eligible, key=score)


def select_samples(population: dict[str, Any]) -> list[dict[str, Any]]:
    rows = sorted(population["samples"], key=source_order)
    candidates: list[dict[str, Any]] = []
    for ordinal, row in enumerate(rows):
        if not MIN_FRAME_COUNT <= int(row["frame_count"]) <= MAX_FRAME_COUNT:
            continue
        candidate = dict(row)
        candidate["canonical_ordinal"] = ordinal
        candidate["canonical_sample_id"] = canonical_sample_id(ordinal)
        candidates.append(candidate)
    uncovered = set(REQUIRED_STRATA)
    selected: list[dict[str, Any]] = []
    while uncovered:
        item = _choose(candidates, selected, uncovered)
        selected.append(item)
        uncovered -= set(strata_for(item))
        if len(selected) > 8:
            raise SelectionError(f"Coverage requires more than eight samples: {uncovered}")
    while len(selected) < 8:
        selected.append(_choose(candidates, selected, uncovered))
    if len({item["embodiment_id"] for item in selected}) != 8:
        raise SelectionError("formal selection must cover eight distinct embodiments")
    return sorted(selected, key=lambda item: str(item["canonical_sample_id"]))


def build(population: dict[str, Any]) -> dict[str, Any]:
    validate_population_manifest(population)
    selected = select_samples(population)
    samples: list[dict[str, Any]] = []
    for row in selected:
        uploads = {
            PurePosixPath(item["key"]).name: {
                field: item[field]
                for field in ("key", "version_id", "bytes", "sha256")
            }
            for item in row["uploads"]
        }
        if set(uploads) != set(RAW_NAMES):
            raise SelectionError(f"Raw upload set differs: {row['sample_id']}")
        samples.append(
            {
                "sample_id": row["canonical_sample_id"],
                "canonical_ordinal": row["canonical_ordinal"],
                "raw_sample_id": row["sample_id"],
                "raw_pool_prefix": row["pool_prefix"],
                "source_dataset": row["source_dataset"],
                "source_path": row["source_path"],
                "replacement_scope": row["replacement_scope"],
                "embodiment_id": row["embodiment_id"],
                "fps": row["fps"],
                "frame_count": row["frame_count"],
                "duration_seconds": row["duration_seconds"],
                "shorter_than_one_second": row["shorter_than_one_second"],
                "strata": strata_for(row),
                "selection_rank": stable_rank(row),
                "raw_objects": {name: uploads[name] for name in RAW_NAMES},
            }
        )
    covered = sorted({stratum for item in samples for stratum in item["strata"]})
    if not set(REQUIRED_STRATA).issubset(covered):
        raise SelectionError("formal selection lacks required Coverage")
    selection = {
        "schema_version": SCHEMA,
        "task": f"{TASK_ID}_{TASK_NAME}",
        "source_revision": SOURCE_REVISION,
        "population_manifest": {
            "s3_key": POPULATION_KEY,
            "version_id": POPULATION_VERSION_ID,
            "bytes": 20_813_208,
            "sha256": POPULATION_SHA256,
            "selected_object_inventory_sha256": SELECTED_OBJECT_INVENTORY_SHA256,
        },
        "source_full_unit_count": 10_000,
        "formal_validation_sample_count": 8,
        "required_strata": list(REQUIRED_STRATA),
        "frame_count_policy": {
            "target": TARGET_FRAME_COUNT,
            "minimum": MIN_FRAME_COUNT,
            "maximum": MAX_FRAME_COUNT,
            "timeline_rule": (
                "Use only the sample's original strictly contiguous frames at its real "
                "FPS; do not pad, interpolate, duplicate, retime, or change playback speed."
            ),
        },
        "selection_policy": (
            "Greedy maximum uncovered-stratum gain over the sealed v3.2 population; "
            "admit only original contiguous 70-91-frame clips, prefer new embodiments, "
            "then minimize absolute distance from the 81-frame target and balance datasets; "
            "resolve remaining ties by salted SHA-256 of the immutable Raw sample ID."
        ),
        "selection_salt": SELECTION_SALT,
        "samples": samples,
    }
    selection["selection_sha256"] = digest_json(selection)
    return selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    payload = args.population_manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != POPULATION_SHA256:
        raise SelectionError("population manifest SHA-256 differs")
    selection = build(json.loads(payload))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json(selection) + b"\n")
    print(json.dumps({"status": "SELECTED", "output": str(args.output), **{
        "sample_count": len(selection["samples"]),
        "selection_sha256": selection["selection_sha256"],
        "covered_strata": sorted({s for x in selection["samples"] for s in x["strata"]}),
    }}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
