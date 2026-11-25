from __future__ import annotations

import hashlib
import heapq
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .config import (
    DATASET_ORDER,
    GATE_B_SAMPLE_COUNT,
    GATE_B_SAMPLES_PER_DATASET,
    GATE_B_SELECTION_SCHEMA,
    SOURCE_CENSUS_CANDIDATE_COUNT,
    SOURCE_CENSUS_SCHEMA,
    SOURCE_CENSUS_SHA256,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
)


_CANDIDATE_FIELDS = {
    "ordinal",
    "sample_id",
    "dataset",
    "source_video_id",
    "source_video_order",
    "source_track_index",
    "source_query_frame",
    "source_num_frames",
    "output_num_frames",
    "width",
    "height",
    "visible_frames",
    "occluded_frames",
    "visible_intervals",
    "max_displacement_px",
    "minimum_border_distance_px",
}
_CENSUS_FIELDS = {
    "schema",
    "task_id",
    "task_name",
    "candidate_order",
    "archives",
    "candidate_count",
    "candidate_count_by_dataset",
    "first_ordinal",
    "last_ordinal",
    "candidates",
    "census_sha256",
}
_SELECTION_FIELDS = {
    "schema_version",
    "task",
    "source_census",
    "formal_validation_sample_count",
    "dataset_sample_counts",
    "selection_policy",
    "sample_ids",
    "coverage",
    "samples",
    "selection_sha256",
}
_BEAM_WIDTH = 512
_BRANCH_WIDTH = 96


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def source_census_sha256(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("census_sha256", None)
    return hashlib.sha256(_canonical_bytes(unsigned)).hexdigest()


def selection_sha256(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("selection_sha256", None)
    return hashlib.sha256(_canonical_bytes(unsigned)).hexdigest()


def _require_int(value: Any, field: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _require_finite(value: Any, field: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{field} must be a finite number >= {minimum}")
    return result


def _expected_archives() -> list[dict[str, Any]]:
    return [
        {
            "dataset": spec.key,
            "uri": spec.archive_uri,
            "bytes": spec.archive_bytes,
            "sha256": spec.archive_sha256,
            "version_id": spec.archive_version_id,
        }
        for spec in DATASET_ORDER
    ]


def validate_source_census(
    value: dict[str, Any],
    *,
    expected_sha256: str = SOURCE_CENSUS_SHA256,
    expected_candidate_count: int = SOURCE_CENSUS_CANDIDATE_COUNT,
) -> list[dict[str, Any]]:
    if set(value) != _CENSUS_FIELDS:
        raise ValueError("source census top-level fields differ")
    if value.get("schema") != SOURCE_CENSUS_SCHEMA:
        raise ValueError(f"source census must use {SOURCE_CENSUS_SCHEMA}")
    if value.get("task_id") != TASK_ID or value.get("task_name") != TASK_NAME:
        raise ValueError("source census Task identity differs")
    if value.get("archives") != _expected_archives():
        raise ValueError("source census archive identities differ")
    if value.get("candidate_order") != [
        "dataset:davis,rgb_stacking",
        "video:unicode_name_or_publisher_index",
        "track:publisher_index",
    ]:
        raise ValueError("source census candidate ordering contract differs")
    observed_digest = source_census_sha256(value)
    if value.get("census_sha256") != observed_digest:
        raise ValueError("source census embedded digest differs")
    if observed_digest != expected_sha256:
        raise ValueError("source census is not the pinned version-bound census")

    candidates = value.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != expected_candidate_count:
        raise ValueError("source census candidate count differs")
    if value.get("candidate_count") != len(candidates):
        raise ValueError("source census declared candidate count differs")
    if value.get("first_ordinal") != 0 or value.get("last_ordinal") != len(candidates) - 1:
        raise ValueError("source census ordinal range differs")

    dataset_keys = [spec.key for spec in DATASET_ORDER]
    dataset_rank = {key: index for index, key in enumerate(dataset_keys)}
    dataset_counts: Counter[str] = Counter()
    previous_rank = -1
    source_identities: set[tuple[str, str, int]] = set()
    validated: list[dict[str, Any]] = []
    for ordinal, raw_record in enumerate(candidates):
        field = f"candidates[{ordinal}]"
        if not isinstance(raw_record, dict) or set(raw_record) != _CANDIDATE_FIELDS:
            raise ValueError(f"{field} fields differ from the sealed census schema")
        record = dict(raw_record)
        if _require_int(record["ordinal"], f"{field}.ordinal") != ordinal:
            raise ValueError("source census ordinals must be consecutive")
        if record["sample_id"] != canonical_sample_id(ordinal):
            raise ValueError(f"{field}.sample_id is not canonical")
        dataset = record["dataset"]
        if dataset not in dataset_rank:
            raise ValueError(f"{field}.dataset is unknown")
        if dataset_rank[dataset] < previous_rank:
            raise ValueError("source census dataset order differs")
        previous_rank = dataset_rank[dataset]
        dataset_counts[dataset] += 1
        video_id = record["source_video_id"]
        if not isinstance(video_id, str) or not video_id:
            raise ValueError(f"{field}.source_video_id must be non-empty")
        _require_int(record["source_video_order"], f"{field}.source_video_order")
        track_index = _require_int(
            record["source_track_index"], f"{field}.source_track_index"
        )
        source_identity = (dataset, video_id, track_index)
        if source_identity in source_identities:
            raise ValueError("source census contains duplicate source track identities")
        source_identities.add(source_identity)

        query_frame = _require_int(
            record["source_query_frame"], f"{field}.source_query_frame"
        )
        source_frames = _require_int(
            record["source_num_frames"], f"{field}.source_num_frames", 2
        )
        output_frames = _require_int(
            record["output_num_frames"], f"{field}.output_num_frames", 2
        )
        if query_frame + output_frames != source_frames:
            raise ValueError(f"{field} query-frame rebase geometry differs")
        width = _require_int(record["width"], f"{field}.width", 1)
        height = _require_int(record["height"], f"{field}.height", 1)
        visible = _require_int(record["visible_frames"], f"{field}.visible_frames", 2)
        occluded = _require_int(record["occluded_frames"], f"{field}.occluded_frames")
        intervals = _require_int(
            record["visible_intervals"], f"{field}.visible_intervals", 1
        )
        if visible + occluded != output_frames or intervals > visible:
            raise ValueError(f"{field} visibility counts differ")
        _require_finite(
            record["max_displacement_px"], f"{field}.max_displacement_px"
        )
        border = _require_int(
            record["minimum_border_distance_px"],
            f"{field}.minimum_border_distance_px",
        )
        if border > min(width, height) // 2:
            raise ValueError(f"{field}.minimum_border_distance_px is outside the frame")
        validated.append(record)

    expected_counts = dict(sorted(dataset_counts.items()))
    if value.get("candidate_count_by_dataset") != expected_counts:
        raise ValueError("source census dataset counts differ")
    return validated


def _quantile(values: list[float], numerator: int, denominator: int, *, ceil: bool) -> float:
    ordered = sorted(values)
    scaled = (len(ordered) - 1) * numerator
    index = (
        (scaled + denominator - 1) // denominator
        if ceil
        else scaled // denominator
    )
    return ordered[index]


def _thresholds(candidates: list[dict[str, Any]]) -> dict[str, float | int]:
    output = [float(row["output_num_frames"]) for row in candidates]
    query = [float(row["source_query_frame"]) for row in candidates]
    motion = [float(row["max_displacement_px"]) for row in candidates]
    border = [float(row["minimum_border_distance_px"]) for row in candidates]
    area = [float(row["width"] * row["height"]) for row in candidates]
    result: dict[str, float | int] = {
        "output_short_max": int(_quantile(output, 1, 4, ceil=False)),
        "output_long_min": int(_quantile(output, 3, 4, ceil=True)),
        "query_early_max": int(_quantile(query, 1, 4, ceil=False)),
        "query_late_min": int(_quantile(query, 3, 4, ceil=True)),
        "motion_small_max": round(_quantile(motion, 1, 4, ceil=False), 6),
        "motion_large_min": round(_quantile(motion, 3, 4, ceil=True), 6),
        "border_near_max": int(_quantile(border, 1, 4, ceil=False)),
        "resolution_small_area_max": int(_quantile(area, 1, 4, ceil=False)),
        "resolution_large_area_min": int(_quantile(area, 3, 4, ceil=True)),
    }
    if min(query) < max(query) and result["query_late_min"] <= result["query_early_max"]:
        result["query_late_min"] = int(max(query))
    return result


def _target_strata(
    candidates: list[dict[str, Any]], thresholds: dict[str, float | int]
) -> list[str]:
    targets = [f"dataset:{spec.key}" for spec in DATASET_ORDER]
    if min(row["output_num_frames"] for row in candidates) < max(
        row["output_num_frames"] for row in candidates
    ):
        targets.extend(("duration:short", "duration:long"))
    if min(row["source_query_frame"] for row in candidates) < max(
        row["source_query_frame"] for row in candidates
    ):
        targets.extend(("query:early", "query:late"))
    if any(row["occluded_frames"] == 0 for row in candidates):
        targets.append("visibility:always-visible")
    if any(row["occluded_frames"] > 0 for row in candidates):
        targets.append("visibility:intermittently-occluded")
    if any(row["visible_intervals"] > 1 for row in candidates):
        targets.append("visibility:multiple-intervals")
    if min(row["max_displacement_px"] for row in candidates) < max(
        row["max_displacement_px"] for row in candidates
    ):
        targets.extend(("motion:small", "motion:large"))
    targets.append("border:near")
    areas = [row["width"] * row["height"] for row in candidates]
    if min(areas) < max(areas):
        targets.extend(("resolution:small-area", "resolution:large-area"))
    return sorted(set(targets))


def _candidate_strata(
    row: dict[str, Any],
    targets: set[str],
    thresholds: dict[str, float | int],
) -> list[str]:
    strata = [f"dataset:{row['dataset']}"]
    checks = (
        ("duration:short", row["output_num_frames"] <= thresholds["output_short_max"]),
        ("duration:long", row["output_num_frames"] >= thresholds["output_long_min"]),
        ("query:early", row["source_query_frame"] <= thresholds["query_early_max"]),
        ("query:late", row["source_query_frame"] >= thresholds["query_late_min"]),
        ("visibility:always-visible", row["occluded_frames"] == 0),
        ("visibility:intermittently-occluded", row["occluded_frames"] > 0),
        ("visibility:multiple-intervals", row["visible_intervals"] > 1),
        ("motion:small", row["max_displacement_px"] <= thresholds["motion_small_max"]),
        ("motion:large", row["max_displacement_px"] >= thresholds["motion_large_min"]),
        (
            "border:near",
            row["minimum_border_distance_px"] <= thresholds["border_near_max"],
        ),
        (
            "resolution:small-area",
            row["width"] * row["height"]
            <= thresholds["resolution_small_area_max"],
        ),
        (
            "resolution:large-area",
            row["width"] * row["height"]
            >= thresholds["resolution_large_area_min"],
        ),
    )
    strata.extend(label for label, matched in checks if label in targets and matched)
    return sorted(set(strata))


def _popcount(value: int) -> int:
    return bin(value).count("1")


@dataclass(frozen=True)
class _State:
    mask: int
    ordinals: tuple[int, ...]
    videos: frozenset[tuple[str, str]]
    last_positions: tuple[int, int]
    quality: int


def _weighted_mask(mask: int, weights: list[int]) -> int:
    return sum(weight for index, weight in enumerate(weights) if mask & (1 << index))


def _state_rank(state: _State, weights: list[int]) -> tuple[Any, ...]:
    return (
        -_weighted_mask(state.mask, weights),
        -_popcount(state.mask),
        -state.quality,
        state.ordinals,
    )


def _select_records(
    candidates: list[dict[str, Any]],
    strata_by_ordinal: dict[int, list[str]],
    targets: list[str],
) -> list[dict[str, Any]]:
    target_bits = {target: 1 << index for index, target in enumerate(targets)}
    full_mask = (1 << len(targets)) - 1
    rows_by_ordinal = {row["ordinal"]: row for row in candidates}
    pools = [
        [row for row in candidates if row["dataset"] == spec.key]
        for spec in DATASET_ORDER
    ]
    for spec, pool in zip(DATASET_ORDER, pools):
        distinct_videos = {(row["dataset"], row["source_video_id"]) for row in pool}
        if len(distinct_videos) < GATE_B_SAMPLES_PER_DATASET:
            raise ValueError(f"{spec.key} lacks four distinct source videos")

    masks = {
        ordinal: sum(target_bits[stratum] for stratum in strata)
        for ordinal, strata in strata_by_ordinal.items()
    }
    target_counts = [
        sum(bool(mask & (1 << index)) for mask in masks.values())
        for index in range(len(targets))
    ]
    if any(count == 0 for count in target_counts):
        raise ValueError("coverage target has no source census candidate")
    weights = [max(1, len(candidates) // count) for count in target_counts]
    schedule = [0] * GATE_B_SAMPLES_PER_DATASET + [1] * GATE_B_SAMPLES_PER_DATASET
    beam = [
        _State(
            mask=0,
            ordinals=(),
            videos=frozenset(),
            last_positions=(-1, -1),
            quality=0,
        )
    ]
    for dataset_index in schedule:
        pool = pools[dataset_index]
        dataset_slots_used = sum(
            1 for previous_index in schedule[: len(beam[0].ordinals)]
            if previous_index == dataset_index
        )
        remaining_dataset_slots = GATE_B_SAMPLES_PER_DATASET - dataset_slots_used - 1
        expanded: list[_State] = []
        for state in beam:
            start = state.last_positions[dataset_index] + 1
            stop = len(pool) - remaining_dataset_slots
            ranked_extensions: list[tuple[tuple[Any, ...], _State]] = []
            for position in range(start, stop):
                row = pool[position]
                video = (row["dataset"], row["source_video_id"])
                if video in state.videos:
                    continue
                candidate_mask = masks[row["ordinal"]]
                combined_mask = state.mask | candidate_mask
                gain = _popcount(combined_mask) - _popcount(state.mask)
                weighted_gain = _weighted_mask(combined_mask, weights) - _weighted_mask(
                    state.mask, weights
                )
                positions = list(state.last_positions)
                positions[dataset_index] = position
                extension = _State(
                    mask=combined_mask,
                    ordinals=state.ordinals + (row["ordinal"],),
                    videos=state.videos | {video},
                    last_positions=(positions[0], positions[1]),
                    quality=state.quality + _popcount(candidate_mask),
                )
                rank = (
                    -weighted_gain,
                    -gain,
                    -_popcount(candidate_mask),
                    row["ordinal"],
                )
                ranked_extensions.append((rank, extension))
            expanded.extend(
                extension
                for _, extension in heapq.nsmallest(
                    _BRANCH_WIDTH, ranked_extensions, key=lambda item: item[0]
                )
            )
        if not expanded:
            raise ValueError("coverage selection search exhausted all candidates")
        expanded.sort(key=lambda state: _state_rank(state, weights))
        beam = expanded[:_BEAM_WIDTH]

    complete = [state for state in beam if state.mask == full_mask]
    if not complete:
        best = min(beam, key=lambda state: _state_rank(state, weights))
        missing = [
            target
            for index, target in enumerate(targets)
            if not best.mask & (1 << index)
        ]
        raise ValueError(f"eight-sample balanced selection cannot cover: {missing}")
    chosen = min(complete, key=lambda state: _state_rank(state, weights))
    result = [rows_by_ordinal[ordinal] for ordinal in chosen.ordinals]
    if [row["ordinal"] for row in result] != sorted(row["ordinal"] for row in result):
        raise ValueError("coverage search did not preserve canonical order")
    return result


def build_gate_b_selection(
    census: dict[str, Any],
    *,
    source_file_sha256: str,
    expected_census_sha256: str = SOURCE_CENSUS_SHA256,
    expected_candidate_count: int = SOURCE_CENSUS_CANDIDATE_COUNT,
) -> dict[str, Any]:
    if len(source_file_sha256) != 64:
        raise ValueError("source census file SHA-256 must contain 64 hex characters")
    try:
        int(source_file_sha256, 16)
    except ValueError as error:
        raise ValueError("source census file SHA-256 must be hexadecimal") from error
    candidates = validate_source_census(
        census,
        expected_sha256=expected_census_sha256,
        expected_candidate_count=expected_candidate_count,
    )
    thresholds = _thresholds(candidates)
    targets = _target_strata(candidates, thresholds)
    target_set = set(targets)
    strata_by_ordinal = {
        row["ordinal"]: _candidate_strata(row, target_set, thresholds)
        for row in candidates
    }
    selected = _select_records(candidates, strata_by_ordinal, targets)
    sample_rows = []
    for row in selected:
        strata = strata_by_ordinal[row["ordinal"]]
        sample_rows.append(
            {
                **row,
                "strata": strata,
                "selection_reason": "Deterministic coverage member: "
                + ", ".join(strata),
            }
        )
    sample_ids = [row["sample_id"] for row in sample_rows]
    coverage = []
    stratum_candidate_counts = {
        target: sum(target in strata_by_ordinal[row["ordinal"]] for row in candidates)
        for target in targets
    }
    for target in targets:
        members = [
            row["sample_id"] for row in sample_rows if target in row["strata"]
        ]
        if not members:
            raise ValueError(f"selection omitted required stratum: {target}")
        coverage.append(
            {"stratum": target, "count": len(members), "sample_ids": members}
        )
    counts = Counter(row["dataset"] for row in sample_rows)
    value: dict[str, Any] = {
        "schema_version": GATE_B_SELECTION_SCHEMA,
        "task": f"{TASK_ID}_{TASK_NAME}",
        "source_census": {
            "schema": census["schema"],
            "census_sha256": census["census_sha256"],
            "file_sha256": source_file_sha256,
            "candidate_count": len(candidates),
            "candidate_count_by_dataset": census["candidate_count_by_dataset"],
            "first_ordinal": census["first_ordinal"],
            "last_ordinal": census["last_ordinal"],
        },
        "formal_validation_sample_count": GATE_B_SAMPLE_COUNT,
        "dataset_sample_counts": dict(sorted(counts.items())),
        "selection_policy": {
            "algorithm": "balanced-deterministic-rarity-coverage-beam/2",
            "sample_count": GATE_B_SAMPLE_COUNT,
            "samples_per_dataset": GATE_B_SAMPLES_PER_DATASET,
            "distinct_source_video_per_sample": True,
            "threshold_policy": "complete-census lower/upper quartiles",
            "thresholds": thresholds,
            "required_strata": targets,
            "stratum_candidate_counts": stratum_candidate_counts,
            "beam_width": _BEAM_WIDTH,
            "branch_width": _BRANCH_WIDTH,
        },
        "sample_ids": sample_ids,
        "coverage": coverage,
        "samples": sample_rows,
    }
    value["selection_sha256"] = selection_sha256(value)
    validate_selection_manifest(value)
    return value


def validate_selection_manifest(value: dict[str, Any]) -> None:
    if set(value) != _SELECTION_FIELDS:
        raise ValueError("selection top-level fields differ")
    if value.get("schema_version") != GATE_B_SELECTION_SCHEMA:
        raise ValueError(f"selection must use {GATE_B_SELECTION_SCHEMA}")
    if value.get("task") != f"{TASK_ID}_{TASK_NAME}":
        raise ValueError("selection Task identity differs")
    if value.get("selection_sha256") != selection_sha256(value):
        raise ValueError("selection digest differs")
    source_census = value.get("source_census")
    if not isinstance(source_census, dict) or set(source_census) != {
        "schema",
        "census_sha256",
        "file_sha256",
        "candidate_count",
        "candidate_count_by_dataset",
        "first_ordinal",
        "last_ordinal",
    }:
        raise ValueError("selection source census identity fields differ")
    if source_census.get("schema") != SOURCE_CENSUS_SCHEMA:
        raise ValueError("selection source census schema differs")
    for field in ("census_sha256", "file_sha256"):
        digest = source_census.get(field)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"selection source census {field} differs")
        try:
            int(digest, 16)
        except ValueError as error:
            raise ValueError(f"selection source census {field} differs") from error
    samples = value.get("samples")
    sample_ids = value.get("sample_ids")
    if (
        not isinstance(samples, list)
        or not isinstance(sample_ids, list)
        or len(samples) != GATE_B_SAMPLE_COUNT
        or len(sample_ids) != GATE_B_SAMPLE_COUNT
        or value.get("formal_validation_sample_count") != GATE_B_SAMPLE_COUNT
    ):
        raise ValueError("formal Gate B selection must contain eight samples")
    if sample_ids != sorted(sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("selection sample IDs must be sorted and unique")
    if [row.get("sample_id") for row in samples] != sample_ids:
        raise ValueError("selection sample records differ from sample_ids")
    for row in samples:
        if not isinstance(row, dict) or set(row) != _CANDIDATE_FIELDS | {
            "strata",
            "selection_reason",
        }:
            raise ValueError("selection sample record fields differ")
        ordinal = _require_int(row.get("ordinal"), "selection ordinal")
        if row.get("sample_id") != canonical_sample_id(ordinal):
            raise ValueError("selection sample identity is not canonical")
        strata = row.get("strata")
        if (
            not isinstance(strata, list)
            or not strata
            or strata != sorted(strata)
            or len(strata) != len(set(strata))
        ):
            raise ValueError("selection sample strata must be sorted and unique")
        if not isinstance(row.get("selection_reason"), str) or not row["selection_reason"]:
            raise ValueError("selection reason must be non-empty")
    observed_counts = dict(sorted(Counter(row.get("dataset") for row in samples).items()))
    expected_counts = {
        spec.key: GATE_B_SAMPLES_PER_DATASET for spec in DATASET_ORDER
    }
    if value.get("dataset_sample_counts") != expected_counts or observed_counts != expected_counts:
        raise ValueError("selection must contain four samples from each dataset")
    videos = {(row.get("dataset"), row.get("source_video_id")) for row in samples}
    if len(videos) != GATE_B_SAMPLE_COUNT:
        raise ValueError("selection source videos must be unique")

    coverage = value.get("coverage")
    if not isinstance(coverage, list) or not coverage:
        raise ValueError("selection Coverage must be non-empty")
    names: set[str] = set()
    union: set[str] = set()
    members_by_stratum: dict[str, set[str]] = {}
    for item in coverage:
        if not isinstance(item, dict) or set(item) != {"stratum", "count", "sample_ids"}:
            raise ValueError("selection Coverage record fields differ")
        name = item["stratum"]
        members = item["sample_ids"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("selection Coverage strata must be unique")
        if (
            not isinstance(members, list)
            or not members
            or members != sorted(members)
            or len(members) != len(set(members))
            or item["count"] != len(members)
            or any(member not in sample_ids for member in members)
        ):
            raise ValueError("selection Coverage members differ")
        names.add(name)
        union.update(members)
        members_by_stratum[name] = set(members)
    if union != set(sample_ids):
        raise ValueError("selection Coverage does not cover every sample")
    required = value.get("selection_policy", {}).get("required_strata")
    if required != sorted(names):
        raise ValueError("selection required strata differ from Coverage")
    policy = value.get("selection_policy")
    if (
        not isinstance(policy, dict)
        or policy.get("algorithm")
        != "balanced-deterministic-rarity-coverage-beam/2"
        or policy.get("sample_count") != GATE_B_SAMPLE_COUNT
        or policy.get("samples_per_dataset") != GATE_B_SAMPLES_PER_DATASET
        or policy.get("distinct_source_video_per_sample") is not True
    ):
        raise ValueError("selection policy differs")
    for row in samples:
        for stratum in row["strata"]:
            if row["sample_id"] not in members_by_stratum.get(stratum, set()):
                raise ValueError("selection Coverage reverse membership differs")


def selection_ordinals(value: dict[str, Any]) -> list[int]:
    validate_selection_manifest(value)
    return [int(row["ordinal"]) for row in value["samples"]]
