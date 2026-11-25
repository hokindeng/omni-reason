"""Deterministic, evidence-bound Gate B cohort selection for Task 434.

The selection is an offline construction audit.  Target-derived VIL statistics
produced here are never copied into sample Metadata, Prompt, or model input.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import secrets
import stat
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    EXPECTED_GEOMETRY,
    FULL_EVENT_FRAMES,
    MODALITIES,
    TASK,
    UTC_TIMESTAMP_FORMAT,
    VIL_PALETTE_BOUNDARIES,
    VIL_PALETTE_COLORS,
)
from .contracts import validate_candidate
from .generation import (
    GenerationError,
    VerifiedSourceSnapshot,
    open_verified_source_snapshot,
    scan_candidate_sources,
)
from .source import verify_manifest_publication


SELECTION_SCHEMA = "task434-gate-b-selection/2"
SELECTION_MARKER_SCHEMA = "task434-gate-b-selection-commit/1"
SELECTION_PROTOCOL = "task434-selection-create-only-commit-marker-v1"
SELECTION_STATE = "COMMITTED"
SELECTION_AUDIT_SCOPE = "offline-selection-only-not-model-visible-metadata"

EXPECTED_CANDIDATE_COUNT = 10_437
EXPECTED_SOURCE_OBJECT_COUNT = 30
EXPECTED_BINDING_COUNT = EXPECTED_CANDIDATE_COUNT * len(MODALITIES)
GATE_B_SAMPLE_COUNT = 8

# A Validation case must remain inspectable after 384x384 H.264 review
# encoding.  A one-pixel acceptance boundary is not review evidence (Task 242
# encountered and replaced exactly that failure mode).  The unchanged eight-frame
# threshold spans 1.6 seconds at 5 fps with a 16x16-equivalent visible echo,
# plus 4,096 visible voxels across the complete clip.  The rule uses only the
# frozen palette equality classes and is therefore deterministic and cheap to
# reproduce while the VIL tensor is already open.
MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME = 256
MIN_REVIEWABLE_VISIBLE_FRAMES = 8
MIN_REVIEWABLE_VISIBLE_VOXELS = 4_096

# Palette entries 0 and 1 have the same gray RGB value.  Encoded VIL value 31
# is therefore the first value with a visually distinct echo in the frozen
# Task 434 rendering contract.
FIRST_VISIBLE_VIL_VALUE = 31

EVENT_SELECTION_KINDS = {
    "R": "random-selected (R-prefix)",
    "S": "storm-event-selected (S-prefix)",
}
REQUIRED_ORIGIN_SPLIT_CELLS = frozenset(
    (origin, split)
    for origin in EVENT_SELECTION_KINDS.values()
    for split in ("train", "test")
)
REQUIRED_SOURCE_YEARS = frozenset((2018, 2019))
FULL_SHA256 = frozenset("0123456789abcdef")


def _rendered_vil_color_classes() -> tuple[int, ...]:
    """Map every encoded VIL value to an equality class of rendered RGB."""

    color_classes: dict[tuple[int, int, int], int] = {}
    encoded_classes: list[int] = []
    for encoded_value in range(256):
        palette_index = bisect_right(VIL_PALETTE_BOUNDARIES, encoded_value)
        color = VIL_PALETTE_COLORS[palette_index]
        encoded_classes.append(color_classes.setdefault(color, len(color_classes)))
    return tuple(encoded_classes)


RENDERED_VIL_COLOR_CLASSES = _rendered_vil_color_classes()

EXPECTED_SPLIT_COUNTS = {"test": 2_520, "train": 7_917}
EXPECTED_SOURCE_YEAR_COUNTS = {2018: 5_736, 2019: 4_701}
EXPECTED_EVENT_SELECTION_SPLIT_COUNTS = {
    (EVENT_SELECTION_KINDS["R"], "train"): 6_482,
    (EVENT_SELECTION_KINDS["R"], "test"): 2_501,
    (EVENT_SELECTION_KINDS["S"], "train"): 1_435,
    (EVENT_SELECTION_KINDS["S"], "test"): 19,
}
EXPECTED_DUPLICATE_EVENT_GROUPS = 59
EXPECTED_DUPLICATE_EVENT_CANDIDATES = 118
EXPECTED_NONZERO_OFFSET_CANDIDATES = 8_149
EXPECTED_ACQUISITION_OFFSET_VALUE_PAIRS = 31
EXPECTED_MAX_ABS_CENTER_OFFSET_SECONDS = 285


class SelectionError(RuntimeError):
    """A formal Task 434 Gate B cohort cannot be selected safely."""


@dataclass(frozen=True)
class VilEvidence:
    voxel_count: int
    encoded_sum: int
    encoded_max: int
    nonzero_voxels: int
    visible_echo_voxels: int
    reviewable_visible_frame_count: int
    peak_visible_echo_pixels_per_frame: int
    palette_class_counts: tuple[int, ...]
    tensor_sha256: str


@dataclass(frozen=True)
class CandidateEvidence:
    ordinal: int
    sample_id: str
    event_id: str
    spatial_id: str
    split: str
    source_year: int
    event_selection_kind: str
    source_times_utc: tuple[tuple[str, str], ...]
    ir069_minus_vil_seconds: int
    ir107_minus_vil_seconds: int
    max_abs_center_offset_seconds: int
    accepted_event_footprint_count: int
    vil: VilEvidence
    activity_rank: int = -1

    @property
    def origin_split_cell(self) -> tuple[str, str]:
        return (self.event_selection_kind, self.split)

    @property
    def offset_signature(self) -> tuple[int, int]:
        def sign(value: int) -> int:
            return (value > 0) - (value < 0)

        return (
            sign(self.ir069_minus_vil_seconds),
            sign(self.ir107_minus_vil_seconds),
        )


@dataclass(frozen=True)
class DuplicatePairEvidence:
    event_id: str
    ordinal_a: int
    ordinal_b: int
    spatial_id_a: str
    spatial_id_b: str
    palette_class_disagreement_voxels: int
    raw_absolute_difference_sum: int
    encoded_sum_difference: int


@dataclass(frozen=True)
class SelectedCohort:
    ordinals: tuple[int, ...]
    reasons: Mapping[int, tuple[str, ...]]
    duplicate_pair: DuplicatePairEvidence
    low_activity_ordinal: int
    high_activity_ordinal: int
    maximum_offset_ordinal: int


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(FULL_SHA256)
    )


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise SelectionError("selection evidence is not canonical JSON") from error
    return (text + "\n").encode("utf-8")


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.strptime(value, UTC_TIMESTAMP_FORMAT)
    except (TypeError, ValueError) as error:
        raise SelectionError(f"invalid candidate acquisition timestamp: {value!r}") from error
    if parsed.strftime(UTC_TIMESTAMP_FORMAT) != value:
        raise SelectionError(f"noncanonical candidate timestamp: {value!r}")
    return parsed.replace(tzinfo=timezone.utc)


def _event_selection_kind(event_id: str) -> str:
    if not event_id:
        raise SelectionError("empty SEVIR event ID")
    try:
        return EVENT_SELECTION_KINDS[event_id[0]]
    except KeyError as error:
        raise SelectionError(
            f"SEVIR event ID has no supported R/S selection prefix: {event_id!r}"
        ) from error


def compute_vil_evidence(
    vil: np.ndarray,
    *,
    expected_shape: tuple[int, ...] | None = (
        *EXPECTED_GEOMETRY["vil"],
        FULL_EVENT_FRAMES,
    ),
) -> VilEvidence:
    """Measure exact target activity without creating a semantic weather label."""

    array = np.asarray(vil)
    if expected_shape is not None and array.shape != expected_shape:
        raise SelectionError(
            f"VIL selection tensor has shape {array.shape}; expected {expected_shape}"
        )
    if array.dtype != np.dtype(np.uint8):
        raise SelectionError(
            f"VIL selection tensor has dtype {array.dtype}; expected uint8"
        )
    contiguous = np.ascontiguousarray(array)
    histogram = np.bincount(contiguous.reshape(-1), minlength=256)
    if histogram.shape != (256,):
        raise SelectionError("VIL histogram does not cover the exact uint8 domain")
    raw_counts = tuple(int(value) for value in histogram.tolist())
    voxel_count = int(contiguous.size)
    if sum(raw_counts) != voxel_count:
        raise SelectionError("VIL histogram cardinality mismatch")

    palette_counts = [0] * (len(VIL_PALETTE_BOUNDARIES) + 1)
    for encoded_value, count in enumerate(raw_counts):
        palette_counts[bisect_right(VIL_PALETTE_BOUNDARIES, encoded_value)] += count
    encoded_max = max(index for index, count in enumerate(raw_counts) if count)
    visible_per_frame = np.count_nonzero(
        contiguous >= FIRST_VISIBLE_VIL_VALUE,
        axis=(0, 1),
    )
    return VilEvidence(
        voxel_count=voxel_count,
        encoded_sum=sum(index * count for index, count in enumerate(raw_counts)),
        encoded_max=encoded_max,
        nonzero_voxels=voxel_count - raw_counts[0],
        visible_echo_voxels=sum(raw_counts[FIRST_VISIBLE_VIL_VALUE:]),
        reviewable_visible_frame_count=int(
            np.count_nonzero(
                visible_per_frame >= MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME
            )
        ),
        peak_visible_echo_pixels_per_frame=int(visible_per_frame.max()),
        palette_class_counts=tuple(palette_counts),
        tensor_sha256=hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
    )


def _is_human_reviewable(item: CandidateEvidence) -> bool:
    return (
        item.vil.visible_echo_voxels >= MIN_REVIEWABLE_VISIBLE_VOXELS
        and item.vil.reviewable_visible_frame_count
        >= MIN_REVIEWABLE_VISIBLE_FRAMES
        and item.vil.peak_visible_echo_pixels_per_frame
        >= MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME
    )


def _read_vil(
    candidate: Mapping[str, Any], snapshot: VerifiedSourceSnapshot
) -> np.ndarray:
    source = candidate["modalities"]["vil"]
    try:
        handle = snapshot.handles[("vil", source["file_name"])]
        array = np.asarray(handle["vil"][source["file_index"]])
    except (KeyError, IndexError, OSError, ValueError) as error:
        raise SelectionError(
            f"cannot reread preflighted VIL tensor for ordinal {candidate['ordinal']}"
        ) from error
    expected_shape = (*EXPECTED_GEOMETRY["vil"], FULL_EVENT_FRAMES)
    if array.shape != expected_shape or array.dtype != np.dtype(np.uint8):
        raise SelectionError(
            f"preflighted VIL tensor drifted for ordinal {candidate['ordinal']}"
        )
    return np.ascontiguousarray(array)


def collect_candidate_evidence(
    candidates: Sequence[Mapping[str, Any]],
    snapshot: VerifiedSourceSnapshot,
) -> tuple[CandidateEvidence, ...]:
    """Collect target-derived selection facts after complete source preflight."""

    event_counts = Counter(str(candidate["event_id"]) for candidate in candidates)
    evidence: list[CandidateEvidence] = []
    for candidate in candidates:
        row = dict(candidate)
        validate_candidate(row)
        timestamps = {
            modality: _parse_utc(row["modalities"][modality]["time_utc"])
            for modality in MODALITIES
        }
        vil_time = timestamps["vil"]
        ir069_offset = int((timestamps["ir069"] - vil_time).total_seconds())
        ir107_offset = int((timestamps["ir107"] - vil_time).total_seconds())
        vil = compute_vil_evidence(_read_vil(row, snapshot))
        evidence.append(
            CandidateEvidence(
                ordinal=int(row["ordinal"]),
                sample_id=str(row["sample_id"]),
                event_id=str(row["event_id"]),
                spatial_id=str(row["spatial_id"]),
                split=str(row["split"]),
                source_year=vil_time.year,
                event_selection_kind=_event_selection_kind(str(row["event_id"])),
                source_times_utc=tuple(
                    (modality, row["modalities"][modality]["time_utc"])
                    for modality in MODALITIES
                ),
                ir069_minus_vil_seconds=ir069_offset,
                ir107_minus_vil_seconds=ir107_offset,
                max_abs_center_offset_seconds=max(
                    abs(ir069_offset), abs(ir107_offset)
                ),
                accepted_event_footprint_count=event_counts[str(row["event_id"])],
                vil=vil,
            )
        )

    by_activity = sorted(evidence, key=lambda item: (item.vil.encoded_sum, item.ordinal))
    ranks = {item.ordinal: rank for rank, item in enumerate(by_activity)}
    return tuple(replace(item, activity_rank=ranks[item.ordinal]) for item in evidence)


def measure_duplicate_pairs(
    candidates: Sequence[Mapping[str, Any]],
    evidence: Sequence[CandidateEvidence],
    snapshot: VerifiedSourceSnapshot,
) -> tuple[DuplicatePairEvidence, ...]:
    """Measure visible target disagreement for every accepted duplicate-ID pair."""

    by_event: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_event[str(candidate["event_id"])].append(candidate)
    evidence_by_ordinal = {item.ordinal: item for item in evidence}
    # Compare rendered-color equivalence classes, not raw palette indices:
    # frozen palette entries 0 and 1 intentionally share the same gray RGB.
    palette_lut = np.asarray(RENDERED_VIL_COLOR_CLASSES, dtype=np.uint8)
    results: list[DuplicatePairEvidence] = []
    for event_id in sorted(by_event, key=lambda value: value.encode("utf-8")):
        group = sorted(by_event[event_id], key=lambda row: int(row["ordinal"]))
        spatial_ids = {str(row["spatial_id"]) for row in group}
        if len(group) < 2 or len(spatial_ids) < 2:
            continue
        arrays = {int(row["ordinal"]): _read_vil(row, snapshot) for row in group}
        for left, right in itertools.combinations(group, 2):
            ordinal_a = int(left["ordinal"])
            ordinal_b = int(right["ordinal"])
            if str(left["spatial_id"]) == str(right["spatial_id"]):
                continue
            array_a = arrays[ordinal_a]
            array_b = arrays[ordinal_b]
            rendered_a = palette_lut[array_a]
            rendered_b = palette_lut[array_b]
            raw_difference = np.abs(
                array_a.astype(np.int16) - array_b.astype(np.int16)
            )
            results.append(
                DuplicatePairEvidence(
                    event_id=event_id,
                    ordinal_a=ordinal_a,
                    ordinal_b=ordinal_b,
                    spatial_id_a=str(left["spatial_id"]),
                    spatial_id_b=str(right["spatial_id"]),
                    palette_class_disagreement_voxels=int(
                        np.count_nonzero(rendered_a != rendered_b)
                    ),
                    raw_absolute_difference_sum=int(
                        np.sum(raw_difference, dtype=np.int64)
                    ),
                    encoded_sum_difference=abs(
                        evidence_by_ordinal[ordinal_a].vil.encoded_sum
                        - evidence_by_ordinal[ordinal_b].vil.encoded_sum
                    ),
                )
            )
    return tuple(results)


def _coverage(items: Sequence[CandidateEvidence]) -> tuple[set[tuple[str, str]], set[int]]:
    return (
        {item.origin_split_cell for item in items},
        {item.source_year for item in items},
    )


def _rank_distance(
    candidate: CandidateEvidence, selected: Sequence[CandidateEvidence]
) -> int:
    if not selected:
        return 0
    return min(
        abs(candidate.ordinal - item.ordinal)
        + abs(candidate.activity_rank - item.activity_rank)
        for item in selected
    )


def select_gate_b_cohort(
    evidence: Sequence[CandidateEvidence],
    duplicate_pairs: Sequence[DuplicatePairEvidence],
) -> SelectedCohort:
    """Select exactly eight deterministic cases and prove declared coverage."""

    if len(evidence) < GATE_B_SAMPLE_COUNT:
        raise SelectionError("fewer than eight candidates survived complete preflight")
    by_ordinal = {item.ordinal: item for item in evidence}
    if len(by_ordinal) != len(evidence):
        raise SelectionError("candidate evidence contains duplicate ordinals")
    if set(by_ordinal) != set(range(len(evidence))):
        raise SelectionError("candidate evidence ordinals are not contiguous")
    if any(item.activity_rank < 0 for item in evidence):
        raise SelectionError("candidate evidence is missing deterministic activity ranks")

    population_cells, population_years = _coverage(evidence)
    missing_population_cells = REQUIRED_ORIGIN_SPLIT_CELLS - population_cells
    if missing_population_cells:
        raise SelectionError(
            f"population lacks required R/S train/test cells: {sorted(missing_population_cells)}"
        )
    if not REQUIRED_SOURCE_YEARS.issubset(population_years):
        raise SelectionError("population does not cover both 2018 and 2019")
    if any(year not in REQUIRED_SOURCE_YEARS for year in population_years):
        raise SelectionError(f"population contains an unexpected source year: {population_years}")

    reviewable = [item for item in evidence if _is_human_reviewable(item)]
    if len(reviewable) < GATE_B_SAMPLE_COUNT:
        raise SelectionError(
            "population has fewer than eight human-reviewable VIL cases: each "
            f"case needs at least {MIN_REVIEWABLE_VISIBLE_VOXELS} visible voxels "
            f"and {MIN_REVIEWABLE_VISIBLE_FRAMES} frames with at least "
            f"{MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME} visible pixels"
        )
    reviewable_ordinals = {item.ordinal for item in reviewable}
    reviewable_cells, reviewable_years = _coverage(reviewable)
    missing_reviewable_cells = REQUIRED_ORIGIN_SPLIT_CELLS - reviewable_cells
    if missing_reviewable_cells:
        raise SelectionError(
            "human-reviewable population lacks required R/S train/test cells: "
            f"{sorted(missing_reviewable_cells)}"
        )
    if not REQUIRED_SOURCE_YEARS.issubset(reviewable_years):
        raise SelectionError(
            "human-reviewable population does not cover both 2018 and 2019"
        )
    low = min(
        reviewable,
        key=lambda item: (
            item.vil.encoded_sum,
            item.vil.visible_echo_voxels,
            item.ordinal,
        ),
    )
    high = max(
        reviewable,
        key=lambda item: (
            item.vil.encoded_sum,
            item.vil.visible_echo_voxels,
            item.vil.encoded_max,
            -item.ordinal,
        ),
    )
    if low.vil.encoded_sum >= high.vil.encoded_sum:
        raise SelectionError("population has no distinct low/high observed VIL activity")
    offset_cases = [
        item for item in reviewable if item.max_abs_center_offset_seconds > 0
    ]
    if not offset_cases:
        raise SelectionError("population has no nonzero IR/VIL acquisition-center offset")
    maximum_offset = max(
        offset_cases,
        key=lambda item: (
            item.max_abs_center_offset_seconds,
            item.vil.encoded_sum,
            -item.ordinal,
        ),
    )

    useful_pairs = [
        pair
        for pair in duplicate_pairs
        if pair.palette_class_disagreement_voxels > 0
        and pair.ordinal_a in reviewable_ordinals
        and pair.ordinal_b in reviewable_ordinals
        and pair.spatial_id_a != pair.spatial_id_b
    ]
    if not useful_pairs:
        raise SelectionError(
            "accepted population has no visibly distinct same-event/different-footprint pair"
        )
    pair = max(
        useful_pairs,
        key=lambda item: (
            item.palette_class_disagreement_voxels,
            item.raw_absolute_difference_sum,
            item.encoded_sum_difference,
            -item.ordinal_a,
            -item.ordinal_b,
        ),
    )

    selected_ordinals: list[int] = []
    reasons: dict[int, list[str]] = defaultdict(list)

    def add(item: CandidateEvidence, reason: str) -> None:
        if item.ordinal not in selected_ordinals:
            selected_ordinals.append(item.ordinal)
        if reason not in reasons[item.ordinal]:
            reasons[item.ordinal].append(reason)

    add(by_ordinal[pair.ordinal_a], "same-event/different-footprint pair A")
    add(by_ordinal[pair.ordinal_b], "same-event/different-footprint pair B")
    add(low, "minimum human-reviewable observed VIL activity")
    add(
        high,
        "maximum human-reviewable observed VIL activity by exact encoded sum",
    )
    add(
        maximum_offset,
        "maximum IR/VIL acquisition-center offset among human-reviewable candidates",
    )
    if len(selected_ordinals) > GATE_B_SAMPLE_COUNT:
        raise SelectionError("mandatory risk cases exceed the eight-case Gate B limit")

    selected = [by_ordinal[value] for value in selected_ordinals]
    covered_cells, covered_years = _coverage(selected)
    missing_cells = REQUIRED_ORIGIN_SPLIT_CELLS - covered_cells
    missing_years = REQUIRED_SOURCE_YEARS - covered_years
    slots = GATE_B_SAMPLE_COUNT - len(selected)

    # Coverage depends only on (R/S origin, split, source year).  Collapse the
    # 10,437 candidates to one diversity-maximizing representative per exact
    # signature, then exhaustively find the smallest feasible signature set.
    existing_events = {item.event_id for item in selected}
    existing_signatures = {item.offset_signature for item in selected}
    representatives: list[CandidateEvidence] = []
    by_signature: dict[tuple[str, str, int], list[CandidateEvidence]] = defaultdict(list)
    for item in reviewable:
        if item.ordinal not in selected_ordinals:
            by_signature[
                (item.event_selection_kind, item.split, item.source_year)
            ].append(item)
    for signature in sorted(by_signature):
        representatives.append(
            max(
                by_signature[signature],
                key=lambda item: (
                    item.event_id not in existing_events,
                    item.offset_signature not in existing_signatures,
                    _rank_distance(item, selected),
                    item.max_abs_center_offset_seconds,
                    -item.ordinal,
                ),
            )
        )

    coverage_choice: tuple[CandidateEvidence, ...] | None = None
    for count in range(slots + 1):
        feasible: list[tuple[CandidateEvidence, ...]] = []
        for combination in itertools.combinations(representatives, count):
            combination_cells, combination_years = _coverage(combination)
            if missing_cells.issubset(combination_cells) and missing_years.issubset(
                combination_years
            ):
                feasible.append(combination)
        if feasible:
            coverage_choice = min(
                feasible,
                key=lambda combination: (
                    -len({item.event_id for item in combination} - existing_events),
                    -len(
                        {item.offset_signature for item in combination}
                        - existing_signatures
                    ),
                    -sum(_rank_distance(item, selected) for item in combination),
                    tuple(item.ordinal for item in combination),
                ),
            )
            break
    if coverage_choice is None:
        raise SelectionError("eight cases cannot cover R/S, train/test, and 2018/2019")
    for item in coverage_choice:
        add(
            item,
            f"coverage {item.event_selection_kind} / {item.split} / {item.source_year}",
        )

    while len(selected_ordinals) < GATE_B_SAMPLE_COUNT:
        selected = [by_ordinal[value] for value in selected_ordinals]
        existing_events = {item.event_id for item in selected}
        existing_signatures = {item.offset_signature for item in selected}
        remaining = [
            item for item in reviewable if item.ordinal not in selected_ordinals
        ]
        if not remaining:
            raise SelectionError("cannot fill the eight-case Gate B cohort")
        chosen = max(
            remaining,
            key=lambda item: (
                item.event_id not in existing_events,
                item.offset_signature not in existing_signatures,
                _rank_distance(item, selected),
                item.max_abs_center_offset_seconds,
                -item.ordinal,
            ),
        )
        add(chosen, "farthest time/activity-rank diversity filler")

    chosen_evidence = [by_ordinal[value] for value in selected_ordinals]
    cells, years = _coverage(chosen_evidence)
    if cells != REQUIRED_ORIGIN_SPLIT_CELLS:
        raise SelectionError("selected cohort does not cover all R/S train/test cells")
    if not REQUIRED_SOURCE_YEARS.issubset(years):
        raise SelectionError("selected cohort does not cover 2018 and 2019")
    if not any(item.max_abs_center_offset_seconds > 0 for item in chosen_evidence):
        raise SelectionError("selected cohort lacks a nonzero acquisition-center offset")
    if pair.ordinal_a not in selected_ordinals or pair.ordinal_b not in selected_ordinals:
        raise SelectionError("selected cohort lost the duplicate-footprint pair")
    if low.ordinal not in selected_ordinals or high.ordinal not in selected_ordinals:
        raise SelectionError("selected cohort lost a measured VIL activity extreme")
    if any(not _is_human_reviewable(item) for item in chosen_evidence):
        raise SelectionError("selected cohort contains a non-reviewable VIL case")

    return SelectedCohort(
        ordinals=tuple(selected_ordinals),
        reasons={
            ordinal: tuple(reasons[ordinal]) for ordinal in selected_ordinals
        },
        duplicate_pair=pair,
        low_activity_ordinal=low.ordinal,
        high_activity_ordinal=high.ordinal,
        maximum_offset_ordinal=maximum_offset.ordinal,
    )


def _population_summary(evidence: Sequence[CandidateEvidence]) -> dict[str, Any]:
    event_counts = Counter(item.event_id for item in evidence)
    split_counts = Counter(item.split for item in evidence)
    year_counts = Counter(item.source_year for item in evidence)
    origin_counts = Counter(item.event_selection_kind for item in evidence)
    cell_counts = Counter(
        f"{item.event_selection_kind}/{item.split}" for item in evidence
    )
    return {
        "candidate_count": len(evidence),
        "split_counts": dict(sorted(split_counts.items())),
        "source_year_counts": {
            str(key): value for key, value in sorted(year_counts.items())
        },
        "event_selection_counts": dict(sorted(origin_counts.items())),
        "event_selection_split_counts": dict(sorted(cell_counts.items())),
        "accepted_duplicate_event_groups": sum(
            count > 1 for count in event_counts.values()
        ),
        "accepted_duplicate_event_candidates": sum(
            count for count in event_counts.values() if count > 1
        ),
        "accepted_duplicate_additional_footprints": sum(
            count - 1 for count in event_counts.values() if count > 1
        ),
        "nonzero_acquisition_center_offset_candidates": sum(
            item.max_abs_center_offset_seconds > 0 for item in evidence
        ),
        "acquisition_center_offset_value_pair_count": len(
            {
                (
                    item.ir069_minus_vil_seconds,
                    item.ir107_minus_vil_seconds,
                )
                for item in evidence
            }
        ),
        "maximum_absolute_acquisition_center_offset_seconds": max(
            item.max_abs_center_offset_seconds for item in evidence
        ),
        "human_visible_vil_candidates": sum(
            item.vil.visible_echo_voxels > 0 for item in evidence
        ),
        "human_reviewable_vil_candidates": sum(
            _is_human_reviewable(item) for item in evidence
        ),
        "vil_encoded_sum_min": min(item.vil.encoded_sum for item in evidence),
        "vil_encoded_sum_max": max(item.vil.encoded_sum for item in evidence),
    }


def _validate_frozen_population(evidence: Sequence[CandidateEvidence]) -> None:
    """Bind formal selection to the independently reproduced manifest census."""

    split_counts = Counter(item.split for item in evidence)
    year_counts = Counter(item.source_year for item in evidence)
    cell_counts = Counter(item.origin_split_cell for item in evidence)
    event_counts = Counter(item.event_id for item in evidence)
    duplicate_counts = [count for count in event_counts.values() if count > 1]
    offset_pairs = {
        (item.ir069_minus_vil_seconds, item.ir107_minus_vil_seconds)
        for item in evidence
    }
    observed = {
        "candidate_count": len(evidence),
        "split_counts": dict(split_counts),
        "year_counts": dict(year_counts),
        "cell_counts": dict(cell_counts),
        "duplicate_groups": len(duplicate_counts),
        "duplicate_candidates": sum(duplicate_counts),
        "duplicate_group_sizes": set(duplicate_counts),
        "nonzero_offsets": sum(
            item.max_abs_center_offset_seconds > 0 for item in evidence
        ),
        "offset_value_pairs": len(offset_pairs),
        "maximum_offset": max(
            item.max_abs_center_offset_seconds for item in evidence
        ),
    }
    expected = {
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "split_counts": EXPECTED_SPLIT_COUNTS,
        "year_counts": EXPECTED_SOURCE_YEAR_COUNTS,
        "cell_counts": EXPECTED_EVENT_SELECTION_SPLIT_COUNTS,
        "duplicate_groups": EXPECTED_DUPLICATE_EVENT_GROUPS,
        "duplicate_candidates": EXPECTED_DUPLICATE_EVENT_CANDIDATES,
        "duplicate_group_sizes": {2},
        "nonzero_offsets": EXPECTED_NONZERO_OFFSET_CANDIDATES,
        "offset_value_pairs": EXPECTED_ACQUISITION_OFFSET_VALUE_PAIRS,
        "maximum_offset": EXPECTED_MAX_ABS_CENTER_OFFSET_SECONDS,
    }
    if observed != expected:
        raise SelectionError(
            f"frozen Task 434 selection census mismatch: {observed} != {expected}"
        )


def _selection_policy() -> dict[str, Any]:
    return {
        "sample_count": GATE_B_SAMPLE_COUNT,
        "event_selection_authority": {
            "R": EVENT_SELECTION_KINDS["R"],
            "S": EVENT_SELECTION_KINDS["S"],
        },
        "required_origin_split_cells": [
            list(value) for value in sorted(REQUIRED_ORIGIN_SPLIT_CELLS)
        ],
        "required_source_years": sorted(REQUIRED_SOURCE_YEARS),
        "first_human_visible_vil_encoded_value": FIRST_VISIBLE_VIL_VALUE,
        "human_reviewability": {
            "minimum_visible_pixels_per_qualifying_frame": (
                MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME
            ),
            "minimum_qualifying_frames": MIN_REVIEWABLE_VISIBLE_FRAMES,
            "minimum_visible_voxels_across_clip": MIN_REVIEWABLE_VISIBLE_VOXELS,
            "rationale": (
                "at 5 fps, retain at least eight source frames (1.6 seconds) with a 16x16-equivalent "
                "visible frozen-palette echo and reject one-pixel review cases"
            ),
        },
        "vil_activity_measure": "exact sum of all uint8 VIL tensor values",
        "low_activity_rule": (
            "minimum encoded sum among candidates satisfying the exact "
            "human-reviewability thresholds"
        ),
        "high_activity_rule": (
            "maximum encoded sum among candidates satisfying the exact "
            "human-reviewability thresholds"
        ),
        "maximum_offset_rule": (
            "maximum nonzero IR/VIL acquisition-center offset among candidates "
            "satisfying the exact human-reviewability thresholds"
        ),
        "duplicate_pair_rule": (
            "same event ID, different spatial IDs, maximum nonzero frozen-palette "
            "rendered-color disagreement"
        ),
        "fill_rule": (
            "complete R/S-by-split and year coverage, then maximize deterministic "
            "time/activity-rank distance"
        ),
    }


def build_selection_payload(
    evidence: Sequence[CandidateEvidence],
    cohort: SelectedCohort,
    *,
    pipeline_commit: str,
    source_manifest_sha256: str,
    render_contract_sha256: str,
    raw_acquisition_receipt_sha256: str,
    raw_inventory_sha256: str,
    preflight: Mapping[str, int],
) -> dict[str, Any]:
    if len(pipeline_commit) != 40 or not set(pipeline_commit).issubset(FULL_SHA256):
        raise SelectionError("selection pipeline commit must be a full lowercase SHA")
    for name, digest in (
        ("source manifest", source_manifest_sha256),
        ("render contract", render_contract_sha256),
        ("Raw acquisition receipt", raw_acquisition_receipt_sha256),
        ("Raw inventory", raw_inventory_sha256),
    ):
        if not _is_sha256(digest):
            raise SelectionError(f"{name} digest is not lowercase SHA-256")
    by_ordinal = {item.ordinal: item for item in evidence}
    entries: list[dict[str, Any]] = []
    for order, ordinal in enumerate(cohort.ordinals):
        item = by_ordinal[ordinal]
        entries.append(
            {
                "order": order,
                "ordinal": item.ordinal,
                "sample_id": item.sample_id,
                "event_id": item.event_id,
                "spatial_id": item.spatial_id,
                "split": item.split,
                "source_year": item.source_year,
                "event_selection_kind": item.event_selection_kind,
                "accepted_event_footprint_count": item.accepted_event_footprint_count,
                "source_times_utc": dict(item.source_times_utc),
                "acquisition_center_offsets_seconds": {
                    "ir069_minus_vil": item.ir069_minus_vil_seconds,
                    "ir107_minus_vil": item.ir107_minus_vil_seconds,
                    "maximum_absolute": item.max_abs_center_offset_seconds,
                },
                "offline_vil_selection_evidence": {
                    "model_visible": False,
                    "voxel_count": item.vil.voxel_count,
                    "encoded_sum": item.vil.encoded_sum,
                    "encoded_max": item.vil.encoded_max,
                    "nonzero_voxels": item.vil.nonzero_voxels,
                    "visible_echo_voxels_at_or_above_31": item.vil.visible_echo_voxels,
                    "reviewable_visible_frame_count": (
                        item.vil.reviewable_visible_frame_count
                    ),
                    "peak_visible_echo_pixels_per_frame": (
                        item.vil.peak_visible_echo_pixels_per_frame
                    ),
                    "palette_class_counts": list(item.vil.palette_class_counts),
                    "tensor_sha256": item.vil.tensor_sha256,
                    "activity_rank_zero_based": item.activity_rank,
                },
                "selection_reasons": list(cohort.reasons[ordinal]),
                "viewing_cues": [
                    "Play all 49 synchronized Input and Target frames and confirm "
                    "frame-index alignment.",
                    "Confirm the Target is the paired VIL observation for this exact "
                    "event and spatial footprint, not a forecast or another footprint.",
                    "Confirm the two IR panels and VIL palette remain complete, "
                    "ordered, legible, and free of added text or legends.",
                ],
            }
        )
    pair = cohort.duplicate_pair
    payload = {
        "schema_version": SELECTION_SCHEMA,
        "task": dict(TASK),
        "audit_scope": SELECTION_AUDIT_SCOPE,
        "model_visible": False,
        "target_statistics_in_sample_metadata": False,
        "pipeline_commit": pipeline_commit,
        "source_manifest_sha256": source_manifest_sha256,
        "render_contract_sha256": render_contract_sha256,
        "raw_acquisition_receipt_sha256": raw_acquisition_receipt_sha256,
        "raw_inventory_sha256": raw_inventory_sha256,
        "preflight": dict(preflight),
        "policy": _selection_policy(),
        "population": _population_summary(evidence),
        "duplicate_footprint_pair": {
            "event_id": pair.event_id,
            "ordinals": [pair.ordinal_a, pair.ordinal_b],
            "spatial_ids": [pair.spatial_id_a, pair.spatial_id_b],
            "palette_class_disagreement_voxels": pair.palette_class_disagreement_voxels,
            "raw_absolute_difference_sum": pair.raw_absolute_difference_sum,
            "encoded_sum_difference": pair.encoded_sum_difference,
        },
        "role_ordinals": {
            "low_activity": cohort.low_activity_ordinal,
            "high_activity": cohort.high_activity_ordinal,
            "maximum_human_reviewable_acquisition_center_offset": (
                cohort.maximum_offset_ordinal
            ),
        },
        "sample_count": len(entries),
        "selected_ordinals": list(cohort.ordinals),
        "entries": entries,
    }
    _validate_selection_payload(payload)
    return payload


def _walk_keys(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, Mapping):
        for key, nested in value.items():
            result.add(str(key))
            result.update(_walk_keys(nested))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            result.update(_walk_keys(nested))
    return result


def _validate_population_payload(population: Any, preflight: Mapping[str, int]) -> None:
    expected_keys = {
        "candidate_count",
        "split_counts",
        "source_year_counts",
        "event_selection_counts",
        "event_selection_split_counts",
        "accepted_duplicate_event_groups",
        "accepted_duplicate_event_candidates",
        "accepted_duplicate_additional_footprints",
        "nonzero_acquisition_center_offset_candidates",
        "acquisition_center_offset_value_pair_count",
        "maximum_absolute_acquisition_center_offset_seconds",
        "human_visible_vil_candidates",
        "human_reviewable_vil_candidates",
        "vil_encoded_sum_min",
        "vil_encoded_sum_max",
    }
    if not isinstance(population, dict) or set(population) != expected_keys:
        raise SelectionError("selection population has noncanonical fields")
    candidate_count = preflight["candidate_count"]
    if population["candidate_count"] != candidate_count:
        raise SelectionError("selection population disagrees with complete preflight")
    count_maps = (
        population["split_counts"],
        population["source_year_counts"],
        population["event_selection_counts"],
        population["event_selection_split_counts"],
    )
    if any(
        not isinstance(counts, dict)
        or not counts
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts.values()
        )
        or sum(counts.values()) != candidate_count
        for counts in count_maps
    ):
        raise SelectionError("selection population count maps are inconsistent")
    scalar_counts = (
        "accepted_duplicate_event_groups",
        "accepted_duplicate_event_candidates",
        "accepted_duplicate_additional_footprints",
        "nonzero_acquisition_center_offset_candidates",
        "acquisition_center_offset_value_pair_count",
        "maximum_absolute_acquisition_center_offset_seconds",
        "human_visible_vil_candidates",
        "human_reviewable_vil_candidates",
        "vil_encoded_sum_min",
        "vil_encoded_sum_max",
    )
    if any(
        not isinstance(population[field], int)
        or isinstance(population[field], bool)
        or population[field] < 0
        for field in scalar_counts
    ):
        raise SelectionError("selection population scalar counts are invalid")
    if (
        population["accepted_duplicate_additional_footprints"]
        != population["accepted_duplicate_event_candidates"]
        - population["accepted_duplicate_event_groups"]
        or population["accepted_duplicate_event_candidates"] > candidate_count
        or population["nonzero_acquisition_center_offset_candidates"]
        > candidate_count
        or population["human_visible_vil_candidates"] > candidate_count
        or population["human_reviewable_vil_candidates"]
        > population["human_visible_vil_candidates"]
        or population["vil_encoded_sum_min"] > population["vil_encoded_sum_max"]
    ):
        raise SelectionError("selection population summary is internally inconsistent")
    if candidate_count == EXPECTED_CANDIDATE_COUNT:
        formal_expected = {
            "split_counts": EXPECTED_SPLIT_COUNTS,
            "source_year_counts": {
                str(key): value for key, value in EXPECTED_SOURCE_YEAR_COUNTS.items()
            },
            "event_selection_split_counts": {
                f"{origin}/{split}": count
                for (origin, split), count in (
                    EXPECTED_EVENT_SELECTION_SPLIT_COUNTS.items()
                )
            },
            "accepted_duplicate_event_groups": EXPECTED_DUPLICATE_EVENT_GROUPS,
            "accepted_duplicate_event_candidates": (
                EXPECTED_DUPLICATE_EVENT_CANDIDATES
            ),
            "accepted_duplicate_additional_footprints": (
                EXPECTED_DUPLICATE_EVENT_CANDIDATES
                - EXPECTED_DUPLICATE_EVENT_GROUPS
            ),
            "nonzero_acquisition_center_offset_candidates": (
                EXPECTED_NONZERO_OFFSET_CANDIDATES
            ),
            "acquisition_center_offset_value_pair_count": (
                EXPECTED_ACQUISITION_OFFSET_VALUE_PAIRS
            ),
            "maximum_absolute_acquisition_center_offset_seconds": (
                EXPECTED_MAX_ABS_CENTER_OFFSET_SECONDS
            ),
        }
        if any(population[key] != value for key, value in formal_expected.items()):
            raise SelectionError("selection population violates the frozen Task 434 census")


def _validate_selection_payload(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise SelectionError("selection payload must be an object")
    expected_keys = {
        "schema_version",
        "task",
        "audit_scope",
        "model_visible",
        "target_statistics_in_sample_metadata",
        "pipeline_commit",
        "source_manifest_sha256",
        "render_contract_sha256",
        "raw_acquisition_receipt_sha256",
        "raw_inventory_sha256",
        "preflight",
        "policy",
        "population",
        "duplicate_footprint_pair",
        "role_ordinals",
        "sample_count",
        "selected_ordinals",
        "entries",
    }
    if set(payload) != expected_keys:
        raise SelectionError("selection payload has noncanonical top-level fields")
    if payload["schema_version"] != SELECTION_SCHEMA:
        raise SelectionError("selection payload has the wrong schema")
    if payload["task"] != TASK:
        raise SelectionError("selection payload has the wrong task identity")
    if (
        payload["audit_scope"] != SELECTION_AUDIT_SCOPE
        or payload["model_visible"] is not False
        or payload["target_statistics_in_sample_metadata"] is not False
    ):
        raise SelectionError("selection payload misstates its offline-only scope")
    if payload["policy"] != _selection_policy():
        raise SelectionError("selection payload has the wrong selection policy")
    if {"data_min", "data_max"} & _walk_keys(payload):
        raise SelectionError("selection evidence must not reuse catalog target-stat fields")
    if len(payload["pipeline_commit"]) != 40 or not set(
        payload["pipeline_commit"]
    ).issubset(FULL_SHA256):
        raise SelectionError("selection payload has an invalid pipeline commit")
    if any(
        not _is_sha256(payload[field])
        for field in (
            "source_manifest_sha256",
            "render_contract_sha256",
            "raw_acquisition_receipt_sha256",
            "raw_inventory_sha256",
        )
    ):
        raise SelectionError("selection payload has an invalid bound digest")
    preflight = payload["preflight"]
    if not isinstance(preflight, dict) or set(preflight) != {
        "candidate_count",
        "source_object_count",
        "verified_binding_count",
        "verified_tensor_count",
    }:
        raise SelectionError("selection payload has invalid preflight fields")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in preflight.values()
    ):
        raise SelectionError("selection preflight counts must be positive integers")
    if (
        preflight["verified_binding_count"]
        != preflight["candidate_count"] * len(MODALITIES)
        or preflight["verified_tensor_count"]
        != preflight["verified_binding_count"]
    ):
        raise SelectionError("selection preflight binding counts are inconsistent")
    if preflight["candidate_count"] == EXPECTED_CANDIDATE_COUNT and preflight != {
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "source_object_count": EXPECTED_SOURCE_OBJECT_COUNT,
        "verified_binding_count": EXPECTED_BINDING_COUNT,
        "verified_tensor_count": EXPECTED_BINDING_COUNT,
    }:
        raise SelectionError("selection preflight violates the frozen Task 434 census")
    _validate_population_payload(payload["population"], preflight)
    if payload["sample_count"] != GATE_B_SAMPLE_COUNT:
        raise SelectionError("selection payload must contain exactly eight cases")
    ordinals = payload["selected_ordinals"]
    entries = payload["entries"]
    if (
        not isinstance(ordinals, list)
        or len(ordinals) != GATE_B_SAMPLE_COUNT
        or len(set(ordinals)) != len(ordinals)
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value < preflight["candidate_count"]
            for value in ordinals
        )
    ):
        raise SelectionError("selection payload has invalid selected ordinals")
    if not isinstance(entries, list) or len(entries) != GATE_B_SAMPLE_COUNT:
        raise SelectionError("selection payload has invalid entries")
    orders = [entry.get("order") for entry in entries]
    if (
        any(not isinstance(value, int) or isinstance(value, bool) for value in orders)
        or orders != list(range(GATE_B_SAMPLE_COUNT))
    ):
        raise SelectionError("selection entries have noncontiguous order")
    if [entry.get("ordinal") for entry in entries] != ordinals:
        raise SelectionError("selection entries disagree with selected ordinals")
    entry_keys = {
        "order",
        "ordinal",
        "sample_id",
        "event_id",
        "spatial_id",
        "split",
        "source_year",
        "event_selection_kind",
        "accepted_event_footprint_count",
        "source_times_utc",
        "acquisition_center_offsets_seconds",
        "offline_vil_selection_evidence",
        "selection_reasons",
        "viewing_cues",
    }
    offline_keys = {
        "model_visible",
        "voxel_count",
        "encoded_sum",
        "encoded_max",
        "nonzero_voxels",
        "visible_echo_voxels_at_or_above_31",
        "reviewable_visible_frame_count",
        "peak_visible_echo_pixels_per_frame",
        "palette_class_counts",
        "tensor_sha256",
        "activity_rank_zero_based",
    }
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != entry_keys:
            raise SelectionError("selection entry has noncanonical fields")
        event_id = entry["event_id"]
        if (
            not isinstance(event_id, str)
            or not event_id
            or entry["event_selection_kind"]
            != EVENT_SELECTION_KINDS.get(event_id[0])
        ):
            raise SelectionError("selection entry has an unsupported event origin")
        ordinal = entry["ordinal"]
        expected_sample_id = (
            "Task_434_dual_ir_satellite_to_radar_video_translation_"
            f"{ordinal:09d}"
        )
        if entry["sample_id"] != expected_sample_id:
            raise SelectionError("selection entry has a noncanonical sample ID")
        if not isinstance(entry["spatial_id"], str) or not entry["spatial_id"]:
            raise SelectionError("selection entry has an invalid spatial identity")
        if (
            not isinstance(entry["accepted_event_footprint_count"], int)
            or isinstance(entry["accepted_event_footprint_count"], bool)
            or entry["accepted_event_footprint_count"] < 1
        ):
            raise SelectionError("selection entry has an invalid event-footprint count")
        if entry["split"] not in {"train", "test"}:
            raise SelectionError("selection entry has an invalid split")
        if entry["source_year"] not in REQUIRED_SOURCE_YEARS:
            raise SelectionError("selection entry has an invalid source year")
        if (
            not isinstance(entry["source_times_utc"], dict)
            or set(entry["source_times_utc"]) != set(MODALITIES)
        ):
            raise SelectionError("selection entry has incomplete source times")
        parsed_times = {
            modality: _parse_utc(timestamp)
            for modality, timestamp in entry["source_times_utc"].items()
        }
        if parsed_times["vil"].year != entry["source_year"]:
            raise SelectionError("selection entry source year disagrees with VIL time")
        offsets = entry["acquisition_center_offsets_seconds"]
        if not isinstance(offsets, dict) or set(offsets) != {
            "ir069_minus_vil",
            "ir107_minus_vil",
            "maximum_absolute",
        }:
            raise SelectionError("selection entry has invalid acquisition offsets")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in offsets.values()
        ) or offsets["maximum_absolute"] != max(
            abs(offsets["ir069_minus_vil"]), abs(offsets["ir107_minus_vil"])
        ):
            raise SelectionError("selection entry acquisition offsets are inconsistent")
        observed_offsets = {
            "ir069_minus_vil": int(
                (parsed_times["ir069"] - parsed_times["vil"]).total_seconds()
            ),
            "ir107_minus_vil": int(
                (parsed_times["ir107"] - parsed_times["vil"]).total_seconds()
            ),
        }
        if any(offsets[key] != value for key, value in observed_offsets.items()):
            raise SelectionError("selection entry offsets disagree with source times")
        offline = entry["offline_vil_selection_evidence"]
        if not isinstance(offline, dict) or set(offline) != offline_keys:
            raise SelectionError("selection entry has invalid offline VIL evidence")
        if offline["model_visible"] is not False:
            raise SelectionError("target-derived selection evidence must remain offline")
        if not _is_sha256(offline["tensor_sha256"]):
            raise SelectionError("selection entry has an invalid VIL tensor digest")
        counts = offline["palette_class_counts"]
        if (
            not isinstance(counts, list)
            or len(counts) != len(VIL_PALETTE_BOUNDARIES) + 1
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                for value in counts
            )
            or sum(counts) != offline["voxel_count"]
        ):
            raise SelectionError("selection entry has invalid VIL palette counts")
        if (
            not isinstance(offline["voxel_count"], int)
            or offline["voxel_count"] <= 0
            or not isinstance(offline["encoded_sum"], int)
            or isinstance(offline["encoded_sum"], bool)
            or not 0 <= offline["encoded_sum"] <= 255 * offline["voxel_count"]
            or not isinstance(offline["encoded_max"], int)
            or isinstance(offline["encoded_max"], bool)
            or not 0 <= offline["encoded_max"] <= 255
            or not isinstance(offline["nonzero_voxels"], int)
            or isinstance(offline["nonzero_voxels"], bool)
            or not 0 <= offline["nonzero_voxels"] <= offline["voxel_count"]
            or not isinstance(offline["visible_echo_voxels_at_or_above_31"], int)
            or isinstance(
                offline["visible_echo_voxels_at_or_above_31"], bool
            )
            or not 0
            <= offline["visible_echo_voxels_at_or_above_31"]
            <= offline["nonzero_voxels"]
            or offline["visible_echo_voxels_at_or_above_31"] != sum(counts[2:])
            or not isinstance(offline["reviewable_visible_frame_count"], int)
            or isinstance(offline["reviewable_visible_frame_count"], bool)
            or not 0
            <= offline["reviewable_visible_frame_count"]
            <= FULL_EVENT_FRAMES
            or not isinstance(
                offline["peak_visible_echo_pixels_per_frame"], int
            )
            or isinstance(offline["peak_visible_echo_pixels_per_frame"], bool)
            or not 0
            <= offline["peak_visible_echo_pixels_per_frame"]
            <= EXPECTED_GEOMETRY["vil"][0] * EXPECTED_GEOMETRY["vil"][1]
            or offline["visible_echo_voxels_at_or_above_31"]
            < MIN_REVIEWABLE_VISIBLE_VOXELS
            or offline["reviewable_visible_frame_count"]
            < MIN_REVIEWABLE_VISIBLE_FRAMES
            or offline["peak_visible_echo_pixels_per_frame"]
            < MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME
            or offline["visible_echo_voxels_at_or_above_31"]
            < offline["reviewable_visible_frame_count"]
            * MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME
            or not isinstance(offline["activity_rank_zero_based"], int)
            or not 0
            <= offline["activity_rank_zero_based"]
            < preflight["candidate_count"]
        ):
            raise SelectionError("selection entry has invalid VIL statistics")
        if (
            not isinstance(entry["selection_reasons"], list)
            or not entry["selection_reasons"]
            or any(not isinstance(value, str) or not value for value in entry["selection_reasons"])
            or not isinstance(entry["viewing_cues"], list)
            or len(entry["viewing_cues"]) != 3
        ):
            raise SelectionError("selection entry lacks reasons or viewing cues")
    cells = {
        (entry["event_selection_kind"], entry["split"]) for entry in entries
    }
    years = {entry["source_year"] for entry in entries}
    if cells != REQUIRED_ORIGIN_SPLIT_CELLS or not REQUIRED_SOURCE_YEARS.issubset(years):
        raise SelectionError("selection entries do not satisfy declared coverage")
    if not any(
        entry["acquisition_center_offsets_seconds"]["maximum_absolute"] > 0
        for entry in entries
    ):
        raise SelectionError("selection entries lack a nonzero acquisition offset")
    pair = payload["duplicate_footprint_pair"]
    pair_keys = {
        "event_id",
        "ordinals",
        "spatial_ids",
        "palette_class_disagreement_voxels",
        "raw_absolute_difference_sum",
        "encoded_sum_difference",
    }
    if (
        not isinstance(pair, dict)
        or set(pair) != pair_keys
        or len(pair.get("ordinals", [])) != 2
        or not set(pair["ordinals"]).issubset(ordinals)
        or len(set(pair.get("spatial_ids", []))) != 2
        or any(
            not isinstance(pair[field], int)
            or isinstance(pair[field], bool)
            or pair[field] < (1 if field == "palette_class_disagreement_voxels" else 0)
            for field in (
                "palette_class_disagreement_voxels",
                "raw_absolute_difference_sum",
                "encoded_sum_difference",
            )
        )
    ):
        raise SelectionError("selection payload has an invalid duplicate-footprint pair")
    pair_entries = [entry for entry in entries if entry["ordinal"] in pair["ordinals"]]
    if (
        len(pair_entries) != 2
        or {entry["event_id"] for entry in pair_entries} != {pair.get("event_id")}
        or {entry["spatial_id"] for entry in pair_entries}
        != set(pair["spatial_ids"])
    ):
        raise SelectionError("duplicate-footprint evidence disagrees with selected entries")
    roles = payload["role_ordinals"]
    if (
        not isinstance(roles, dict)
        or set(roles)
        != {
            "low_activity",
            "high_activity",
            "maximum_human_reviewable_acquisition_center_offset",
        }
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value not in ordinals
            for value in roles.values()
        )
        or roles["low_activity"] == roles["high_activity"]
    ):
        raise SelectionError("selection role ordinals are outside the cohort")


def selection_marker_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.commit.json")


def _stable_directory(parent: Path) -> tuple[int, os.stat_result]:
    raw = Path(parent)
    if ".." in raw.parts:
        raise SelectionError("selection output path must not contain '..'")
    try:
        resolved = raw.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        raise SelectionError("selection output parent must already exist") from error
    if resolved != raw.absolute():
        raise SelectionError("selection output parent must be a canonical real directory")
    try:
        before = os.stat(resolved, follow_symlinks=False)
        descriptor = os.open(resolved, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        opened = os.fstat(descriptor)
    except OSError as error:
        raise SelectionError("cannot safely open selection output directory") from error
    if (
        not stat.S_ISDIR(before.st_mode)
        or not stat.S_ISDIR(opened.st_mode)
        or (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino)
    ):
        os.close(descriptor)
        raise SelectionError("selection output directory changed while opening")
    return descriptor, opened


def _assert_directory_stable(parent: Path, descriptor: int, opened: os.stat_result) -> None:
    try:
        current = os.stat(parent, follow_symlinks=False)
        held = os.fstat(descriptor)
    except OSError as error:
        raise SelectionError("selection output directory cannot be revalidated") from error
    identity = (opened.st_dev, opened.st_ino)
    if (
        not stat.S_ISDIR(current.st_mode)
        or not stat.S_ISDIR(held.st_mode)
        or (current.st_dev, current.st_ino) != identity
        or (held.st_dev, held.st_ino) != identity
    ):
        raise SelectionError("selection output directory changed during publication")


def _read_regular_at(directory_fd: int, name: str) -> bytes:
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    except OSError as error:
        raise SelectionError(f"cannot safely read existing selection file: {name}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SelectionError(f"selection publication entry is not regular: {name}")
        chunks: list[bytes] = []
        observed = 0
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            chunks.append(block)
            observed += len(block)
        after = os.fstat(descriptor)
        try:
            bound = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            raise SelectionError(
                f"selection publication entry changed while read: {name}"
            ) from error
        signature = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_nlink,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )
        if (
            observed != before.st_size
            or signature(before) != signature(after)
            or signature(after) != signature(bound)
        ):
            raise SelectionError(
                f"selection publication entry changed while read: {name}"
            )
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = os.write(descriptor, view[offset:])
        if written <= 0:
            raise SelectionError("short write during selection publication")
        offset += written


def _publish_bytes_at(directory_fd: int, name: str, payload: bytes) -> None:
    try:
        existing = _read_regular_at(directory_fd, name)
    except SelectionError:
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        except OSError as error:
            raise SelectionError(f"cannot inspect selection publication entry: {name}") from error
        else:
            raise
    if existing is not None:
        if existing != payload:
            raise SelectionError(f"refusing to overwrite conflicting selection file: {name}")
        return

    temporary = f".{name}.{secrets.token_hex(16)}.tmp"
    descriptor = -1
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=directory_fd,
        )
        _write_all(descriptor, payload)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        try:
            os.link(
                temporary,
                name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            if _read_regular_at(directory_fd, name) != payload:
                raise SelectionError(
                    f"selection publication raced with conflicting bytes: {name}"
                )
        os.fsync(directory_fd)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory_fd)


def _marker_for(path: Path, payload_bytes: bytes, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SELECTION_MARKER_SCHEMA,
        "protocol": SELECTION_PROTOCOL,
        "state": SELECTION_STATE,
        "selection": {
            "file": path.name,
            "bytes": len(payload_bytes),
            "sha256": hashlib.sha256(payload_bytes).hexdigest(),
        },
        "bindings": {
            "pipeline_commit": payload["pipeline_commit"],
            "source_manifest_sha256": payload["source_manifest_sha256"],
            "render_contract_sha256": payload["render_contract_sha256"],
            "raw_acquisition_receipt_sha256": payload[
                "raw_acquisition_receipt_sha256"
            ],
            "raw_inventory_sha256": payload["raw_inventory_sha256"],
        },
    }


def publish_selection(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Create or byte-identically resume a marker-committed selection."""

    materialized = dict(payload)
    _validate_selection_payload(materialized)
    if Path(path).name in {"", ".", ".."}:
        raise SelectionError("selection output filename is invalid")
    marker_path = selection_marker_path(Path(path))
    payload_bytes = _canonical_json_bytes(materialized)
    marker = _marker_for(Path(path), payload_bytes, materialized)
    marker_bytes = _canonical_json_bytes(marker)
    parent = Path(path).parent.resolve(strict=False)
    directory_fd, opened = _stable_directory(Path(path).parent)
    try:
        _assert_directory_stable(parent, directory_fd, opened)
        # A pre-existing marker is already the commit point.  Never recreate a
        # missing payload behind it; accept only the exact complete publication.
        try:
            committed_marker = _read_regular_at(directory_fd, marker_path.name)
        except SelectionError:
            try:
                os.stat(
                    marker_path.name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                committed_marker = None
            except OSError as error:
                raise SelectionError(
                    "cannot inspect selection commit marker"
                ) from error
            else:
                raise
        if committed_marker is not None:
            if committed_marker != marker_bytes:
                raise SelectionError(
                    "refusing to overwrite conflicting selection commit marker"
                )
            try:
                committed_payload = _read_regular_at(
                    directory_fd, Path(path).name
                )
            except SelectionError as error:
                raise SelectionError(
                    "committed selection is missing its exact payload"
                ) from error
            if committed_payload != payload_bytes:
                raise SelectionError(
                    "refusing to overwrite conflicting committed selection payload"
                )
            _assert_directory_stable(parent, directory_fd, opened)
        else:
            _publish_bytes_at(directory_fd, Path(path).name, payload_bytes)
            _assert_directory_stable(parent, directory_fd, opened)
            # The marker is deliberately published last and is the sole commit
            # point.  Payload-only interrupted states are not valid publications.
            _publish_bytes_at(directory_fd, marker_path.name, marker_bytes)
            _assert_directory_stable(parent, directory_fd, opened)
        observed_payload = _read_regular_at(directory_fd, Path(path).name)
        observed_marker = _read_regular_at(directory_fd, marker_path.name)
        if observed_payload != payload_bytes or observed_marker != marker_bytes:
            raise SelectionError("selection publication changed after commit")
    finally:
        os.close(directory_fd)
    return {
        "selection_path": str(Path(path).resolve()),
        "marker_path": str(marker_path.resolve()),
        "selection_bytes": len(payload_bytes),
        "selection_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "selected_ordinals": list(materialized["selected_ordinals"]),
    }


def verify_selection_publication(
    path: Path,
    *,
    expected_selection_sha256: str | None = None,
    expected_source_manifest_sha256: str | None = None,
    expected_raw_acquisition_receipt_sha256: str | None = None,
    expected_raw_inventory_sha256: str | None = None,
    expected_pipeline_commit: str | None = None,
    expected_render_contract_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify exact bytes, marker binding, and cohort semantics."""

    marker_path = selection_marker_path(path)
    parent = Path(path).parent.resolve(strict=False)
    directory_fd, opened = _stable_directory(Path(path).parent)
    try:
        _assert_directory_stable(parent, directory_fd, opened)
        payload_bytes = _read_regular_at(directory_fd, Path(path).name)
        try:
            marker_bytes = _read_regular_at(directory_fd, marker_path.name)
        except SelectionError as error:
            raise SelectionError(
                "selection payload exists without a valid commit marker"
            ) from error
        _assert_directory_stable(parent, directory_fd, opened)
        payload = json.loads(payload_bytes)
        marker = json.loads(marker_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SelectionError("cannot parse committed selection publication") from error
    finally:
        os.close(directory_fd)
    if (
        payload_bytes != _canonical_json_bytes(payload)
        or marker_bytes != _canonical_json_bytes(marker)
    ):
        raise SelectionError("selection publication is not canonical JSON")
    _validate_selection_payload(payload)
    if set(marker) != {"schema_version", "protocol", "state", "selection", "bindings"}:
        raise SelectionError("selection commit marker has noncanonical fields")
    if (
        marker["schema_version"] != SELECTION_MARKER_SCHEMA
        or marker["protocol"] != SELECTION_PROTOCOL
        or marker["state"] != SELECTION_STATE
    ):
        raise SelectionError("selection commit marker has the wrong protocol/state")
    expected_marker = _marker_for(path, payload_bytes, payload)
    if marker != expected_marker:
        raise SelectionError("selection commit marker does not bind the payload")
    digest = hashlib.sha256(payload_bytes).hexdigest()
    if expected_selection_sha256 is not None and digest != expected_selection_sha256:
        raise SelectionError("selection publication SHA-256 mismatch")
    if (
        expected_source_manifest_sha256 is not None
        and payload["source_manifest_sha256"] != expected_source_manifest_sha256
    ):
        raise SelectionError("selection publication binds the wrong source manifest")
    if (
        expected_raw_acquisition_receipt_sha256 is not None
        and payload["raw_acquisition_receipt_sha256"]
        != expected_raw_acquisition_receipt_sha256
    ):
        raise SelectionError(
            "selection publication binds the wrong Raw acquisition receipt"
        )
    if (
        expected_raw_inventory_sha256 is not None
        and payload["raw_inventory_sha256"] != expected_raw_inventory_sha256
    ):
        raise SelectionError("selection publication binds the wrong Raw inventory")
    if (
        expected_pipeline_commit is not None
        and payload["pipeline_commit"] != expected_pipeline_commit
    ):
        raise SelectionError("selection publication binds the wrong pipeline commit")
    if (
        expected_render_contract_sha256 is not None
        and payload["render_contract_sha256"]
        != expected_render_contract_sha256
    ):
        raise SelectionError("selection publication binds the wrong render contract")
    return payload


def selection_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Return the canonical digest of one already verified selection payload."""

    materialized = dict(payload)
    _validate_selection_payload(materialized)
    return hashlib.sha256(_canonical_json_bytes(materialized)).hexdigest()


def selection_entry_sha256(entry: Mapping[str, Any]) -> str:
    """Bind one selected sample to its exact offline selection entry."""

    return hashlib.sha256(_canonical_json_bytes(dict(entry))).hexdigest()


def build_and_publish_gate_b_selection(
    manifest_path: Path,
    audit_path: Path,
    dataset_root: Path,
    raw_inventory_path: Path,
    output_path: Path,
    *,
    pipeline_commit: str,
    expected_raw_acquisition_receipt_sha256: str,
    expected_raw_inventory_sha256: str,
    require_frozen_catalog: bool = True,
    expected_candidate_count: int = EXPECTED_CANDIDATE_COUNT,
    expected_source_object_count: int = EXPECTED_SOURCE_OBJECT_COUNT,
    expected_binding_count: int = EXPECTED_BINDING_COUNT,
    h5py_module: Any | None = None,
) -> dict[str, Any]:
    """Run complete preflight, select eight cases, then commit the audit."""

    if not _is_sha256(expected_raw_acquisition_receipt_sha256):
        raise SelectionError(
            "a reviewed frozen Raw acquisition receipt SHA-256 is required"
        )
    if not _is_sha256(expected_raw_inventory_sha256):
        raise SelectionError("a reviewed frozen Raw inventory SHA-256 is required")
    publication = verify_manifest_publication(
        manifest_path,
        audit_path,
        require_frozen_catalog=require_frozen_catalog,
    )
    payload: dict[str, Any]
    try:
        with open_verified_source_snapshot(
            publication.candidates,
            dataset_root,
            raw_inventory_path,
            expected_inventory_sha256=expected_raw_inventory_sha256,
            expected_acquisition_receipt_sha256=(
                expected_raw_acquisition_receipt_sha256
            ),
            source_manifest_sha256=publication.audit["manifest_sha256"],
            h5py_module=h5py_module,
        ) as snapshot:
            # This call must finish before any target-derived selection statistic
            # is collected or any selection payload is created.
            preflight = scan_candidate_sources(
                publication.candidates,
                dataset_root,
                snapshot=snapshot,
            )
            expected_preflight = {
                "candidate_count": expected_candidate_count,
                "source_object_count": expected_source_object_count,
                "verified_binding_count": expected_binding_count,
                "verified_tensor_count": expected_binding_count,
            }
            if preflight != expected_preflight:
                raise SelectionError(
                    "complete HDF5 preflight census mismatch: "
                    f"{preflight} != {expected_preflight}"
                )
            if len(publication.candidates) != expected_candidate_count:
                raise SelectionError("manifest candidate count changed after preflight")
            evidence = collect_candidate_evidence(publication.candidates, snapshot)
            if expected_candidate_count == EXPECTED_CANDIDATE_COUNT:
                _validate_frozen_population(evidence)
            duplicate_pairs = measure_duplicate_pairs(
                publication.candidates, evidence, snapshot
            )
            cohort = select_gate_b_cohort(evidence, duplicate_pairs)
            payload = build_selection_payload(
                evidence,
                cohort,
                pipeline_commit=pipeline_commit,
                source_manifest_sha256=publication.audit["manifest_sha256"],
                render_contract_sha256=publication.render_contract_sha256,
                raw_acquisition_receipt_sha256=(
                    snapshot.acquisition_receipt_sha256
                ),
                raw_inventory_sha256=snapshot.inventory_sha256,
                preflight=preflight,
            )
    except GenerationError as error:
        raise SelectionError(str(error)) from error
    # open_verified_source_snapshot re-hashes every held Raw object during
    # context exit.  Only after that succeeds may the commit marker be written.
    return publish_selection(output_path, payload)


__all__ = [
    "CandidateEvidence",
    "DuplicatePairEvidence",
    "EXPECTED_BINDING_COUNT",
    "EXPECTED_CANDIDATE_COUNT",
    "EXPECTED_SOURCE_OBJECT_COUNT",
    "GATE_B_SAMPLE_COUNT",
    "SELECTION_SCHEMA",
    "SelectedCohort",
    "SelectionError",
    "VilEvidence",
    "build_and_publish_gate_b_selection",
    "build_selection_payload",
    "collect_candidate_evidence",
    "compute_vil_evidence",
    "measure_duplicate_pairs",
    "publish_selection",
    "select_gate_b_cohort",
    "selection_entry_sha256",
    "selection_marker_path",
    "selection_payload_sha256",
    "verify_selection_publication",
]
