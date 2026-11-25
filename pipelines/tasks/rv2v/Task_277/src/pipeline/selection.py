from __future__ import annotations

from typing import Any

from .config import (
    COMBINED_CENSUS_SHA256,
    DSEC_SOURCE_ID,
    M3ED_SOURCE_ID,
    SOURCE_MANIFEST_SHA256,
    TASK_ID,
    TASK_NAME,
)
from .inventory import Candidate, MultiSourceBundle

DSEC_RISK_ANCHORS = (
    (
        0,
        "ordinary driving",
        "ordinary urban-road driving and lower Event-density anchor",
    ),
    (2, "high Event density", "urban-driving high Event-density anchor"),
    (5, "strong parallax", "fast motion and near-geometry/strong-parallax anchor"),
    (8, "difficult lighting", "high-motion difficult-lighting appearance anchor"),
    (9, "temporal boundary", "last legal window of the Interlaken DSEC sequence"),
)
DSEC_LEGACY_TIMESTAMPS = {
    0: {
        "reference": [49_599_200_500, 49_600_150_510],
        "target": [49_600_200_516, 49_604_200_534],
    },
    2: {
        "reference": [56_174_807_540, 56_175_757_539],
        "target": [56_175_807_541, 56_179_807_546],
    },
    5: {
        "reference": [51_809_250_497, 51_810_200_492],
        "target": [51_810_250_490, 51_814_250_727],
    },
    8: {
        "reference": [51_821_400_852, 51_822_350_754],
        "target": [51_822_400_786, 51_826_400_905],
    },
    9: {
        "reference": [51_825_450_523, 51_826_400_905],
        "target": [51_826_450_941, 51_830_451_068],
    },
}
M3ED_RISK_SPECS = (
    (
        "urban day",
        "car_urban_day_horse",
        "first",
        "urban-day appearance and traffic motion",
    ),
    (
        "urban night",
        "car_urban_night_penno_small_loop_darker",
        "first",
        "low-light urban-night appearance",
    ),
    (
        "forest/off-road",
        "car_forest_tree_tunnel",
        "first",
        "forest/off-road geometry and illumination",
    ),
    (
        "strong motion/parallax",
        "car_forest_into_ponds_long",
        "middle",
        "long off-road drive with strong motion/parallax risk",
    ),
    (
        "25-to-20 FPS resampling-sensitive",
        "car_urban_day_penno_big_loop",
        "max-alignment",
        "maximum frozen resampling alignment-error anchor",
    ),
)


def _dsec_record(candidate: Candidate, risk: str, rationale: str) -> dict[str, Any]:
    timestamps = DSEC_LEGACY_TIMESTAMPS.get(candidate.ordinal)
    if timestamps is None:
        raise ValueError("DSEC selection anchor lacks frozen exact timestamps")
    return {
        "source_dataset": candidate.source_dataset,
        "source_namespace": candidate.source_id,
        "ordinal": candidate.ordinal,
        "sample_id": candidate.sample_id,
        "sequence": candidate.sequence,
        "reference_range": list(candidate.reference_range or ()),
        "target_range": list(candidate.target_range or ()),
        "event_range_us": [timestamps["target"][0], timestamps["target"][1] + 50_000],
        "risk_stratum": risk,
        "coverage_strata": [f"source:{candidate.source_id}", risk],
        "selection_reason": rationale,
    }


def _pick_m3ed(candidates: list[Candidate], sequence: str, policy: str) -> Candidate:
    rows = [candidate for candidate in candidates if candidate.sequence == sequence]
    if not rows:
        raise ValueError(f"M3ED selection sequence is absent: {sequence}")
    if policy == "first":
        return rows[0]
    if policy == "middle":
        return rows[(len(rows) - 1) // 2]
    if policy == "max-alignment":
        return min(
            rows,
            key=lambda candidate: (
                -candidate.record["max_resampling_alignment_error_us"],
                candidate.ordinal,
            ),
        )
    raise ValueError(f"unsupported M3ED selection policy: {policy}")


def _m3ed_record(candidate: Candidate, risk: str, rationale: str) -> dict[str, Any]:
    row = candidate.record
    return {
        "source_dataset": candidate.source_dataset,
        "source_namespace": candidate.source_id,
        "ordinal": candidate.ordinal,
        "sample_id": candidate.sample_id,
        "sequence": candidate.sequence,
        "reference_range": row["reference_source_indices"],
        "target_range": row["target_source_indices"],
        "event_range_us": [
            row["target_first_timestamp_us"],
            row["target_last_timestamp_us"] + 50_000,
        ],
        "risk_stratum": risk,
        "coverage_strata": [f"source:{candidate.source_id}", risk],
        "selection_reason": rationale,
    }


def build_gate_b_selection(bundle: MultiSourceBundle) -> dict[str, Any]:
    dsec = {
        candidate.ordinal: candidate
        for candidate in bundle.candidates
        if candidate.source_id == DSEC_SOURCE_ID
    }
    dsec_records = [
        _dsec_record(dsec[ordinal], risk, rationale)
        for ordinal, risk, rationale in DSEC_RISK_ANCHORS
    ]
    m3ed_candidates = [
        candidate
        for candidate in bundle.candidates
        if candidate.source_id == M3ED_SOURCE_ID
    ]
    m3ed_records = [
        _m3ed_record(_pick_m3ed(m3ed_candidates, sequence, policy), risk, rationale)
        for risk, sequence, policy, rationale in M3ED_RISK_SPECS
    ]
    samples = dsec_records + m3ed_records
    if len({record["sample_id"] for record in samples}) != 10:
        raise ValueError("Gate B selection contains a duplicate sample")
    for index, record in enumerate(samples, start=1):
        record["selection_ordinal"] = index
    return {
        "schema": "task277-multi-source-gate-b-selection/1",
        "workflow": "engineering-workflow/3.5.1",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "combined_census_sha256": COMBINED_CENSUS_SHA256,
        "combined_census_count": len(bundle.candidates),
        "selection_policy": (
            "five frozen DSEC risk anchors plus five source-local deterministic M3ED "
            "sequence/policy anchors; no generation-failure substitution"
        ),
        "formal_validation_sample_count": 10,
        "source_allocation": {"dsec": 5, "m3ed": 5},
        "selection_frozen": True,
        "formal_validation_started": False,
        "old_dsec_only_gate_b_carry_forward": False,
        "samples": samples,
        "status": "FROZEN_NOT_GENERATED",
    }
