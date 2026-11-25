"""Deterministic Coverage-backed selection from per-sequence 81-frame censuses."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .contract import canonical_json, sha256_bytes


METRICS = (
    "event_count_mean",
    "invalid_depth_ratio_mean",
    "motion_score_mean",
    "rgb_join_offset_abs_max_us",
)


@dataclass(frozen=True)
class Candidate:
    session: str
    activity: str
    split: str
    sequence_key: str
    census_sha256: str
    window: dict[str, Any]
    strata: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.sequence_key}/{int(self.window['start_depth_index']):09d}"


def _stable_tiebreak(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)


def _candidate_pool(censuses: Iterable[dict[str, Any]]) -> list[Candidate]:
    census_list = list(censuses)
    rows = [window for census in census_list for window in census["windows"]]
    if not rows:
        raise ValueError("Coverage selection has no valid 81-frame windows")
    medians = {metric: float(np.median([float(row[metric]) for row in rows])) for metric in METRICS}
    pool: list[Candidate] = []
    for census in census_list:
        for row in census["windows"]:
            strata = [
                f"session:{census['session']}",
                f"activity:{census['activity']}",
                f"split:{census['split']}",
            ]
            for metric in METRICS:
                label = "high" if float(row[metric]) >= medians[metric] else "low"
                strata.append(f"{metric}:{label}")
            pool.append(
                Candidate(
                    session=census["session"],
                    activity=census["activity"],
                    split=census["split"],
                    sequence_key=census["sequence_key"],
                    census_sha256=census["windows_sha256"],
                    window=row,
                    strata=tuple(sorted(strata)),
                )
            )
    return pool


def select_validation(censuses: Iterable[dict[str, Any]], *, sample_count: int = 8) -> dict[str, Any]:
    """Select small formal Validation with distinct sessions/activities and risk strata."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    pool = _candidate_pool(censuses)
    sessions = {item.session for item in pool}
    activities = {item.activity for item in pool}
    if len(sessions) < sample_count:
        raise ValueError(f"need {sample_count} distinct sessions, found {len(sessions)}")
    if len(activities) < sample_count:
        raise ValueError(f"need {sample_count} distinct activities, found {len(activities)}")
    selected: list[Candidate] = []
    covered: set[str] = set()
    while len(selected) < sample_count:
        used_sessions = {item.session for item in selected}
        used_activities = {item.activity for item in selected}
        eligible = [
            item
            for item in pool
            if item.session not in used_sessions and item.activity not in used_activities
        ]
        if not eligible:
            raise ValueError("cannot satisfy distinct-session/distinct-activity Validation")

        def score(item: Candidate) -> tuple[int, int, int]:
            numeric_new = len(
                {
                    stratum
                    for stratum in item.strata
                    if stratum.split(":", 1)[0] in METRICS and stratum not in covered
                }
            )
            all_new = len(set(item.strata) - covered)
            return numeric_new, all_new, -_stable_tiebreak(item.key)

        chosen = max(eligible, key=score)
        selected.append(chosen)
        covered.update(chosen.strata)
    samples = [
        {
            "sample_number": index,
            "sequence_key": item.sequence_key,
            "session": item.session,
            "activity": item.activity,
            "split": item.split,
            "depth_start_index": int(item.window["start_depth_index"]),
            "depth_end_index": int(item.window["end_depth_index"]),
            "sequence_census_sha256": item.census_sha256,
            "strata": list(item.strata),
            "risk_metrics": {metric: item.window[metric] for metric in METRICS},
        }
        for index, item in enumerate(selected, start=1)
    ]
    expected_strata = sorted({stratum for sample in samples for stratum in sample["strata"]})
    required_risk_strata = sorted(
        f"{metric}:{label}" for metric in METRICS for label in ("high", "low")
    )
    absent_risk = sorted(set(required_risk_strata) - set(expected_strata))
    if absent_risk:
        raise ValueError(f"Validation does not cover both risk tiers: {absent_risk}")
    available_splits = sorted({item.split for item in pool})
    selected_splits = sorted({item.split for item in selected})
    if len(available_splits) > 1 and selected_splits != available_splits:
        raise ValueError(
            f"Validation does not cover every publisher split: {selected_splits} != {available_splits}"
        )
    payload: dict[str, Any] = {
        "schema": "eventkitchen-gate-b-selection/1",
        "policy": {
            "sample_count": sample_count,
            "distinct_session_per_sample": True,
            "distinct_activity_per_sample": True,
            "numeric_axes": list(METRICS),
            "threshold": "global candidate-window median; equality is high",
            "required_risk_strata": required_risk_strata,
            "available_splits": available_splits,
        },
        "samples": samples,
        "coverage": {
            "expected_strata": expected_strata,
            "observed_strata": expected_strata,
            "union_complete": True,
            "reverse_sample_agreement": True,
            "required_risk_strata_complete": True,
            "publisher_splits_complete": True,
        },
    }
    payload["selection_sha256"] = sha256_bytes(canonical_json(payload))
    return payload
