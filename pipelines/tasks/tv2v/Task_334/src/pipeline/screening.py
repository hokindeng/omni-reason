"""Deterministic Gate B coverage selection over composition-screened candidates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


GATE_B_STRATA = ("early_three_shot", "late_two_shot")
MIN_GATE_B_SAMPLES = 6
MAX_GATE_B_SAMPLES = 8


def select_gate_b_candidates(
    eligible: dict[str, dict[str, list[dict[str, Any]]]],
    configurations: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select six to eight unique candidates with explicit coverage exceptions.

    Each configuration first requests one candidate from each primary stratum. If
    a primary stratum has no eligible candidate, the selector uses the first
    unused eligible candidate from the sibling stratum in the same configuration.
    If both slots are exhausted after that configuration is represented, the
    unfilled request is recorded instead of duplicating media. It never changes
    composition eligibility or crosses focal configurations.
    """

    selected: list[dict[str, Any]] = []
    coverage_exceptions: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    represented_configurations: set[str] = set()
    for configuration in configurations:
        strata = eligible.get(configuration, {})
        for requested_stratum in GATE_B_STRATA:
            selected_stratum = requested_stratum
            available = [
                item
                for item in strata.get(requested_stratum, [])
                if int(item["candidate_index"]) not in used_indices
            ]
            if not available:
                selected_stratum = next(
                    stratum
                    for stratum in GATE_B_STRATA
                    if stratum != requested_stratum
                )
                available = [
                    item
                    for item in strata.get(selected_stratum, [])
                    if int(item["candidate_index"]) not in used_indices
                ]
                if not available:
                    coverage_exceptions.append(
                        {
                            "configuration": configuration,
                            "requested_stratum": requested_stratum,
                            "selected_stratum": None,
                            "selection_omitted": True,
                            "reason": (
                                "requested stratum had zero eligible candidates and "
                                "the sibling had no unused eligible candidate"
                            ),
                        }
                    )
                    continue
                coverage_exceptions.append(
                    {
                        "configuration": configuration,
                        "requested_stratum": requested_stratum,
                        "selected_stratum": selected_stratum,
                        "selection_omitted": False,
                        "reason": "requested stratum had zero eligible candidates",
                    }
                )
            chosen = dict(available[0])
            chosen["requested_stratum"] = requested_stratum
            chosen["selected_stratum"] = selected_stratum
            chosen["fallback_used"] = selected_stratum != requested_stratum
            candidate_index = int(chosen["candidate_index"])
            if candidate_index in used_indices:
                raise ValueError("Gate B selection contains a duplicate candidate")
            used_indices.add(candidate_index)
            represented_configurations.add(str(configuration))
            selected.append(chosen)

    if not MIN_GATE_B_SAMPLES <= len(selected) <= MAX_GATE_B_SAMPLES:
        raise ValueError("Gate B screening must select six to eight unique candidates")
    if len(used_indices) != len(selected):
        raise ValueError("Gate B selection contains duplicate candidates")
    if represented_configurations != {str(item) for item in configurations}:
        raise ValueError("Gate B screening must cover every focal configuration")
    if {str(item["selected_stratum"]) for item in selected} != set(GATE_B_STRATA):
        raise ValueError("Gate B screening must cover both two-shot and three-shot cases")
    return selected, coverage_exceptions
