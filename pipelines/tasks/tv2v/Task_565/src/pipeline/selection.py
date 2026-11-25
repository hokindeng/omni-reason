"""Deterministic Gate B risk selection from the frozen full-source census."""

from __future__ import annotations

import hashlib


def _identity(candidate: dict) -> tuple[str, int, str]:
    return (
        candidate["source_name"],
        int(candidate["source_line_number"]),
        candidate["key_id"],
    )


def _stable(candidate: dict) -> str:
    return hashlib.sha256(
        f"{candidate['source_name']}\0{candidate['source_line_number']}\0{candidate['key_id']}".encode()
    ).hexdigest()


def select_validation_records(census: dict) -> list[dict]:
    extrema = census["global_extrema"]
    selections: list[dict] = []
    used: set[tuple[str, int, str]] = set()

    def add(stratum: str, candidate: dict) -> None:
        identity = _identity(candidate)
        if identity in used:
            return
        if int(candidate["stroke_count"]) < 2:
            raise ValueError(f"risk candidate is not Task_565 eligible: {stratum}")
        used.add(identity)
        selections.append({"stratum": stratum, **candidate})

    for name in (
        "max_stroke_count",
        "max_point_count",
        "max_duration_ms",
        "min_duration_ms",
        "min_point_count",
    ):
        add(name, extrema[name])

    pool = [
        candidate
        for category in census["categories"]
        for candidate in category.get("deterministic_candidates", [])
        if int(candidate.get("stroke_count", 0)) >= 2
    ]
    pool.sort(key=_stable)

    def first(stratum: str, predicate) -> None:
        for candidate in pool:
            if _identity(candidate) not in used and predicate(candidate):
                add(stratum, candidate)
                return
        raise ValueError(f"source census cannot satisfy Validation stratum: {stratum}")

    first("timestamp_nonmonotonic", lambda item: item["timestamp_nonmonotonic"])
    first("single_point_stroke", lambda item: int(item["single_point_strokes"]) > 0)
    first("recognized_false", lambda item: item["recognized"] is False)
    first("two_strokes", lambda item: int(item["stroke_count"]) == 2)

    remaining = [candidate for candidate in pool if _identity(candidate) not in used]
    add("high_stroke_count", max(remaining, key=lambda item: (int(item["stroke_count"]), _stable(item))))
    remaining = [candidate for candidate in pool if _identity(candidate) not in used]
    add("high_point_count", max(remaining, key=lambda item: (int(item["point_count"]), _stable(item))))
    remaining = [candidate for candidate in pool if _identity(candidate) not in used]
    add(
        "typical_geometry",
        min(
            remaining,
            key=lambda item: (
                abs(int(item["stroke_count"]) - 5),
                abs(int(item["point_count"]) - 150),
                abs(float(item["duration_ms"]) - 8000.0),
                _stable(item),
            ),
        ),
    )
    if len(selections) != 12:
        raise AssertionError("Task_565 Validation must contain 12 unique risk strata")
    return selections
