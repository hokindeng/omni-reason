"""Deterministic risk-stratified Gate B candidate selection."""

from __future__ import annotations

from .config import TASK_ID, TASK_NAME
from .source import derived_split


def record_facts(index: int, record: dict) -> dict:
    return {
        "ordinal": index,
        "sample_id": f"{TASK_ID}_{TASK_NAME}_{index:09d}",
        "source_id": record["key_id"],
        "category": record["word"],
        "split": derived_split(record["key_id"]),
        "stroke_count": len(record["drawing"]),
        "point_count": sum(len(stroke[0]) for stroke in record["drawing"]),
        "duration_ms": int(record["drawing"][-1][2][-1] - record["drawing"][0][2][0]),
    }


def select_validation_records(records: list[dict]) -> list[dict]:
    """Return eight unique samples spanning deterministic risk extrema and held-out splits."""
    if len(records) < 8:
        raise ValueError("Gate B selection requires at least eight records")
    candidates = [record_facts(index, record) for index, record in enumerate(records)]
    selected: list[dict] = []
    selected_ordinals: set[int] = set()
    selected_categories: set[str] = set()

    def choose(
        stratum: str,
        *,
        metric: str | None = None,
        maximum: bool = False,
        split: str | None = None,
    ) -> None:
        pool = [
            item
            for item in candidates
            if item["ordinal"] not in selected_ordinals
            and (split is None or item["split"] == split)
        ]
        if not pool:
            raise ValueError(f"no unused candidate available for stratum {stratum}")
        diverse = [item for item in pool if item["category"] not in selected_categories]
        if diverse:
            pool = diverse
        if metric is None:
            chosen = min(pool, key=lambda item: item["ordinal"])
        elif maximum:
            chosen = min(pool, key=lambda item: (-item[metric], item["ordinal"]))
        else:
            chosen = min(pool, key=lambda item: (item[metric], item["ordinal"]))
        selected.append({"stratum": stratum, **chosen})
        selected_ordinals.add(chosen["ordinal"])
        selected_categories.add(chosen["category"])

    choose("fewest_strokes", metric="stroke_count")
    choose("most_strokes", metric="stroke_count", maximum=True)
    choose("fewest_points", metric="point_count")
    choose("most_points", metric="point_count", maximum=True)
    choose("shortest_duration", metric="duration_ms")
    choose("longest_duration", metric="duration_ms", maximum=True)
    choose("validation_split", split="validation")
    choose("test_split", split="test")
    return selected
