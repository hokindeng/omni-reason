"""Deterministic non-overlapping 16x6-hour WeatherBench 2 windows."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

from .config import (
    EXPECTED_CANONICAL_WINDOWS,
    EXPECTED_SPLIT_COUNTS,
    STEP_HOURS,
    TASK_ID,
    TASK_NAME,
    TIME_STEPS,
)

EPOCH = datetime(1959, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    logical_sample_id: str
    split: str
    group_id: str
    start_utc: str
    end_utc: str
    time_index_start: int
    time_index_end: int
    timestamps_utc: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["timestamps_utc"] = list(self.timestamps_utc)
        return value


SPLIT_BLOCKS = (
    ("train", datetime(1959, 1, 1, tzinfo=timezone.utc), 5296),
    ("val", datetime(2017, 1, 2, tzinfo=timezone.utc), 182),
    ("test", datetime(2020, 1, 1, tzinfo=timezone.utc), 274),
)


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _time_index(value: datetime) -> int:
    seconds = int((value - EPOCH).total_seconds())
    step_seconds = STEP_HOURS * 3600
    if seconds < 0 or seconds % step_seconds:
        raise ValueError(f"timestamp is not on the 6-hour coordinate: {value}")
    return seconds // step_seconds


def build_candidates() -> list[Candidate]:
    candidates: list[Candidate] = []
    ordinal = 0
    for split, block_start, count in SPLIT_BLOCKS:
        for block_ordinal in range(count):
            start = block_start + timedelta(
                hours=block_ordinal * TIME_STEPS * STEP_HOURS
            )
            timestamps = tuple(
                _iso(start + timedelta(hours=index * STEP_HOURS))
                for index in range(TIME_STEPS)
            )
            start_index = _time_index(start)
            end_index = start_index + TIME_STEPS - 1
            start_token = start.strftime("%Y%m%dT%HZ")
            candidates.append(
                Candidate(
                    ordinal=ordinal,
                    sample_id=f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}",
                    logical_sample_id=(
                        f"wb2-era5-z500-t2m-{start_token}-16x6h"
                    ),
                    split=split,
                    group_id=f"wb2-era5-{start_token}",
                    start_utc=timestamps[0],
                    end_utc=timestamps[-1],
                    time_index_start=start_index,
                    time_index_end=end_index,
                    timestamps_utc=timestamps,
                )
            )
            ordinal += 1
    if len(candidates) != EXPECTED_CANONICAL_WINDOWS:
        raise AssertionError("canonical WeatherBench window count drift")
    observed = {
        split: sum(candidate.split == split for candidate in candidates)
        for split in EXPECTED_SPLIT_COUNTS
    }
    if observed != EXPECTED_SPLIT_COUNTS:
        raise AssertionError(f"split count drift: {observed}")
    if len({candidate.time_index_start for candidate in candidates}) != len(candidates):
        raise AssertionError("duplicate canonical window start")
    return candidates


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None = None,
    ordinals: Iterable[int] | None = None,
    start_utcs: Iterable[str] | None = None,
) -> list[Candidate]:
    selectors = sum(value is not None for value in (num_samples, ordinals, start_utcs))
    if selectors > 1:
        raise ValueError("num_samples, ordinals, and start_utcs are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        return candidates[:num_samples]
    if ordinals is not None:
        requested = list(ordinals)
        if len(set(requested)) != len(requested) or any(value < 0 for value in requested):
            raise ValueError("ordinals must be unique non-negative integers")
        by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
        missing = sorted(set(requested) - set(by_ordinal))
        if missing:
            raise ValueError(f"unknown ordinals: {missing}")
        return [by_ordinal[value] for value in requested]
    if start_utcs is not None:
        requested = list(start_utcs)
        if len(set(requested)) != len(requested):
            raise ValueError("start UTC selectors must be unique")
        by_start = {candidate.start_utc: candidate for candidate in candidates}
        missing = sorted(set(requested) - set(by_start))
        if missing:
            raise ValueError(f"unknown canonical start UTCs: {missing}")
        return [by_start[value] for value in requested]
    return candidates
