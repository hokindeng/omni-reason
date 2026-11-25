"""Timestamp-safe clip and deterministic option selection."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from .config import (
    FPS,
    MAX_GPS_ERROR_SECONDS,
    MAX_TIMESTAMP_ERROR_SECONDS,
    NUM_FRAMES,
    WINDOW_SECONDS,
)


@dataclass(frozen=True)
class Place:
    city: str
    country: str
    latitude: float
    longitude: float

    @property
    def label(self) -> tuple[str, str]:
        return self.city, self.country


def haversine_km(a: Place, b: Place) -> float:
    radius = 6371.0088
    lat1, lat2 = math.radians(a.latitude), math.radians(b.latitude)
    dlat = lat2 - lat1
    dlon = math.radians(b.longitude - a.longitude)
    value = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(value))


DISTRACTOR_ROLES = ("near_same_country", "similar_foreign", "far_foreign")


def correct_slot(sample_key: str) -> int:
    """Stable slot assignment; formal catalogs also enforce aggregate balance."""
    return hashlib.sha256(("Task_552/slot/" + sample_key).encode()).digest()[0] % 4


def choose_options(
    correct: Place,
    pool: list[Place],
    distractor_labels: dict[str, dict[str, str]],
    sample_key: str,
) -> tuple[list[Place], int, list[str]]:
    """Build one curated mixed-difficulty option set deterministically."""
    if set(distractor_labels) != set(DISTRACTOR_ROLES):
        raise ValueError("distractors must define all three mixed-difficulty roles")
    place_index = {item.label: item for item in pool}
    distractors = []
    for role in DISTRACTOR_ROLES:
        label = distractor_labels[role]
        if set(label) != {"city", "country"}:
            raise ValueError(f"invalid {role} label")
        place = place_index.get((label["city"], label["country"]))
        if place is None or place.label == correct.label:
            raise ValueError(f"unknown or duplicate {role} distractor")
        distractors.append(place)
    near, similar, far = distractors
    if near.country != correct.country:
        raise ValueError("near_same_country must share the correct country")
    if similar.country == correct.country or far.country == correct.country:
        raise ValueError("foreign distractors must use different countries")
    if similar.country == far.country:
        raise ValueError("foreign distractors must use two different countries")
    if haversine_km(correct, far) < 3000:
        raise ValueError("far_foreign must be at least 3000 km from the answer")
    slot = correct_slot(sample_key)
    options = distractors[:]
    roles = list(DISTRACTOR_ROLES)
    options.insert(slot, correct)
    roles.insert(slot, "correct")
    if len({item.label for item in options}) != 4:
        raise ValueError("option labels must be distinct")
    return options, slot, roles


def select_frame_rows(timestamps: list[float], start_time: float) -> list[int]:
    """Map a 10 fps, 8 s grid to 80 distinct real source frames.

    Each output is copied from an actual decoded source frame. No padding,
    looping, duplicate frame selection, or interpolation is permitted.
    """
    if len(timestamps) < NUM_FRAMES:
        raise ValueError("source has fewer than 80 timestamped frames")
    if any(not math.isfinite(value) for value in timestamps):
        raise ValueError("frame timestamps must be finite")
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("frame timestamps must be strictly increasing")

    indices: list[int] = []
    cursor = 0
    for output_index in range(NUM_FRAMES):
        wanted = start_time + output_index / FPS
        while cursor + 1 < len(timestamps) and abs(
            timestamps[cursor + 1] - wanted
        ) < abs(timestamps[cursor] - wanted):
            cursor += 1
        if abs(timestamps[cursor] - wanted) > MAX_TIMESTAMP_ERROR_SECONDS:
            raise ValueError(
                f"no real source frame close enough to output time {wanted:.3f}"
            )
        indices.append(cursor)
    if len(indices) != NUM_FRAMES or len(set(indices)) != NUM_FRAMES:
        raise ValueError(
            "80 distinct real source frames are required; duplication is forbidden"
        )
    if any(right <= left for left, right in zip(indices, indices[1:])):
        raise ValueError("selected source frames must be strictly increasing")
    return indices


def choose_window_start(
    timestamps: list[float], gps_timestamps: list[float] | None = None
) -> float:
    """Choose a deterministic span with a strict frame grid and nearby GPS."""
    if len(timestamps) < NUM_FRAMES:
        raise ValueError("source has fewer than 80 timestamped frames")
    if any(not math.isfinite(value) for value in timestamps):
        raise ValueError("frame timestamps must be finite")
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("frame timestamps must be strictly increasing")
    latest = timestamps[-1] - (NUM_FRAMES - 1) / FPS
    candidates = [value for value in timestamps if value <= latest]
    if not candidates:
        raise ValueError("source has under eight seconds of timestamped frames")
    usable = latest - timestamps[0]
    preferred = timestamps[0] + min(max(usable * 0.35, 1.0), usable)
    for start in sorted(candidates, key=lambda value: (abs(value - preferred), value)):
        midpoint = start + WINDOW_SECONDS / 2
        if gps_timestamps is not None and (
            not gps_timestamps
            or min(abs(value - midpoint) for value in gps_timestamps)
            > MAX_GPS_ERROR_SECONDS
        ):
            continue
        try:
            select_frame_rows(timestamps, start)
        except ValueError:
            continue
        return round(start, 6)
    raise ValueError("source has no continuous 80-frame window at 10 fps")


def assigned_split(source_group: str) -> str:
    """Keep all rides from one robot in one deterministic split."""
    bucket = (
        int.from_bytes(
            hashlib.sha256(("Task_552/split/" + source_group).encode()).digest()[:8],
            "big",
        )
        % 100
    )
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"
