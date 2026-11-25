"""Source-lock validation and non-overlapping film-clip planning for Task 405."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.pipeline.config import FPS, FRAME_COUNT, RAW_PREFIX, TASK_ID, TASK_NAME


SOURCE_LOCK_SCHEMA = "task405-raw-source-lock/2"
FINAL_SAMPLE_COUNT = 1_000
CANDIDATE_FLOOR = FINAL_SAMPLE_COUNT
REQUIRED_RELEASES = (
    ("sprite-fright", "_cMxraX_5RE"),
    ("spring", "WhWc3b3KhnY"),
    ("cosmos-laundromat", "Y-rmzh0PI3c"),
    ("sintel", "eRsGyueVLvQ"),
    ("big-buck-bunny", "aqz-KE-bpKQ"),
    ("elephants-dream", "TLkA0RELQ1g"),
    ("charge", "UXqq0ZvbOnk"),
    ("wing-it", "u9lj-c29dxI"),
    ("coffee-run", "PVGeM40dABA"),
    ("caminandes-llamigos", "SkVqJ1SGeL0"),
    ("glass-half", "lqiN98z6Dak"),
)


@dataclass(frozen=True)
class FilmSource:
    source_id: str
    title: str
    filename: str
    sha256: str
    intervals: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class FilmCandidate:
    ordinal: int
    pool_index: int
    source_id: str
    title: str
    filename: str
    source_sha256: str
    first_frame_24fps: int
    last_frame_24fps: int
    rain_seed: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_id_text(self) -> str:
        return (
            f"film={self.source_id};frames24="
            f"{self.first_frame_24fps:09d}-{self.last_frame_24fps:09d};"
            f"rain_seed={self.rain_seed}"
        )


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} fields are invalid")


def parse_source_lock(payload: dict[str, Any]) -> tuple[FilmSource, ...]:
    """Validate the auditable v2 source-lock shape without touching media."""

    _exact_keys(
        payload,
        {
            "schema",
            "task",
            "raw_prefix",
            "privacy",
            "cadence",
            "renderer",
            "inventory",
            "objects",
        },
        "source lock",
    )
    if payload["schema"] != SOURCE_LOCK_SCHEMA:
        raise ValueError("source lock schema is invalid")
    if payload["task"] != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source lock task identity is invalid")
    if payload["raw_prefix"] != RAW_PREFIX:
        raise ValueError("source lock Raw prefix is non-canonical")
    if payload["privacy"] != "open-movie-fictional-content":
        raise ValueError("source lock privacy disposition is invalid")
    if payload["cadence"] != {
        "fps": FPS,
        "frame_count": FRAME_COUNT,
        "normalization": "ffmpeg-fps-before-frame-indexing",
    }:
        raise ValueError("source lock cadence is invalid")
    if payload["inventory"] != {
        "candidate_floor": CANDIDATE_FLOOR,
        "final_sample_count": FINAL_SAMPLE_COUNT,
        "window_policy": "non-overlapping-81-frame-windows-within-curated-intervals",
        "selection_policy": "source-round-robin-then-source-time-order",
        "content_acceptance_threshold": None,
    }:
        raise ValueError("source lock inventory policy is invalid")

    renderer = payload["renderer"]
    _exact_keys(
        renderer,
        {"name", "lineage", "parameters"},
        "source lock renderer",
    )
    if renderer["name"] != "task405-temporal-particle-rain/1":
        raise ValueError("renderer identity is invalid")
    lineage = renderer["lineage"]
    _exact_keys(
        lineage,
        {"paper", "repository", "commit", "license"},
        "source lock renderer lineage",
    )
    if (
        lineage["repository"]
        != "https://github.com/cv-stuttgart/DistractingDownpour"
        or lineage["commit"] != "8c5e8e19baf8847382d50d089348b5a6d2ed6664"
        or lineage["license"] != "GPL-3.0"
    ):
        raise ValueError("renderer lineage is invalid")
    if renderer["parameters"] != {
        "particle_count": 3000,
        "mask_width": 480,
        "mask_height": 270,
        "temporal_seed": "sha256-source-frame-pipeline-v1",
        "composite": "alpha-rain-plus-fixed-atmospheric-dimming",
    }:
        raise ValueError("renderer parameters are invalid")

    objects = payload["objects"]
    if not isinstance(objects, list) or not objects:
        raise ValueError("source lock objects must be a non-empty list")
    sources: list[FilmSource] = []
    seen_ids: set[str] = set()
    seen_filenames: set[str] = set()
    for index, item in enumerate(objects):
        _exact_keys(
            item,
            {
                "source_id",
                "title",
                "filename",
                "bytes",
                "sha256",
                "license",
                "attribution",
                "source_url",
                "release_id",
                "official_record_url",
                "s3_uri",
                "s3_version_id",
                "etag",
                "usable_intervals_24fps",
            },
            f"source lock objects[{index}]",
        )
        source_id = item["source_id"]
        filename = item["filename"]
        if (
            not isinstance(source_id, str)
            or re.fullmatch(r"[a-z0-9][a-z0-9-]*", source_id) is None
            or source_id in seen_ids
        ):
            raise ValueError(f"source lock objects[{index}] source_id is invalid")
        if not isinstance(filename, str) or Path(filename).name != filename or filename in seen_filenames:
            raise ValueError(f"source lock objects[{index}] filename is invalid")
        if not isinstance(item["bytes"], int) or item["bytes"] <= 0:
            raise ValueError(f"source lock objects[{index}] bytes is invalid")
        if not isinstance(item["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None:
            raise ValueError(f"source lock objects[{index}] SHA-256 is invalid")
        if not isinstance(item["license"], str) or not item["license"].startswith("CC BY"):
            raise ValueError(f"source lock objects[{index}] license is not CC BY")
        for field in (
            "title",
            "attribution",
            "source_url",
            "release_id",
            "official_record_url",
            "s3_version_id",
            "etag",
        ):
            if not isinstance(item[field], str) or not item[field]:
                raise ValueError(f"source lock objects[{index}] {field} is invalid")
        if item["s3_uri"] != f"{RAW_PREFIX}films/{filename}":
            raise ValueError(f"source lock objects[{index}] S3 URI is invalid")
        intervals = item["usable_intervals_24fps"]
        if not isinstance(intervals, list) or not intervals:
            raise ValueError(f"source lock objects[{index}] intervals are invalid")
        parsed_intervals: list[tuple[int, int]] = []
        prior_end = -1
        for interval in intervals:
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or not all(isinstance(value, int) for value in interval)
            ):
                raise ValueError(f"source lock objects[{index}] interval shape is invalid")
            start, end = interval
            if start < 0 or end - start < FRAME_COUNT or start < prior_end:
                raise ValueError(f"source lock objects[{index}] interval bounds are invalid")
            parsed_intervals.append((start, end))
            prior_end = end
        sources.append(
            FilmSource(
                source_id=source_id,
                title=item["title"],
                filename=filename,
                sha256=item["sha256"],
                intervals=tuple(parsed_intervals),
            )
        )
        seen_ids.add(source_id)
        seen_filenames.add(filename)
    observed_releases = tuple(
        (item["source_id"], item["release_id"])
        for item in objects
    )
    if observed_releases != REQUIRED_RELEASES:
        raise ValueError("source lock release set or ordering is invalid")
    if len({item["sha256"] for item in objects}) != len(objects):
        raise ValueError("source lock contains duplicate source content")
    if len({item["source_url"] for item in objects}) != len(objects):
        raise ValueError("source lock contains duplicate source URLs")
    return tuple(sources)


def load_source_lock(path: Path) -> tuple[dict[str, Any], tuple[FilmSource, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload, parse_source_lock(payload)


def plan_candidates(sources: tuple[FilmSource, ...]) -> tuple[FilmCandidate, ...]:
    """Build enough non-overlapping windows for the 1,000-sample final set."""

    by_source: list[list[tuple[int, int]]] = []
    for source in sources:
        windows = []
        for start, end in source.intervals:
            windows.extend(
                (first, first + FRAME_COUNT - 1)
                for first in range(start, end - FRAME_COUNT + 1, FRAME_COUNT)
            )
        by_source.append(windows)

    ordered: list[tuple[int, int, int]] = []
    max_windows = max((len(windows) for windows in by_source), default=0)
    for position in range(max_windows):
        for source_index, windows in enumerate(by_source):
            if position < len(windows):
                first, last = windows[position]
                ordered.append((source_index, first, last))
    if len(ordered) < CANDIDATE_FLOOR:
        raise ValueError(
            f"candidate inventory has {len(ordered)} windows; "
            f"at least {CANDIDATE_FLOOR} are required"
        )

    result = []
    for pool_index, (source_index, first, last) in enumerate(ordered, start=1):
        source = sources[source_index]
        seed_material = (
            f"{source.sha256}:{first}:{last}:task405-temporal-particle-rain/1"
        ).encode("utf-8")
        rain_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
        result.append(
            FilmCandidate(
                ordinal=pool_index,
                pool_index=pool_index,
                source_id=source.source_id,
                title=source.title,
                filename=source.filename,
                source_sha256=source.sha256,
                first_frame_24fps=first,
                last_frame_24fps=last,
                rain_seed=rain_seed,
            )
        )
    return tuple(result)


def select_candidates(
    candidates: tuple[FilmCandidate, ...],
    count: int,
) -> tuple[FilmCandidate, ...]:
    if count <= 0 or count > FINAL_SAMPLE_COUNT:
        raise ValueError(f"count must be in 1..{FINAL_SAMPLE_COUNT}")
    if len(candidates) < CANDIDATE_FLOOR:
        raise ValueError("candidate floor has not been met")
    return candidates[:count]
