"""Official RepCount-A annotation and video inventory."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    EXPECTED_ELIGIBLE_CYCLES,
    EXPECTED_ELIGIBLE_VIDEOS,
    EXPECTED_EXCLUDED_VIDEOS,
    EXPECTED_PART_A_VIDEOS,
    FROZEN_MEDIA_EXCLUSIONS,
    SPLIT_ORDER,
    TASK_ID,
    TASK_NAME,
)


LABEL_COLUMN = re.compile(r"^L([0-9]+)$", re.IGNORECASE)
NAME_FIELDS = ("name", "video", "video_name", "filename")
ACTION_FIELDS = ("type", "class", "action", "action_type", "label")
COUNT_FIELDS = ("count", "repetition", "repetitions", "num_repetitions")
CANONICAL_ACTION_CLASS = {
    "battle_rope": "battle_rope",
    "bench_pressing": "bench_pressing",
    "benchpressing": "bench_pressing",
    "front_raise": "front_raise",
    "frontraise": "front_raise",
    "jump_jack": "jump_jack",
    "jumpjacks": "jump_jack",
    "others": "others",
    "pommelhorse": "pommel_horse",
    "pull_up": "pull_up",
    "pullups": "pull_up",
    "push_up": "push_up",
    "pushups": "push_up",
    "situp": "sit_up",
    "squant": "squat",
    "squat": "squat",
}


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _first_nonempty(row: dict[str, str], names: tuple[str, ...]) -> str | None:
    lowered = {key.casefold(): key for key in row}
    for name in names:
        key = lowered.get(name.casefold())
        if key is not None and row[key].strip():
            return row[key].strip()
    return None


@dataclass(frozen=True)
class Cycle:
    start: int
    end: int


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    video_name: str
    action_class: str
    cycles: tuple[Cycle, ...]
    video_path: Path

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_sample_id(self) -> str:
        return f"{self.split}/{self.video_name}"

    @property
    def stable_key(self) -> str:
        return self.source_sample_id

    @property
    def canonical_action_class(self) -> str:
        try:
            return CANONICAL_ACTION_CLASS[self.action_class]
        except KeyError as error:
            raise ValueError(
                f"Unknown official RepCount action class: {self.action_class}"
            ) from error


@dataclass(frozen=True)
class ParsedRow:
    split: str
    row_number: int
    video_name: str
    action_class: str
    cycles: tuple[Cycle, ...]


@dataclass(frozen=True)
class Exclusion:
    split: str
    row_number: int
    video_name: str
    action_class: str
    reasons: tuple[str, ...]
    declared_count: int | None
    boundary_pair_count: int

    @property
    def source_sample_id(self) -> str:
        return f"{self.split}/{self.video_name}"


class RepCountSource:
    def __init__(self, root: Path, *, require_official_count: bool = True):
        self.root = root
        self.require_official_count = require_official_count

    @staticmethod
    def _parse_row(
        split: str,
        row: dict[str, str],
        row_number: int,
    ) -> tuple[ParsedRow | None, Exclusion | None]:
        video_name = _first_nonempty(row, NAME_FIELDS)
        if video_name is None:
            raise ValueError(f"{split}.csv row {row_number}: video name is missing")
        if "/" in video_name or "\\" in video_name or video_name in {".", ".."}:
            raise ValueError(f"{split}.csv row {row_number}: unsafe video name")
        action = _first_nonempty(row, ACTION_FIELDS)
        if action is None:
            raise ValueError(f"{split}.csv row {row_number}: action class is missing")
        label_columns: list[tuple[int, str]] = []
        for key in row:
            match = LABEL_COLUMN.fullmatch(key.strip())
            if match:
                label_columns.append((int(match.group(1)), key))
        label_columns.sort()
        labels: list[int] = []
        for _, key in label_columns:
            value = row[key].strip()
            if value:
                labels.append(int(value))
        raw_count = _first_nonempty(row, COUNT_FIELDS)
        declared_count = int(float(raw_count)) if raw_count is not None else None
        reasons: list[str] = []
        if not labels and declared_count != 0:
            reasons.append("NO_CYCLE_BOUNDARIES")
        elif labels and len(labels) % 2:
            reasons.append("ODD_BOUNDARY_COUNT")
        cycles = tuple(
            Cycle(start=labels[index], end=labels[index + 1])
            for index in range(0, len(labels) - 1, 2)
        )
        previous_end = -1
        for cycle in cycles:
            if cycle.start < 0 or cycle.end <= cycle.start:
                reasons.append("NONPOSITIVE_CYCLE")
            if cycle.start < previous_end:
                reasons.append("OVERLAPPING_CYCLES")
            previous_end = cycle.end
        if declared_count is None:
            reasons.append("MISSING_DECLARED_COUNT")
        elif declared_count != len(cycles):
            reasons.append("COUNT_BOUNDARY_MISMATCH")
        if reasons:
            return None, Exclusion(
                split=split,
                row_number=row_number,
                video_name=video_name,
                action_class=action,
                reasons=tuple(sorted(set(reasons))),
                declared_count=declared_count,
                boundary_pair_count=len(cycles),
            )
        return (
            ParsedRow(
                split=split,
                row_number=row_number,
                video_name=video_name,
                action_class=action,
                cycles=cycles,
            ),
            None,
        )

    def _scan(self) -> tuple[tuple[ParsedRow, ...], tuple[Exclusion, ...]]:
        rows: list[ParsedRow] = []
        exclusions: list[Exclusion] = []
        for split in SPLIT_ORDER:
            path = self.root / "annotation" / f"{split}.csv"
            if not path.is_file():
                raise ValueError(f"Official annotation is missing: {path}")
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames is None:
                    raise ValueError(f"Official annotation has no header: {path}")
                for row_number, row in enumerate(reader, start=2):
                    parsed, exclusion = self._parse_row(split, row, row_number)
                    if parsed is not None:
                        source_id = f"{parsed.split}/{parsed.video_name}"
                        media_reasons = FROZEN_MEDIA_EXCLUSIONS.get(source_id)
                        if media_reasons is None:
                            rows.append(parsed)
                        else:
                            exclusions.append(
                                Exclusion(
                                    split=parsed.split,
                                    row_number=parsed.row_number,
                                    video_name=parsed.video_name,
                                    action_class=parsed.action_class,
                                    reasons=media_reasons,
                                    declared_count=len(parsed.cycles),
                                    boundary_pair_count=len(parsed.cycles),
                                )
                            )
                    if exclusion is not None:
                        exclusions.append(exclusion)
        if self.require_official_count and len(rows) + len(exclusions) != EXPECTED_PART_A_VIDEOS:
            raise ValueError(
                f"Expected {EXPECTED_PART_A_VIDEOS} official Part-A rows; "
                f"found {len(rows) + len(exclusions)}"
            )
        if self.require_official_count and (
            len(rows) != EXPECTED_ELIGIBLE_VIDEOS
            or len(exclusions) != EXPECTED_EXCLUDED_VIDEOS
            or sum(len(row.cycles) for row in rows) != EXPECTED_ELIGIBLE_CYCLES
        ):
            raise ValueError(
                "Measured RepCount-A eligibility differs from the frozen source audit"
            )
        seen_sources: set[str] = set()
        seen_video_splits: dict[str, str] = {}
        identities = [
            (row.split, row.video_name) for row in rows
        ] + [(item.split, item.video_name) for item in exclusions]
        for split, video_name in identities:
            source_id = f"{split}/{video_name}"
            if source_id in seen_sources:
                raise ValueError(f"Duplicate annotation source: {source_id}")
            seen_sources.add(source_id)
            prior_split = seen_video_splits.get(video_name.casefold())
            if prior_split is not None and prior_split != split:
                raise ValueError(
                    f"Video ID crosses official splits: {video_name} "
                    f"({prior_split}, {split})"
                )
            seen_video_splits[video_name.casefold()] = split
        return tuple(rows), tuple(exclusions)

    def candidates(self) -> tuple[Candidate, ...]:
        parsed, _ = self._scan()
        by_source: dict[str, ParsedRow] = {}
        by_video_id: dict[str, str] = {}
        for row in parsed:
            source_id = f"{row.split}/{row.video_name}"
            if source_id in by_source:
                raise ValueError(f"Duplicate annotation source: {source_id}")
            prior_split = by_video_id.get(row.video_name.casefold())
            if prior_split is not None and prior_split != row.split:
                raise ValueError(
                    f"Video ID crosses official splits: {row.video_name} "
                    f"({prior_split}, {row.split})"
                )
            by_source[source_id] = row
            by_video_id[row.video_name.casefold()] = row.split
        order = {name: index for index, name in enumerate(SPLIT_ORDER)}
        sorted_rows = sorted(
            parsed,
            key=lambda row: (
                order[row.split],
                row.video_name.casefold(),
                row.video_name,
            ),
        )
        candidates: list[Candidate] = []
        for ordinal, row in enumerate(sorted_rows):
            video_path = self.root / "video" / row.split / row.video_name
            if not video_path.is_file():
                raise ValueError(f"Annotated video is missing: {video_path}")
            candidates.append(
                Candidate(
                    ordinal=ordinal,
                    split=row.split,
                    video_name=row.video_name,
                    action_class=row.action_class,
                    cycles=row.cycles,
                    video_path=video_path,
                )
            )
        return tuple(candidates)

    def inventory_report(self) -> dict[str, Any]:
        candidates = self.candidates()
        parsed, exclusions = self._scan()
        annotated = {
            f"{row.split}/{row.video_name}" for row in parsed
        } | {item.source_sample_id for item in exclusions}
        actual: set[str] = set()
        for split in SPLIT_ORDER:
            directory = self.root / "video" / split
            if not directory.is_dir():
                raise ValueError(f"Official video split is missing: {directory}")
            actual.update(
                f"{split}/{path.name}"
                for path in directory.iterdir()
                if path.is_file() and path.suffix.casefold() == ".mp4"
            )
        missing = sorted(annotated - actual)
        unannotated = sorted(actual - annotated)
        if missing:
            raise ValueError(f"Annotated videos missing from inventory: {missing[:8]}")
        if unannotated:
            raise ValueError(f"Unannotated videos found in official splits: {unannotated[:8]}")
        document: dict[str, Any] = {
            "schema": "task308-repcount-source-inventory/1",
            "dataset": "RepCount Part-A",
            "official_annotation_row_count": len(parsed) + len(exclusions),
            "candidate_count": len(candidates),
            "excluded_video_count": len(exclusions),
            "video_file_count": len(actual),
            "cycle_count": sum(len(candidate.cycles) for candidate in candidates),
            "split_counts": dict(
                sorted(Counter(candidate.split for candidate in candidates).items())
            ),
            "action_counts": dict(
                sorted(Counter(candidate.action_class for candidate in candidates).items())
            ),
            "canonical_action_counts": dict(
                sorted(
                    Counter(
                        candidate.canonical_action_class for candidate in candidates
                    ).items()
                )
            ),
            "candidate_order": (
                "official split train, valid, test; casefolded video filename; "
                "exact video filename"
            ),
            "group_key": "video filename; one official video belongs to one split",
            "exclusions": [
                {
                    "source_sample_id": item.source_sample_id,
                    "csv_row": item.row_number,
                    "action_class": item.action_class,
                    "reason_codes": list(item.reasons),
                    "declared_count": item.declared_count,
                    "boundary_pair_count": item.boundary_pair_count,
                    "replacement_allowed": False,
                }
                for item in exclusions
            ],
            "candidates": [
                {
                    "ordinal": candidate.ordinal,
                    "sample_id": candidate.sample_id,
                    "source_sample_id": candidate.source_sample_id,
                    "action_class": candidate.action_class,
                    "canonical_action_class": candidate.canonical_action_class,
                    "cycles": [
                        [cycle.start, cycle.end] for cycle in candidate.cycles
                    ],
                    "video_bytes": candidate.video_path.stat().st_size,
                }
                for candidate in candidates
            ],
        }
        document["inventory_sha256"] = hashlib.sha256(
            _canonical_bytes(document)
        ).hexdigest()
        return document
