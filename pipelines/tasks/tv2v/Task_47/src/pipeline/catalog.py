"""Versioned deterministic source ledger for Task 47."""
from __future__ import annotations

import csv
import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path

from .config import DATASET_ORDER, EXPECTED_CANDIDATES, LEDGER_SHA256


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    source_candidate_index: int
    dataset: str
    source_id: str
    camera_view: str
    pairing_rule: str
    source_paired_frames: int
    source_fps: float
    segment_index: int
    segment_count: int
    frame_start: int
    frame_end: int
    segment_frames: int


def load_candidates(path: Path) -> tuple[Candidate, ...]:
    payload = path.read_bytes()
    observed_hash = hashlib.sha256(payload).hexdigest()
    if observed_hash != LEDGER_SHA256:
        raise ValueError(f"segment ledger SHA-256 mismatch: {observed_hash}")
    rows = list(csv.DictReader(payload.decode("utf-8").splitlines()))
    candidates = tuple(
        Candidate(
            index=int(row["candidate_index"]),
            sample_id=row["sample_id"],
            source_candidate_index=int(row["source_candidate_index"]),
            dataset=row["dataset"],
            source_id=row["source_id"],
            camera_view=row["camera_view"],
            pairing_rule=row["pairing_rule"],
            source_paired_frames=int(row["source_paired_frames"]),
            source_fps=float(row["source_fps"]),
            segment_index=int(row["segment_index"]),
            segment_count=int(row["segment_count"]),
            frame_start=int(row["frame_start"]),
            frame_end=int(row["frame_end"]),
            segment_frames=int(row["segment_frames"]),
        )
        for row in rows
    )
    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError(f"expected {EXPECTED_CANDIDATES} candidates, got {len(candidates)}")
    for expected_index, candidate in enumerate(candidates):
        expected_id = f"Task_47_depth_estimation_{expected_index:09d}"
        if candidate.index != expected_index or candidate.sample_id != expected_id:
            raise ValueError(f"non-canonical candidate identity at row {expected_index}")
        if (
            candidate.segment_count <= 0
            or candidate.segment_index < 0
            or candidate.segment_index >= candidate.segment_count
            or candidate.frame_start < 0
            or candidate.frame_end > candidate.source_paired_frames
            or candidate.frame_end <= candidate.frame_start
            or candidate.segment_frames != candidate.frame_end - candidate.frame_start
            or candidate.source_fps <= 0
        ):
            raise ValueError(f"invalid segment contract at row {expected_index}")
        duration = candidate.segment_frames / candidate.source_fps
        source_duration = candidate.source_paired_frames / candidate.source_fps
        if candidate.segment_count == 1:
            if candidate.frame_start != 0 or candidate.frame_end != candidate.source_paired_frames:
                raise ValueError(f"unsplit source is not complete at row {expected_index}")
            if source_duration > 20.0:
                raise ValueError(f"source longer than 20 seconds is not split at row {expected_index}")
        elif not 5.0 <= duration <= 10.0:
            raise ValueError(f"split segment is outside 5-10 seconds at row {expected_index}")
    observed_order = [DATASET_ORDER.index(candidate.dataset) for candidate in candidates]
    if observed_order != sorted(observed_order):
        raise ValueError("dataset order is not canonical")
    for dataset in DATASET_ORDER:
        source_segments = [
            (candidate.source_id, candidate.segment_index)
            for candidate in candidates
            if candidate.dataset == dataset
        ]
        if source_segments != sorted(source_segments):
            raise ValueError(f"{dataset} source IDs are not lexicographically ordered")
    for source_candidate_index, group_iterator in itertools.groupby(
        candidates, key=lambda candidate: candidate.source_candidate_index
    ):
        group = tuple(group_iterator)
        first = group[0]
        if len(group) != first.segment_count:
            raise ValueError(
                f"source {source_candidate_index} has incomplete segment count"
            )
        if [candidate.segment_index for candidate in group] != list(range(len(group))):
            raise ValueError(
                f"source {source_candidate_index} has non-contiguous segment indices"
            )
        if group[0].frame_start != 0 or group[-1].frame_end != first.source_paired_frames:
            raise ValueError(f"source {source_candidate_index} has incomplete frame coverage")
        if any(
            left.frame_end != right.frame_start
            for left, right in itertools.pairwise(group)
        ):
            raise ValueError(f"source {source_candidate_index} has a segment gap or overlap")
        if any(
            (
                candidate.dataset,
                candidate.source_id,
                candidate.source_paired_frames,
                candidate.source_fps,
                candidate.segment_count,
            )
            != (
                first.dataset,
                first.source_id,
                first.source_paired_frames,
                first.source_fps,
                first.segment_count,
            )
            for candidate in group
        ):
            raise ValueError(f"source {source_candidate_index} segment identity drifts")
    return candidates
