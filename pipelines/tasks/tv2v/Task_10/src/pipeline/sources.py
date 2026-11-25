"""Gate-A-approved input plan and preflight-frozen eligible identities for Task 10 v4."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG


@dataclass(frozen=True)
class PlannedCandidate:
    plan_index: int
    source: str
    split: str
    unit_id: str
    archive_uri: str
    member_prefix: str
    window_start: int | None
    window_end: int | None


@dataclass(frozen=True)
class Candidate(PlannedCandidate):
    index: int
    crop: dict[str, Any] | None
    source_geometry: dict[str, Any] | None
    canonical_label_count: int
    assignment_digest: str


TASK_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_PLAN = TASK_ROOT / "verification/2026-07-27_task10-v4-candidate-plan.json"
FROZEN_ELIGIBLE_MANIFEST = (
    TASK_ROOT / "verification/2026-07-27_task10-v4-eligible-manifest.json"
)
EXPECTED_PLAN_COUNT = 856
EXPECTED_PLAN_SHA256 = "9da273945c0c006cf959e64b9e064869046dc7a8095a205d4d4a7a5fd1f2a049"

RAW_ROOT = DEFAULT_CONFIG.raw_uri
SKILLCORNER_ARCHIVE = (
    f"{RAW_ROOT}/skillcorner_opendata/skillcorner_opendata_6f440362_lfs.tar.gz"
)
SOCCERTRACK_ARCHIVE = f"{RAW_ROOT}/soccertrack/soccertrack.zip"
SPORTSMOT_ARCHIVE_BY_SPLIT = {
    "train": f"{RAW_ROOT}/sportsmot/dataset/train.tar",
    "val": f"{RAW_ROOT}/sportsmot/dataset/val.tar",
}


def _canonical_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_location(source: str, split: str, unit_id: str) -> tuple[str, str]:
    if source == "skillcorner" and split == "matches":
        return SKILLCORNER_ARCHIVE, f"opendata/data/matches/{unit_id}"
    if source == "soccertrack" and split in {"top_view", "wide_view"}:
        return SOCCERTRACK_ARCHIVE, split
    if source == "sportsmot" and split in SPORTSMOT_ARCHIVE_BY_SPLIT:
        return SPORTSMOT_ARCHIVE_BY_SPLIT[split], f"{split}/{unit_id}"
    raise ValueError(f"unsupported Task 10 source identity: {source}/{split}/{unit_id}")


def _validate_window(source: str, split: str, start: Any, end: Any) -> None:
    if source == "skillcorner":
        if start is not None or end is not None:
            raise ValueError("SkillCorner plan must defer its deterministic window start")
        return
    if source == "soccertrack":
        expected = {(value, value + 119) for value in (1, 121, 241, 361, 481, 601)}
        if (start, end) not in expected:
            raise ValueError(f"invalid SoccerTrack v4 window: {split}/{start}-{end}")
        return
    if source == "sportsmot" and (start, end) == (1, 120):
        return
    raise ValueError(f"invalid Task 10 v4 window: {source}/{split}/{start}-{end}")


def enumerate_candidate_plan() -> list[PlannedCandidate]:
    """Load the exact 856-unit Gate-A-approved preimplementation input plan."""
    manifest = json.loads(CANDIDATE_PLAN.read_text(encoding="utf-8"))
    rows = manifest.get("candidates")
    if not isinstance(rows, list) or len(rows) != EXPECTED_PLAN_COUNT:
        raise ValueError("Task 10 v4 candidate plan must contain exactly 856 input units")
    observed_hash = _canonical_hash(rows)
    if observed_hash != EXPECTED_PLAN_SHA256:
        raise ValueError(f"Task 10 v4 candidate-plan hash mismatch: {observed_hash}")
    if manifest.get("candidate_list_sha256") != EXPECTED_PLAN_SHA256:
        raise ValueError("Task 10 v4 candidate plan declares an unexpected hash")

    candidates: list[PlannedCandidate] = []
    for expected_plan_index, row in enumerate(rows):
        if row.get("candidate_plan_index") != expected_plan_index:
            raise ValueError(f"candidate plan row {expected_plan_index} has a noncanonical index")
        source = str(row["source"])
        split = str(row["split"])
        unit_id = str(row["unit_id"])
        start = row.get("window_start")
        end = row.get("window_end")
        _validate_window(source, split, start, end)
        archive_uri, member_prefix = _source_location(source, split, unit_id)
        candidates.append(
            PlannedCandidate(
                plan_index=expected_plan_index,
                source=source,
                split=split,
                unit_id=unit_id,
                archive_uri=archive_uri,
                member_prefix=member_prefix,
                window_start=None if start is None else int(start),
                window_end=None if end is None else int(end),
            )
        )
    return candidates


def enumerate_candidates() -> list[Candidate]:
    """Load the exhaustive-preflight-frozen eligible manifest used for output numbering."""
    if not FROZEN_ELIGIBLE_MANIFEST.is_file():
        raise RuntimeError(
            "Task 10 v4 eligible manifest is not frozen; run the exhaustive read-only preflight"
        )
    manifest = json.loads(FROZEN_ELIGIBLE_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("candidate_plan_sha256") != EXPECTED_PLAN_SHA256:
        raise ValueError("eligible manifest is not bound to the approved Task 10 v4 plan")
    rows = manifest.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Task 10 v4 eligible manifest must contain at least one candidate")
    observed_hash = _canonical_hash(rows)
    if manifest.get("eligible_list_sha256") != observed_hash:
        raise ValueError("Task 10 v4 eligible-manifest hash mismatch")

    plan = enumerate_candidate_plan()
    candidates: list[Candidate] = []
    seen_plan_indices: set[int] = set()
    previous_plan_index = -1
    for expected_index, row in enumerate(rows):
        if row.get("index") != expected_index:
            raise ValueError(f"eligible row {expected_index} has a noncontinuous output index")
        if row.get("sample_id") != DEFAULT_CONFIG.sample_id(expected_index):
            raise ValueError(f"eligible row {expected_index} has a noncanonical sample ID")
        plan_index = int(row["plan_index"])
        if plan_index in seen_plan_indices or not 0 <= plan_index < len(plan):
            raise ValueError(f"eligible row {expected_index} has an invalid plan index")
        if plan_index <= previous_plan_index:
            raise ValueError("eligible rows must preserve candidate-plan ordering")
        seen_plan_indices.add(plan_index)
        previous_plan_index = plan_index
        planned = plan[plan_index]
        observed_start = row.get("window_start")
        observed_end = row.get("window_end")
        if planned.source == "skillcorner":
            if (
                not isinstance(observed_start, int)
                or observed_start <= 0
                or observed_end != observed_start + DEFAULT_CONFIG.max_frames - 1
            ):
                raise ValueError("eligible SkillCorner row has an invalid resolved window")
        elif (observed_start, observed_end) != (
            planned.window_start,
            planned.window_end,
        ):
            raise ValueError(f"eligible row {expected_index} changed its planned window")
        expected_identity = {
            "source": planned.source,
            "split": planned.split,
            "unit_id": planned.unit_id,
            "window_start": observed_start,
            "window_end": observed_end,
        }
        observed_identity = {
            key: row.get(key)
            for key in ("source", "split", "unit_id", "window_start", "window_end")
        }
        if observed_identity != expected_identity:
            raise ValueError(f"eligible row {expected_index} disagrees with its plan identity")
        crop = row.get("crop")
        if crop is not None and not isinstance(crop, dict):
            raise ValueError("eligible crop must be an object or null")
        if planned.split == "wide_view" and crop is None:
            raise ValueError("eligible wide-view row must freeze its crop")
        if planned.split != "wide_view" and crop is not None:
            raise ValueError("only eligible wide-view rows may declare a crop")
        source_geometry = row.get("source_geometry")
        if (
            not isinstance(source_geometry, dict)
            or not isinstance(source_geometry.get("width"), int)
            or not isinstance(source_geometry.get("height"), int)
            or source_geometry["width"] <= 0
            or source_geometry["height"] <= 0
        ):
            raise ValueError("eligible row must freeze positive source width and height")
        label_count = row.get("canonical_label_count")
        if not isinstance(label_count, int) or label_count <= 0:
            raise ValueError("eligible row must freeze a positive canonical label count")
        assignment_digest = row.get("assignment_digest")
        if (
            not isinstance(assignment_digest, str)
            or len(assignment_digest) != 64
            or any(character not in "0123456789abcdef" for character in assignment_digest)
        ):
            raise ValueError("eligible row must freeze a canonical assignment digest")
        candidates.append(
            Candidate(
                plan_index=plan_index,
                source=planned.source,
                split=planned.split,
                unit_id=planned.unit_id,
                archive_uri=planned.archive_uri,
                member_prefix=planned.member_prefix,
                window_start=None if row.get("window_start") is None else int(row["window_start"]),
                window_end=None if row.get("window_end") is None else int(row["window_end"]),
                index=expected_index,
                crop=crop,
                source_geometry=source_geometry,
                canonical_label_count=label_count,
                assignment_digest=assignment_digest,
            )
        )
    if manifest.get("eligible_count") != len(candidates):
        raise ValueError("eligible manifest declares the wrong candidate count")
    return candidates


def candidate_manifest(candidates: list[Candidate]) -> list[dict[str, Any]]:
    return [
        {
            "index": candidate.index,
            "plan_index": candidate.plan_index,
            "source": candidate.source,
            "split": candidate.split,
            "unit_id": candidate.unit_id,
            "window_start": candidate.window_start,
            "window_end": candidate.window_end,
            "crop": candidate.crop,
            "source_geometry": candidate.source_geometry,
            "canonical_label_count": candidate.canonical_label_count,
            "assignment_digest": candidate.assignment_digest,
            "sample_id": DEFAULT_CONFIG.sample_id(candidate.index),
        }
        for candidate in candidates
    ]
