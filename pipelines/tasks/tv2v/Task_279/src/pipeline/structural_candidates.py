"""Non-generating structural candidate proposal for Task 279.

The proposal derives annotation-only windows from the one reviewed formal
episode-evidence identity.  It does not approve privacy, verify payloads, or
produce candidates accepted by the generation path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import FormalEpisodeRecord
from .selection import (
    EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256,
    FORMAL_EPISODE_COUNT,
    canonical_sha256,
    load_formal_episode_evidence,
)
from .upstream_census import (
    EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256,
    load_upstream_pointer_census,
)


SCHEMA_VERSION = "task279-structural-candidate-proposal/1"
RULE_ID = "segment-onset-3s-input-5s-target-uniform-30fps-v3"
INPUT_FRAME_COUNT = 9
TARGET_FRAME_COUNT = 15
EXPECTED_SEGMENT_COUNT = 591
EXPECTED_STRUCTURAL_CANDIDATE_COUNT = 378
EXPECTED_STRUCTURAL_EXCLUSION_COUNT = 213
EXPECTED_STRATUM_COUNTS = {
    "pick-onset": 45,
    "navigation-onset": 197,
    "placement-onset": 136,
}
STRATA = (
    (
        "pick-onset",
        "Pick up the blue tray.",
    ),
    (
        "navigation-onset",
        "Turn right, move forward, turn right and stop in front of the blue box.",
    ),
    (
        "placement-onset",
        "Place the blue tray on the shelves.",
    ),
)
EXPECTED_STRUCTURAL_EXCLUSION_SHA256 = (
    "c635caf72649e59f9fc02d34475e433a31056d6a2ea3b76c598cf0394978419e"
)
ELIGIBILITY_BLOCKERS = (
    "episode-privacy-review-pending",
    "canonical-raw-version-inventory-not-complete",
    "payload-content-not-verified",
    "hdf5-structure-not-verified",
    "multiview-media-not-verified",
    "corpus-privacy-not-verified",
    "deduplication-not-complete",
    "formal-candidate-rule-not-approved",
    "expected-full-units-not-derived",
)


def _task_record(config: PipelineConfig) -> dict[str, str]:
    return {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }


def _candidate_identity(
    *,
    episode: FormalEpisodeRecord,
    segment_ordinal: int,
    input_start: int,
    split: int,
    target_end: int,
) -> str:
    identity = {
        "rule_id": RULE_ID,
        "source_revision": DEFAULT_CONFIG.source_revision,
        "formal_episode_evidence_sha256": (
            EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256
        ),
        "episode_id": episode.episode_id,
        "sidecar_record_sha256": episode.sidecar_record_sha256,
        "segment_ordinal": segment_ordinal,
        "input_sampled_range": [input_start, split],
        "target_sampled_range": [split, target_end],
    }
    return f"task279-structural-{canonical_sha256(identity)}"


def _assert_trusted_evidence(
    evidence: Any,
    episodes: Iterable[FormalEpisodeRecord],
    *,
    config: PipelineConfig,
) -> tuple[FormalEpisodeRecord, ...]:
    if config != DEFAULT_CONFIG:
        raise ValueError(
            "structural proposal configuration must be the frozen Task 279 contract"
        )
    records = tuple(episodes)
    if not isinstance(evidence, dict):
        raise ValueError("structural proposal evidence must be an object")
    supplied_digest = evidence.get("formal_episode_evidence_sha256")
    unsigned = dict(evidence)
    unsigned.pop("formal_episode_evidence_sha256", None)
    if (
        supplied_digest != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256
        or canonical_sha256(unsigned) != supplied_digest
    ):
        raise ValueError(
            "structural proposal requires the reviewed formal episode evidence"
        )
    if (
        evidence.get("upstream_pointer_census_sha256")
        != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
        or evidence.get("source_revision") != config.source_revision
        or evidence.get("episode_count") != FORMAL_EPISODE_COUNT
        or evidence.get("privacy_counts")
        != {"pending": FORMAL_EPISODE_COUNT, "approved": 0, "excluded": 0}
        or evidence.get("formal_ready") is not False
        or evidence.get("valid") is not True
        or len(records) != FORMAL_EPISODE_COUNT
        or evidence.get("episodes") != [record.safe_record() for record in records]
    ):
        raise ValueError("structural proposal evidence is not fully rebound")
    if any(record.privacy_status != "pending" for record in records):
        raise ValueError("structural proposal v1 requires privacy to remain pending")
    return records


def _structural_exclusion_reasons(
    *,
    segment_start: int,
    segment_stop: int,
    source_fps: float,
) -> list[str]:
    reasons: list[str] = []
    if not 45.0 <= source_fps <= 70.0:
        reasons.append("source-fps-outside-45-to-70")
    if segment_start < INPUT_FRAME_COUNT:
        reasons.append("left-context-shorter-than-9")
    if segment_stop - segment_start < TARGET_FRAME_COUNT:
        reasons.append("target-segment-shorter-than-15")
    return reasons


def derive_structural_candidate_proposal(
    evidence: Any,
    episodes: Iterable[FormalEpisodeRecord],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Derive the fixed annotation-only proposal from trusted episode records."""

    records = _assert_trusted_evidence(evidence, episodes, config=config)
    candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    observed_stratum_counts = {name: 0 for name, _ in STRATA}
    observed_segment_count = 0

    for episode_index, episode in enumerate(records):
        if episode.sampled_fps != 3.0 or len(episode.segments) != len(STRATA):
            raise ValueError("structural proposal requires three 3 Hz segments")
        mapping = episode.sampled_frame_mapping
        for segment_ordinal, (segment, stratum) in enumerate(
            zip(episode.segments, STRATA)
        ):
            stratum_name, expected_description = stratum
            observed_segment_count += 1
            if segment.step_description != expected_description:
                raise ValueError("structural proposal segment semantics are not exact")
            segment_start = segment.start_frame
            segment_stop = segment.end_frame + 1
            reasons = _structural_exclusion_reasons(
                segment_start=segment_start,
                segment_stop=segment_stop,
                source_fps=episode.source_fps,
            )
            common = {
                "episode_index": episode_index,
                "episode_id": episode.episode_id,
                "segment_ordinal": segment_ordinal,
                "stratum": stratum_name,
                "step_description": segment.step_description,
                "official_segment_sampled_range": [segment_start, segment_stop],
                "sidecar_record_sha256": episode.sidecar_record_sha256,
                "source_pointer": episode.source_pointer.safe_record(),
            }
            if reasons:
                exclusions.append(
                    {
                        **common,
                        "reason_codes": reasons,
                        "eligible": False,
                    }
                )
                continue

            input_start = segment_start - INPUT_FRAME_COUNT
            split = segment_start
            target_end = split + TARGET_FRAME_COUNT
            if not (
                0 <= input_start < split < target_end <= segment_stop <= len(mapping)
            ):
                raise ValueError("structural proposal derived an invalid sampled window")
            input_raw_start = mapping[input_start]
            split_raw = mapping[split]
            target_raw_stop = (
                mapping[target_end]
                if target_end < len(mapping)
                else episode.trajectory_length
            )
            input_raw_indices = list(range(input_raw_start, split_raw))
            target_raw_indices = list(range(split_raw, target_raw_stop))
            state_raw_index = split_raw - 1
            if (
                not input_raw_indices
                or not target_raw_indices
                or input_raw_indices[-1] + 1 != target_raw_indices[0]
                or state_raw_index != input_raw_indices[-1]
            ):
                raise ValueError("dense raw timeline is not exactly adjacent")
            candidate = {
                "structural_index": len(candidates),
                "structural_candidate_id": _candidate_identity(
                    episode=episode,
                    segment_ordinal=segment_ordinal,
                    input_start=input_start,
                    split=split,
                    target_end=target_end,
                ),
                **common,
                "input_sampled_range": [input_start, split],
                "target_sampled_range": [split, target_end],
                "input_raw_range": [input_raw_start, split_raw],
                "target_raw_range": [split_raw, target_raw_stop],
                "state_raw_index": state_raw_index,
                "output_fps": config.output_fps,
                "privacy_status": "pending",
                "eligible": False,
                "eligibility_blockers": list(ELIGIBILITY_BLOCKERS),
            }
            candidates.append(candidate)
            observed_stratum_counts[stratum_name] += 1

    observed_exclusions = tuple(
        (
            item["episode_id"],
            item["segment_ordinal"],
            item["reason_codes"][0],
        )
        for item in exclusions
    )
    if (
        observed_segment_count != EXPECTED_SEGMENT_COUNT
        or len(candidates) != EXPECTED_STRUCTURAL_CANDIDATE_COUNT
        or len(exclusions) != EXPECTED_STRUCTURAL_EXCLUSION_COUNT
        or observed_stratum_counts != EXPECTED_STRATUM_COUNTS
        or canonical_sha256(observed_exclusions)
        != EXPECTED_STRUCTURAL_EXCLUSION_SHA256
    ):
        raise ValueError("structural proposal census differs from the reviewed rule")
    candidate_ids = [item["structural_candidate_id"] for item in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("structural proposal candidate identities are not unique")

    stratum_records = [
        {
            "segment_ordinal": ordinal,
            "stratum": name,
            "step_description": description,
            "official_segment_count": FORMAL_EPISODE_COUNT,
            "structural_candidate_count": observed_stratum_counts[name],
            "structural_exclusion_count": (
                FORMAL_EPISODE_COUNT - observed_stratum_counts[name]
            ),
        }
        for ordinal, (name, description) in enumerate(STRATA)
    ]
    value: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": _task_record(config),
        "scope": "annotation-only-non-generating-structural-proposal",
        "bindings": {
            "source_revision": config.source_revision,
            "official_sidecar_sha256": config.expected_annotation_sha256,
            "upstream_pointer_census_sha256": (
                EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
            ),
            "formal_episode_evidence_sha256": (
                EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256
            ),
        },
        "rule": {
            "id": RULE_ID,
            "sampled_fps": 3.0,
            "segment_end_semantics": "inclusive-in-sidecar",
            "input_sampled_range": "[segment_start-9, segment_start)",
            "target_sampled_range": "[segment_start, segment_start+15)",
            "raw_timeline_selection": (
                "uniform nearest source frames at 30 FPS from contiguous half-open ranges"
            ),
            "state_raw_index": "target_start_raw-1",
            "output_fps": 30.0,
            "structural_requirements": [
                "source_fps between 45 and 70 inclusive",
                "segment_start >= 9",
                "segment_end_inclusive - segment_start + 1 >= 15",
            ],
        },
        "episode_count": FORMAL_EPISODE_COUNT,
        "official_segment_count": observed_segment_count,
        "strata": stratum_records,
        "structural_candidate_count": len(candidates),
        "structural_exclusion_count": len(exclusions),
        "eligible_candidate_count": 0,
        "expected_full_units": None,
        "candidates": candidates,
        "structural_exclusions": exclusions,
        "claims": {
            "structural_proposal_count_derived": True,
            "formal_candidate_count_derived": False,
            "expected_full_units_derived": False,
            "canonical_raw_versions_complete": False,
            "payload_content_verified": False,
            "hdf5_structure_verified": False,
            "multiview_media_verified": False,
            "corpus_privacy_verified": False,
            "deduplication_completed": False,
            "formal_gate_b_evidence": False,
        },
        "formal_ready": False,
        "generation_compatible": False,
        "blockers": list(ELIGIBILITY_BLOCKERS),
        "valid": True,
    }
    value["structural_candidate_proposal_sha256"] = canonical_sha256(value)
    return value


def build_structural_candidate_proposal(
    *,
    annotation_path: str | Path,
    upstream_pointer_census_path: str | Path,
    formal_episode_evidence_path: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Load, independently rebind, and derive the proposal from locked files."""

    if config != DEFAULT_CONFIG:
        raise ValueError(
            "structural proposal configuration must be the frozen Task 279 contract"
        )
    census = load_upstream_pointer_census(upstream_pointer_census_path)
    evidence, episodes = load_formal_episode_evidence(
        formal_episode_evidence_path,
        annotation_path=annotation_path,
        upstream_pointer_census=census,
        expected_upstream_pointer_census_sha256=(
            EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
        ),
        config=config,
    )
    return derive_structural_candidate_proposal(evidence, episodes, config=config)


def proposal_payload(value: Any) -> bytes:
    """Serialize a proposal as deterministic, finite, human-readable JSON."""

    return (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def validate_structural_candidate_proposal(
    value: Any,
    *,
    evidence: Any,
    episodes: Iterable[FormalEpisodeRecord],
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Require byte-semantic equality with a fresh trusted derivation."""

    if not isinstance(value, dict):
        raise ValueError("structural candidate proposal must be an object")
    supplied_digest = value.get("structural_candidate_proposal_sha256")
    unsigned = dict(value)
    unsigned.pop("structural_candidate_proposal_sha256", None)
    if (
        not isinstance(supplied_digest, str)
        or len(supplied_digest) != hashlib.sha256().digest_size * 2
        or canonical_sha256(unsigned) != supplied_digest
    ):
        raise ValueError("structural candidate proposal SHA-256 mismatch")
    expected = derive_structural_candidate_proposal(
        evidence,
        episodes,
        config=config,
    )
    if value != expected:
        raise ValueError("structural candidate proposal differs from the fixed rule")
    return value
