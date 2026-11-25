"""Deterministic, non-formal Task 293 candidate-window census."""

from __future__ import annotations

from typing import Any

from .config import CANDIDATE_INVENTORY_SCHEMA, DEFAULT_CONFIG, PipelineConfig
from .manifests import CandidateInventory, SourceManifest, canonical_sha256


LOCAL_CENSUS_SCOPE = "local-preflight-geometric-window-census"
LOCAL_CENSUS_BLOCKERS = (
    "local-preflight geometric window census is not reviewed formal scope evidence",
    "candidate-level HDF5, video, instruction, and privacy eligibility remain unaudited",
)


def _selection_stratum(boundary: int, *, first: int, last: int) -> str:
    if boundary == first == last:
        return "episode-start-and-end-window"
    if boundary == first:
        return "episode-start-window"
    if boundary == last:
        return "episode-end-window"
    return "episode-interior-window"


def _unique_blockers(source: SourceManifest) -> list[str]:
    ordered = (*source.formal_blockers, *LOCAL_CENSUS_BLOCKERS)
    return list(dict.fromkeys(ordered))


def build_local_candidate_inventory(
    source_manifest: SourceManifest,
    *,
    max_candidates: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Enumerate every geometrically complete window in explicit episode order.

    This intentionally does not read a directory, task-info payload, HDF5 dataset,
    or video.  The resulting artifact is always blocked from formal use; a later
    complete source audit must establish candidate-level eligibility.
    """

    config.validate()
    if (
        isinstance(max_candidates, bool)
        or not isinstance(max_candidates, int)
        or max_candidates < 1
    ):
        raise ValueError("max_candidates must be a positive integer")

    first_boundary = config.input_frames - 1
    episode_ranges: list[tuple[Any, int]] = []
    candidate_count = 0
    for episode in source_manifest.episodes:
        stop = episode.frame_count - config.target_frames
        count = stop - first_boundary
        if count < 1:
            raise ValueError("source episode has no geometrically complete window")
        candidate_count += count
        if candidate_count > max_candidates:
            raise ValueError(
                "geometric candidate count exceeds the explicit max_candidates budget"
            )
        episode_ranges.append((episode, stop))

    candidates: list[dict[str, Any]] = []
    for episode, stop in episode_ranges:
        last_boundary = stop - 1
        for boundary in range(first_boundary, stop):
            index = len(candidates)
            candidates.append(
                {
                    "index": index,
                    "sample_id": config.sample_id(index),
                    "episode_id": episode.episode_id,
                    "boundary_frame": boundary,
                    "split": episode.split,
                    "selection_stratum": _selection_stratum(
                        boundary,
                        first=first_boundary,
                        last=last_boundary,
                    ),
                    "instruction_source": {
                        "kind": "task_name",
                        "text_pointer": "/task_name",
                        "start_pointer": None,
                        "end_pointer": None,
                        "end_semantics": "episode",
                    },
                }
            )

    record: dict[str, Any] = {
        "schema_version": CANDIDATE_INVENTORY_SCHEMA,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "scope": LOCAL_CENSUS_SCOPE,
        "source_manifest_sha256": source_manifest.source_manifest_sha256,
        "formal_ready": False,
        "formal_blockers": _unique_blockers(source_manifest),
        "candidate_count": candidate_count,
        "candidates": candidates,
    }
    record["candidate_inventory_sha256"] = canonical_sha256(record)
    CandidateInventory.from_record(
        record, source_manifest=source_manifest, config=config
    )
    return record
