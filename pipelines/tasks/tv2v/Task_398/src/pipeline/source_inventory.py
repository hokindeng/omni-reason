"""Freeze a reviewed Gate B subset from a provisional source inventory."""

from __future__ import annotations

from typing import Any

from .annotations import Candidate, candidates_by_index, canonical_sha256


def finalize_source_inventory(
    provisional: dict[str, Any],
    selection: dict[str, Any],
    candidates: list[Candidate],
    candidate_inventory_sha256: str,
) -> dict[str, Any]:
    """Return an exact eight-source inventory without introducing new records."""
    if provisional.get("schema_version") != "task-398-source-inventory/1":
        raise ValueError("provisional source inventory schema is not canonical")
    provisional_without_digest = dict(provisional)
    recorded_digest = provisional_without_digest.pop("source_inventory_sha256", None)
    if recorded_digest != canonical_sha256(provisional_without_digest):
        raise ValueError("provisional source inventory digest mismatch")
    if selection.get("schema_version") != "task-398-gate-b-selection/1":
        raise ValueError("selection schema is not canonical")
    if selection.get("candidate_inventory_sha256") != candidate_inventory_sha256:
        raise ValueError("selection is bound to another candidate inventory")
    samples = selection.get("samples")
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValueError("Gate B selection must contain exactly eight samples")
    indices = [int(item["index"]) for item in samples]
    if len(indices) != len(set(indices)):
        raise ValueError("Gate B selection contains duplicate indices")
    by_source = {item["source_name"]: item for item in provisional.get("sources", [])}
    if len(by_source) != len(provisional.get("sources", [])):
        raise ValueError("provisional source inventory contains duplicate sources")
    selected_sources = []
    indexed_candidates = candidates_by_index(candidates)
    for item, index in zip(samples, indices, strict=True):
        candidate = indexed_candidates.get(index)
        if candidate is None:
            raise ValueError(f"selection index is not eligible: {index}")
        if item.get("source_name") != candidate.source_name:
            raise ValueError(f"selection source mismatch at index {index}")
        record = by_source.get(candidate.source_name)
        if record is None:
            raise ValueError(f"selected source was not provisionally audited: {candidate.source_name}")
        selected_sources.append(record)
    result = {
        "schema_version": provisional["schema_version"],
        "task": provisional["task"],
        "source_census_sha256": provisional["source_census_sha256"],
        "annotations": provisional["annotations"],
        "sources": sorted(selected_sources, key=lambda item: item["source_name"]),
    }
    result["source_inventory_sha256"] = canonical_sha256(result)
    return result
