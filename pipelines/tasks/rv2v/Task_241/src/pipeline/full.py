"""Deterministic Task 241 Full selection and payload identity contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .config import (
    CLRS_30_ALGORITHMS,
    EXPECTED_FULL_UNITS,
    FULL_SELECTION_SCHEMA,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_DATASET,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    sample_id_for,
)

CORE_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
REFERENCE_FILES = ("reference/algorithm_demo.mp4", "reference/probe_legend.png")
OUTPUT_FILES = CORE_FILES + REFERENCE_FILES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def validate_full_manifest(
    manifest: dict[str, Any],
    *,
    expected_count: int = EXPECTED_FULL_UNITS,
    algorithms: tuple[str, ...] = CLRS_30_ALGORITHMS,
) -> dict[str, Any]:
    if manifest.get("schema_version") != FULL_SELECTION_SCHEMA:
        raise ValueError("Full selection schema differs")
    expected_task = {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}
    if manifest.get("task") != expected_task:
        raise ValueError("Full selection task identity differs")
    if manifest.get("source") != {
        "dataset": SOURCE_DATASET,
        "revision": SOURCE_REVISION,
        "split": "train",
        "archive_sha256": SOURCE_ARCHIVE_SHA256,
    }:
        raise ValueError("Full selection source identity differs")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != expected_count:
        raise ValueError("Full selection sample count differs")
    if manifest.get("full_sample_count") != expected_count:
        raise ValueError("Full selection aggregate count differs")

    algorithm_rank = {algorithm: index for index, algorithm in enumerate(algorithms)}
    observed_order: list[tuple[int, int]] = []
    ids: set[str] = set()
    sources: set[str] = set()
    for position, row in enumerate(samples):
        if not isinstance(row, dict):
            raise ValueError(f"Full selection row is not an object: {position}")
        algorithm = row.get("algorithm")
        record_index = row.get("record_index")
        if algorithm not in algorithm_rank or not isinstance(record_index, int):
            raise ValueError(f"Full selection source identity is invalid: {position}")
        if row.get("selection_index") != position:
            raise ValueError("Full selection indices must be consecutive")
        sample_id = sample_id_for(algorithm, record_index)
        source_id = f"{algorithm}/train/{record_index}"
        if row.get("sample_id") != sample_id or row.get("source_sample_id") != source_id:
            raise ValueError(f"Full selection canonical identity differs: {position}")
        if sample_id in ids or source_id in sources:
            raise ValueError("Full selection contains duplicate identity")
        ids.add(sample_id)
        sources.add(source_id)
        length = row.get("trajectory_length")
        if not isinstance(length, int) or length < 4:
            raise ValueError(f"Full selection contains ineligible trajectory: {sample_id}")
        ratio = row.get("ratio_percent")
        if ratio not in (35, 50, 65):
            raise ValueError(f"Full selection cut ratio differs: {sample_id}")
        reference = row.get("reference_source_sample_id")
        if not isinstance(reference, str) or not reference.startswith(f"{algorithm}/train/"):
            raise ValueError(f"Full selection Reference algorithm differs: {sample_id}")
        if reference == source_id:
            raise ValueError(f"Full selection self-references: {sample_id}")
        observed_order.append((algorithm_rank[algorithm], record_index))
    if observed_order != sorted(observed_order):
        raise ValueError("Full selection is not in frozen algorithm-major order")
    return manifest


def load_full_manifest(path: Path) -> dict[str, Any]:
    return validate_full_manifest(json.loads(path.read_text(encoding="utf-8")))


def selected_range(
    manifest: dict[str, Any], start: int | None, end: int | None
) -> tuple[int, int, list[dict[str, Any]]]:
    samples = manifest["samples"]
    resolved_start = 0 if start is None else start
    resolved_end = len(samples) if end is None else end
    if not 0 <= resolved_start < resolved_end <= len(samples):
        raise ValueError("Full range must satisfy 0 <= start < end <= full_sample_count")
    return resolved_start, resolved_end, samples[resolved_start:resolved_end]


def expected_payload_relatives(sample_ids: Iterable[str]) -> set[str]:
    return {
        f"{sample_id}/{relative}"
        for sample_id in sample_ids
        for relative in OUTPUT_FILES
    }
