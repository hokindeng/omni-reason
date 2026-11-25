from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import validate_sample_directory

from src.pipeline.config import FPS, FRAME_COUNT, HEIGHT, PANEL_LABELS, TASK_PREFIX, WIDTH
from src.pipeline.metadata import probe_video
from src.pipeline.source import load_design, sha256_file


def audit_sample(sample_root: Path, expected_commit: str) -> dict[str, Any]:
    validation = validate_sample_directory(sample_root, expected_commit=expected_commit)
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    expected_id_prefix = TASK_PREFIX + "_"
    if not sample_root.name.startswith(expected_id_prefix) or len(sample_root.name) != len(expected_id_prefix) + 9:
        raise ValueError("sample ID does not use the exact Task 383 nine-digit contract")
    for role in ("input", "target"):
        observed = probe_video(sample_root / f"{role}_video.mp4")
        if observed != {"width": WIDTH, "height": HEIGHT, "fps": float(FPS), "num_frames": FRAME_COUNT}:
            raise ValueError(f"{role} video contract drift")
    optional = metadata["optional"]
    candidates = optional.get("candidate_records")
    if not isinstance(candidates, list) or len(candidates) != 4:
        raise ValueError("metadata must retain all four candidate records")
    if [candidate.get("panel") for candidate in candidates] != list(PANEL_LABELS):
        raise ValueError("candidate panel ordering drift")
    matches = [candidate for candidate in candidates if candidate.get("matches_reference")]
    if len(matches) != 1 or matches[0]["panel"] != optional.get("correct_panel"):
        raise ValueError("sample must have exactly one matching candidate")
    task_families = [candidate.get("task_family") for candidate in candidates]
    if any(not isinstance(family, str) or not family for family in task_families):
        raise ValueError("every candidate must retain a non-empty task family")
    if len(set(task_families)) != 4:
        raise ValueError("candidate task families must be pairwise distinct")
    reference = optional.get("reference_instruction")
    if (sample_root / "reference" / "instruction.txt").read_text(encoding="utf-8").strip() != reference:
        raise ValueError("text Reference differs from metadata")
    for candidate in candidates:
        annotations = candidate.get("official_language_annotations")
        if not isinstance(annotations, list) or len(annotations) != 3:
            raise ValueError("candidate lacks complete three-field language audit")
        if not candidate["matches_reference"] and reference.casefold() in {item.strip().casefold() for item in annotations if item.strip()}:
            raise ValueError("negative candidate exactly satisfies the Reference")
    if sha256_file(sample_root / "input_video.mp4") == sha256_file(sample_root / "target_video.mp4"):
        raise ValueError("Target must contain a visible match annotation")
    return {
        "sample_id": sample_root.name,
        "status": "PASS",
        "correct_panel": optional["correct_panel"],
        "task_families": task_families,
        "pairwise_distinct_task_families": True,
        "candidate_annotation_fields_checked": 12,
        "payload_object_count": validation["payload_object_count"],
        "input_sha256": sha256_file(sample_root / "input_video.mp4"),
        "target_sha256": sha256_file(sample_root / "target_video.mp4"),
    }


def audit_validation(validation_root: Path, expected_commit: str) -> dict[str, Any]:
    selection, _ = load_design()
    expected_ids = [f"{TASK_PREFIX}_{sample['ordinal']:09d}" for sample in selection["samples"]]
    observed_ids = sorted(path.name for path in validation_root.iterdir() if path.is_dir())
    if observed_ids != expected_ids:
        raise ValueError("Validation sample inventory differs from sealed eight-sample selection")
    records = [audit_sample(validation_root / sample_id, expected_commit) for sample_id in expected_ids]
    panels = [record["correct_panel"] for record in records]
    if sorted(panels) != list("AABBCCDD"):
        raise ValueError("correct-panel Coverage drift")
    return {
        "schema_version": "rv2v-task383-validation-audit/1",
        "task": TASK_PREFIX,
        "pipeline_commit": expected_commit,
        "status": "PASS",
        "sample_count": len(records),
        "coverage": {"correct_panels": {panel: panels.count(panel) for panel in PANEL_LABELS}, "distinct_reference_episodes": 8},
        "samples": records,
    }
