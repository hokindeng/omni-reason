"""Deterministic candidate and Validation planning for Task 303.

The planner consumes source identity metadata and returns a deterministic
proposal. It never reads, creates, transforms, or publishes media.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TASK_ID = "Task_303"
TASK_NAME = (
    "industrial_egocentric_temporal_gap_repair_"
    "with_exocentric_video_reference"
)
PIPELINE_VERSION = "0.5.0-workflow-3.5.1-canonical-sample-id"
SOURCE_REVISION = "2a19221b22d4651250d69dff16902c7fb69eef28"
LICENSE = "CC BY-NC 4.0"
FPS = 30
FRAME_COUNT = 180
MASK_START_FRAME = 68
MASK_END_FRAME = 92
INPUT_CRF = 18
MIN_OUTSIDE_GAP_PSNR_DB = 45.0
BROWSER_VIDEO_PROFILES = frozenset({"Baseline", "Constrained Baseline", "Main", "High"})
MACHINE_POOL_SIZE = 24
FORMAL_VALIDATION_SIZE = 8


def read_manifest(path: Path) -> dict[str, Any]:
    """Load and validate the imported Start source record."""
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    source = manifest.get("source", {})
    if manifest.get("task_id") != TASK_ID:
        raise ValueError(f"expected {TASK_ID} source manifest")
    if source.get("repository_commit") != SOURCE_REVISION:
        raise ValueError("source revision does not match the frozen revision")
    if source.get("license") != LICENSE:
        raise ValueError(f"source licence must be recorded as {LICENSE}")
    if source.get("commercial_use_permitted") is not False:
        raise ValueError("commercial-use prohibition must be explicit")

    raw_roles = {item.get("role") for item in manifest.get("raw_files", [])}
    required_roles = {
        "target_video_source",
        "reference_video_source",
        "technical_smoke_ego_source_segment",
        "technical_smoke_exo_reference_segment",
    }
    missing = sorted(required_roles.difference(raw_roles))
    if missing:
        raise ValueError(f"missing required Start roles: {', '.join(missing)}")
    return manifest


def build_plan(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return the deterministic no-write task plan."""
    pair = manifest["pair"]
    raw_files = {item["role"]: item for item in manifest["raw_files"]}
    action = pair["official_action_text"]

    return {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "modality": "rv2v",
        "relationship": "edit",
        "stage": "gate-b",
        "status": "VALIDATION_IMPLEMENTED",
        "pipeline_version": PIPELINE_VERSION,
        "source": {
            "dataset": manifest["source"]["dataset"],
            "repository_commit": SOURCE_REVISION,
            "license": LICENSE,
            "source_pair_id": pair["source_pair_id"],
            "action_clip_id": pair["action_clip_id"],
            "source_window_seconds": [29.925, 35.925],
        },
        "frame_contract": {
            "fps": FPS,
            "frame_count": FRAME_COUNT,
            "mask_frames": [MASK_START_FRAME, MASK_END_FRAME],
            "mask_duration_seconds": (
                MASK_END_FRAME - MASK_START_FRAME
            ) / FPS,
        },
        "artifacts": {
            "input_video": "ego window with declared black-frame gap only",
            "reference_video": raw_files[
                "technical_smoke_exo_reference_segment"
            ]["path"],
            "target_video": raw_files[
                "technical_smoke_ego_source_segment"
            ]["path"],
        },
        "prompt": (
            "Using the synchronized third-person reference video, restore the "
            "missing interval in this first-person industrial procedure. "
            "Preserve the first-person viewpoint, hand-object interaction, "
            f"object state, and temporal order. Procedure: {action}."
        ),
        "gate_b_draft": {
            "machine_audited_candidate_pool": MACHINE_POOL_SIZE,
            "observed_distinct_source_pair_ids": 1,
            "formal_validation_selection": FORMAL_VALIDATION_SIZE,
            "state": "IMPLEMENTED_NOT_HUMAN_REVIEWED",
            "blocking_requirements": [
                "publish exact-head review assets and evidence over HTTPS",
                "open or identify the exact-head Draft PR",
                "assign an independent Human Evaluator",
            ],
            "coverage_limitation": (
                "All 24 candidate windows and all 8 formal samples come from "
                "one synchronized source pair (43)."
            ),
        },
    }
