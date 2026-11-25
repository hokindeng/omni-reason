"""Frozen Task_289 candidate-manifest loading and selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import (
    EXPECTED_SEMANTIC_CANDIDATES,
    HF_REVISION,
    MISTAKE_COMMIT,
    OUTPUT_NUM_FRAMES,
    OUTPUT_VIDEO_FPS,
    SEMANTIC_BOUNDARY_CONTEXT_FRAMES,
    SEMANTIC_CORE_MAX_FRAMES,
    SEMANTIC_CORE_MIN_FRAMES,
    SEMANTIC_CORE_TARGET_FRAMES,
    SEMANTIC_NEUTRAL_MIN_FRAMES,
    SOURCE_FRAME_STEP,
    SOURCE_VIDEO_FPS,
    SOURCE_WINDOW_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from .semantic import (
    FixedSemanticWindowConfig,
    build_semantic_state_runs,
    plan_fixed_semantic_windows,
)

MANIFEST_SCHEMA = "task289-source-manifest/3"
EXPECTED_SOURCE_CANDIDATES = 630
SEMANTIC_CANDIDATE_SCHEMA = "task289-semantic-candidate-inventory/1"


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unexpected source manifest schema")
    if payload.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source manifest task identity mismatch")
    revisions = payload.get("source_revisions", {})
    if revisions.get("huggingface") != HF_REVISION or revisions.get("mistake_git") != MISTAKE_COMMIT:
        raise ValueError("source manifest revision mismatch")
    candidates = payload.get("candidates")
    processes = payload.get("processes")
    if payload.get("expected_candidate_count") != EXPECTED_SOURCE_CANDIDATES:
        raise ValueError("unexpected declared candidate count")
    if (
        not isinstance(candidates, list)
        or len(candidates) != EXPECTED_SOURCE_CANDIDATES
    ):
        raise ValueError("unexpected candidate count")
    if (
        not isinstance(processes, list)
        or len(processes) != EXPECTED_SOURCE_CANDIDATES // 2
    ):
        raise ValueError("unexpected eligible-process count")
    for process_index, process in enumerate(processes):
        if process.get("process_index") != process_index:
            raise ValueError("process index discontinuity")
        total = int(process.get("expected_num_frames", 0))
        coarse = process.get("coarse_segments", [])
        fine = process.get("fine_segments", [])
        mistake = process.get("mistake_segments", [])
        crop = process.get("crop", {})
        if crop.get("boundary_policy") != "official-coarse-and-mistake-union-v1":
            raise ValueError("unexpected assembly crop boundary policy")
        if total <= 0 or not coarse or not fine or not mistake:
            raise ValueError("process annotation inventory is incomplete")
        crop_start_30 = int(crop.get("source_start_frame_30", -1))
        crop_end_30 = int(crop.get("source_end_frame_30_exclusive", -1))
        crop_start_60 = int(crop.get("source_start_frame_60", -1))
        crop_end_60 = int(crop.get("source_end_frame_60_exclusive", -1))
        if (
            crop_start_60 != 2 * crop_start_30
            or crop_end_60 != 2 * crop_end_30
            or total != crop_end_60 - crop_start_60
        ):
            raise ValueError("assembly crop timebase or frame count mismatch")
        boundary_rows = coarse + mistake
        if crop_start_30 != min(int(row["start_frame_30"]) for row in boundary_rows):
            raise ValueError("assembly crop omits a leading coarse or mistake interval")
        if crop_end_30 != max(
            int(row["end_frame_30_exclusive"]) for row in boundary_rows
        ):
            raise ValueError("assembly crop omits a trailing coarse or mistake interval")
        for segment in coarse + fine + mistake:
            start = int(segment["output_start_frame_60"])
            end = int(segment["output_end_frame_60_exclusive"])
            if not 0 <= start < end <= total:
                raise ValueError("process interval lies outside the assembly crop")
    seen_ids: set[str] = set()
    for index, candidate in enumerate(candidates):
        if candidate.get("index") != index:
            raise ValueError("candidate index discontinuity")
        expected_sample = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        if candidate.get("sample_id") != expected_sample:
            raise ValueError("candidate sample ID mismatch")
        source_id = candidate.get("source_id")
        if not isinstance(source_id, str) or not source_id or source_id in seen_ids:
            raise ValueError("duplicate or invalid source ID")
        seen_ids.add(source_id)
        process_index = candidate.get("process_index")
        if not isinstance(process_index, int) or not 0 <= process_index < len(processes):
            raise ValueError("candidate process reference mismatch")
        process = processes[process_index]
        if candidate.get("sequence_id") != process.get("sequence_id"):
            raise ValueError("candidate/process sequence mismatch")
        if candidate.get("expected_num_frames") != process.get("expected_num_frames"):
            raise ValueError("candidate/process frame-count mismatch")
    expanded = expand_semantic_candidates(payload)
    expanded["source_manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    validate_semantic_contract(
        expanded,
        source_manifest_path=path,
        contract_path=path.with_name("semantic_window_contract_v1.json"),
    )
    return expanded


def semantic_window_config() -> FixedSemanticWindowConfig:
    config = FixedSemanticWindowConfig(
        core_target_frames=SEMANTIC_CORE_TARGET_FRAMES,
        core_min_frames=SEMANTIC_CORE_MIN_FRAMES,
        core_max_frames=SEMANTIC_CORE_MAX_FRAMES,
        neutral_min_frames=SEMANTIC_NEUTRAL_MIN_FRAMES,
        boundary_context_frames=SEMANTIC_BOUNDARY_CONTEXT_FRAMES,
        source_window_frames=SOURCE_WINDOW_FRAMES,
        source_frame_step=SOURCE_FRAME_STEP,
        output_frames=OUTPUT_NUM_FRAMES,
    )
    config.validate()
    return config


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def semantic_candidate_inventory_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "index": int(candidate["index"]),
            "sample_id": str(candidate["sample_id"]),
            "source_id": str(candidate["source_id"]),
            "parent_source_id": str(candidate["parent_source_id"]),
            "process_index": int(candidate["process_index"]),
            "sequence_id": str(candidate["sequence_id"]),
            "annotation_split": str(candidate["annotation_split"]),
            "view": candidate["view"],
            "window": candidate["window"],
        }
        for candidate in payload["candidates"]
    ]


def semantic_candidate_inventory_digest(payload: dict[str, Any]) -> str:
    record = {
        "schema": SEMANTIC_CANDIDATE_SCHEMA,
        "config": payload["semantic_window_config"],
        "candidates": semantic_candidate_inventory_rows(payload),
    }
    return hashlib.sha256(_canonical_json(record)).hexdigest()


def validate_semantic_contract(
    payload: dict[str, Any], *, source_manifest_path: Path, contract_path: Path
) -> None:
    if not contract_path.is_file():
        raise ValueError("semantic-window contract is missing")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("schema") != "task289-semantic-window-contract/1":
        raise ValueError("unexpected semantic-window contract schema")
    source_digest = hashlib.sha256(source_manifest_path.read_bytes()).hexdigest()
    if contract.get("source_manifest_sha256") != source_digest:
        raise ValueError("semantic-window contract source-manifest digest drift")
    if contract.get("expected_candidate_count") != len(payload["candidates"]):
        raise ValueError("semantic-window contract candidate count drift")
    if contract.get("semantic_candidate_inventory_sha256") != payload.get(
        "semantic_candidate_inventory_sha256"
    ):
        raise ValueError("semantic-window candidate inventory digest drift")
    sampling = contract.get("sampling", {})
    expected_sampling = {
        "source_fps": SOURCE_VIDEO_FPS,
        "output_fps": OUTPUT_VIDEO_FPS,
        "source_frame_step": SOURCE_FRAME_STEP,
        "source_window_frames": SOURCE_WINDOW_FRAMES,
        "output_frames": OUTPUT_NUM_FRAMES,
    }
    if any(sampling.get(key) != value for key, value in expected_sampling.items()):
        raise ValueError("semantic-window sampling contract drift")
    core = contract.get("semantic_core", {})
    expected_core = {
        "target_frames": SEMANTIC_CORE_TARGET_FRAMES,
        "minimum_frames": SEMANTIC_CORE_MIN_FRAMES,
        "maximum_frames": SEMANTIC_CORE_MAX_FRAMES,
        "neutral_minimum_frames": SEMANTIC_NEUTRAL_MIN_FRAMES,
        "boundary_context_frames_per_side": SEMANTIC_BOUNDARY_CONTEXT_FRAMES,
    }
    if any(core.get(key) != value for key, value in expected_core.items()):
        raise ValueError("semantic-window core contract drift")


def _window_risk_facts(window: dict[str, Any]) -> dict[str, Any]:
    facts = window["facts"]
    source_facts = facts["source_window"]
    state_runs = window["state_runs"]
    return {
        "mistake_types": list(facts["error_types"]),
        "has_mistake": bool(facts["contains_mistake"]),
        "has_correction": int(
            source_facts["source_label_frame_counts"].get("correction", 0)
        )
        > 0,
        "has_no_action": bool(facts["contains_neutral"]),
        "has_mistake_without_fine_action": any(
            run["status"] == "mistake" and not run["action_labels"]
            for run in state_runs
        ),
        "max_fine_concurrency": max(
            (len(run["action_labels"]) for run in state_runs), default=0
        ),
        "uses_forced_core_boundary": bool(window["uses_forced_core_boundary"]),
        "left_boundary_reason": str(window["left_boundary_reason"]),
        "right_boundary_reason": str(window["right_boundary_reason"]),
        "is_process_start": int(window["base_start_frame"]) == 0,
        "is_process_end": str(window["right_boundary_reason"]) == "process-end",
    }


def expand_semantic_candidates(source_payload: dict[str, Any]) -> dict[str, Any]:
    """Derive the complete fixed-window population from source manifest v3."""

    config = semantic_window_config()
    source_candidates = list(source_payload["candidates"])
    by_process: dict[int, list[dict[str, Any]]] = {}
    for candidate in source_candidates:
        by_process.setdefault(int(candidate["process_index"]), []).append(candidate)
    if any(
        len(items) != 2
        or [item["view"]["type"] for item in items] != ["static", "egocentric"]
        for _, items in sorted(by_process.items())
    ):
        raise ValueError("source manifest does not retain static-then-ego view pairs")

    semantic_candidates: list[dict[str, Any]] = []
    process_windows: list[list[dict[str, Any]]] = []
    for process_index, process in enumerate(source_payload["processes"]):
        total_frames = int(process["expected_num_frames"])
        state_runs = build_semantic_state_runs(
            process["fine_segments"], process["mistake_segments"], total_frames
        )
        windows = plan_fixed_semantic_windows(
            state_runs, total_frames=total_frames, config=config
        )
        process_windows.append(windows)
        parents = by_process[process_index]
        for window in windows:
            for parent in parents:
                index = len(semantic_candidates)
                source_id = (
                    f"{parent['source_id']}::window-"
                    f"{int(window['window_index']):05d}"
                )
                semantic_candidates.append(
                    {
                        "index": index,
                        "sample_id": f"{TASK_ID}_{TASK_NAME}_{index:09d}",
                        "source_id": source_id,
                        "parent_source_id": parent["source_id"],
                        "parent_candidate_index": int(parent["index"]),
                        "process_index": process_index,
                        "sequence_id": parent["sequence_id"],
                        "annotation_split": parent["annotation_split"],
                        "view": parent["view"],
                        "upstream": parent["upstream"],
                        "raw_clip_uri": parent["raw_clip_uri"],
                        "raw_expected_num_frames": int(
                            parent["expected_num_frames"]
                        ),
                        "window": window,
                        "risk_facts": _window_risk_facts(window),
                    }
                )
    if len(semantic_candidates) != EXPECTED_SEMANTIC_CANDIDATES:
        raise ValueError(
            "semantic candidate count drift: "
            f"{len(semantic_candidates)} != {EXPECTED_SEMANTIC_CANDIDATES}"
        )

    payload = dict(source_payload)
    payload["source_expected_candidate_count"] = EXPECTED_SOURCE_CANDIDATES
    payload["source_candidates"] = source_candidates
    payload["semantic_candidate_schema"] = SEMANTIC_CANDIDATE_SCHEMA
    payload["semantic_window_config"] = {
        **config.to_dict(),
        "source_fps": SOURCE_VIDEO_FPS,
        "output_fps": OUTPUT_VIDEO_FPS,
    }
    payload["process_windows"] = process_windows
    payload["expected_candidate_count"] = EXPECTED_SEMANTIC_CANDIDATES
    payload["candidates"] = semantic_candidates
    payload["semantic_candidate_inventory_sha256"] = (
        semantic_candidate_inventory_digest(payload)
    )
    return payload


def select_candidates(
    payload: dict[str, Any],
    *,
    num_samples: int | None = None,
    source_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    candidates = list(payload["candidates"])
    if num_samples is not None and source_ids:
        raise ValueError("num_samples and source_ids are mutually exclusive")
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        return candidates[:num_samples]
    if source_ids:
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("duplicate source_ids")
        by_id = {candidate["source_id"]: candidate for candidate in candidates}
        missing = sorted(set(source_ids) - set(by_id))
        if missing:
            raise ValueError(f"unknown source IDs: {missing}")
        requested = set(source_ids)
        return [candidate for candidate in candidates if candidate["source_id"] in requested]
    return candidates


def load_gate_b_selection(
    path: Path, payload: dict[str, Any]
) -> list[dict[str, Any]]:
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection.get("schema") != "task289-gate-b-selection/3":
        raise ValueError("unexpected Gate B selection schema")
    if selection.get("source_manifest") != "selected_manifest_v3.json":
        raise ValueError("unexpected Gate B source-manifest name")
    if selection.get("source_manifest_sha256") != payload.get(
        "source_manifest_sha256"
    ):
        raise ValueError("Gate B selection source-manifest digest drift")
    contract_name = selection.get("semantic_window_contract")
    if contract_name != "semantic_window_contract_v1.json":
        raise ValueError("unexpected Gate B semantic-window contract name")
    contract_path = path.with_name(contract_name)
    if (
        not contract_path.is_file()
        or selection.get("semantic_window_contract_sha256")
        != hashlib.sha256(contract_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Gate B semantic-window contract digest drift")
    if selection.get("semantic_candidate_inventory_sha256") != payload.get(
        "semantic_candidate_inventory_sha256"
    ):
        raise ValueError("Gate B selection candidate inventory drift")
    indices = selection.get("selected_indices")
    samples = selection.get("samples")
    if (
        not isinstance(indices, list)
        or len(indices) != 8
        or len(indices) != len(set(indices))
        or not isinstance(samples, list)
        or len(samples) != len(indices)
    ):
        raise ValueError("Gate B selection must contain eight unique samples")
    selected: list[dict[str, Any]] = []
    candidates = payload["candidates"]
    for index, record in zip(indices, samples, strict=True):
        if not isinstance(index, int) or not 0 <= index < len(candidates):
            raise ValueError("Gate B selection index lies outside the population")
        candidate = candidates[index]
        if record.get("index") != index:
            raise ValueError("Gate B selection record index drift")
        for key in ("sample_id", "source_id"):
            if record.get(key) != candidate[key]:
                raise ValueError(f"Gate B selection {key} drift")
        if not record.get("strata") or not record.get("selection_reason"):
            raise ValueError("Gate B selection lacks risk rationale")
        cues = record.get("viewing_cues")
        if not isinstance(cues, list) or not 1 <= len(cues) <= 3:
            raise ValueError("Gate B selection requires one to three viewing cues")
        selected.append(candidate)
    return selected
