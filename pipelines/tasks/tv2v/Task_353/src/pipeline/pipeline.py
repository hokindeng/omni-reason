"""Task_353 sample orchestration, resume checks, and Metadata 1.2 writing."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import PIPELINE_VERSION, PROMPT, TASK_ID, TASK_NAME, RenderConfig
from .media import decoded_frame_count, write_video
from .physion import Candidate, discover_candidates, load_trial
from .render import TriggerEvent, derive_trigger_events, render_target_frames


CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[5]


def task_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _event_payload(events: list[TriggerEvent]) -> list[dict[str, Any]]:
    return [
        {
            "object_id": event.object_id,
            "trigger_frame": event.frame_index,
            "rank": event.rank,
            "angle_degrees": round(event.angle_degrees, 6),
            "angular_speed_rad_s": round(event.angular_speed_rad_s, 6),
        }
        for event in events
    ]


def _metadata(
    *,
    candidate: Candidate,
    commit: str,
    input_media: dict[str, int | float],
    target_media: dict[str, int | float],
    chain_object_ids: list[int],
    events: list[TriggerEvent],
    config: RenderConfig,
) -> dict[str, Any]:
    triggered_ids = {event.object_id for event in events}
    optional = {
        "source_member_sha256": candidate.source_sha256,
        "source_index_in_split": candidate.index_in_split,
        "chain_id_policy": "probe-id_then_release-middle-layout_then_target-id",
        "chain_object_ids": chain_object_ids,
        "untriggered_object_ids": [
            object_id for object_id in chain_object_ids if object_id not in triggered_ids
        ],
        "trigger_events": _event_payload(events),
        "trigger_policy": {
            "orientation_change_degrees": config.tilt_threshold_degrees,
            "angular_speed_rad_s": config.angular_speed_threshold_rad_s,
            "persistence_frames": config.persistence_frames,
            "same_frame_policy": "shared-dense-rank",
        },
        "render_policy": {
            "highlight_frames": config.highlight_frames,
            "highlight_rgb": [255, 220, 0],
            "highlight_alpha": config.highlight_alpha,
            "number_persistence": "trigger-frame-through-end",
        },
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "Physion-Dominoes",
            "split": candidate.split,
            "sample_id": candidate.relative_path,
            "uri": candidate.source_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_media},
            "target": {"file": "target_video.mp4", **target_media},
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata, sample_id=candidate.sample_id, expected_commit=commit, require_1_2=True
    )
    return metadata


def validate_existing_sample(sample_dir: Path, expected_commit: str) -> bool:
    if not sample_dir.is_dir() or {item.name for item in sample_dir.iterdir()} != CANONICAL_FILES:
        return False
    if any((not item.is_file()) or item.stat().st_size <= 0 for item in sample_dir.iterdir()):
        return False
    try:
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=sample_dir.name,
            expected_commit=expected_commit,
            require_1_2=True,
        )
        if not (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip():
            return False
        for role in ("input", "target"):
            if decoded_frame_count(sample_dir / f"{role}_video.mp4") != metadata["media"][role][
                "num_frames"
            ]:
                return False
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False
    return True


def generate_candidate(
    candidate: Candidate, output_dir: Path, commit: str, config: RenderConfig
) -> str:
    destination = output_dir / candidate.sample_id
    if destination.exists():
        if validate_existing_sample(destination, commit):
            return "skipped-valid"
        raise ValueError(f"refusing to overwrite invalid existing sample: {destination}")
    trial = load_trial(candidate.path)
    events = derive_trigger_events(trial, config)
    target_frames = render_target_frames(trial, events, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}-", dir=output_dir))
    try:
        input_media = write_video(temporary / "input_video.mp4", trial.rgb_frames, config.fps)
        target_media = write_video(temporary / "target_video.mp4", target_frames, config.fps)
        if input_media != target_media:
            raise ValueError("Task_353 requires exact Input/Target media alignment")
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8", newline="\n")
        metadata = _metadata(
            candidate=candidate,
            commit=commit,
            input_media=input_media,
            target_media=target_media,
            chain_object_ids=trial.chain_object_ids,
            events=events,
            config=config,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        if {item.name for item in temporary.iterdir()} != CANONICAL_FILES:
            raise ValueError("temporary sample violates the four-file contract")
        if decoded_frame_count(temporary / "input_video.mp4") != len(trial.rgb_frames):
            raise ValueError("decoded input frame count mismatch")
        if decoded_frame_count(temporary / "target_video.mp4") != len(target_frames):
            raise ValueError("decoded target frame count mismatch")
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return "generated"


def run(
    *,
    raw_root: Path,
    output_dir: Path,
    splits: tuple[str, ...],
    num_samples: int | None,
    config: RenderConfig,
    source_inventory: Path | None = None,
) -> dict[str, Any]:
    if num_samples is not None and num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    commit = resolve_clean_commit(repository_root())
    candidates = discover_candidates(raw_root, splits, source_inventory)
    selected = candidates if num_samples is None else candidates[:num_samples]
    if not selected:
        raise ValueError("no HDF5 candidates found")
    results = {"generated": 0, "skipped-valid": 0, "excluded": 0}
    exclusions: list[dict[str, str]] = []
    for candidate in selected:
        try:
            outcome = generate_candidate(candidate, output_dir, commit, config)
            results[outcome] += 1
        except ValueError as error:
            results["excluded"] += 1
            exclusions.append({"source_id": candidate.relative_path, "reason": str(error)})
    return {
        "schema": "task-353-generation-summary/1",
        "task_id": TASK_ID,
        "pipeline_commit": commit,
        "source_inventory": str(source_inventory) if source_inventory is not None else None,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "results": results,
        "exclusions": exclusions,
    }
