from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterable

import boto3

from core import compute_sample_fingerprint, validate_metadata

from .annotations import PROMPT_POLICY, load_annotations
from .config import (
    DATASET_NAME,
    PIPELINE_VERSION,
    RAW_BUCKET,
    REGION,
    TASK_ID,
    TASK_NAME,
)
from .inventory import load_candidate_inventory
from .models import Candidate, MediaProbe, Split
from .prompting import build_prompt
from .source import download_cached, load_manifest, resolve_candidate, sample_id
from .timing import derive_split, detect_motion_onset
from .video import full_decode, probe_video, split_video, unique_frame_hashes


def _media_record(path: Path, probe: MediaProbe) -> dict[str, Any]:
    return {
        "file": path.name,
        "width": probe.width,
        "height": probe.height,
        "fps": probe.fps,
        "num_frames": probe.num_frames,
    }


def _metadata(candidate: Candidate, annotation: dict[str, Any], sid: str,
              prompt: str, split: Split,
              input_probe: MediaProbe, target_probe: MediaProbe,
              pipeline_commit: str) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sid,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET_NAME,
            "split": "success",
            "sample_id": f"{candidate.source_uuid}:{candidate.camera_role}",
            "uri": (
                f"s3://{RAW_BUCKET}/{candidate.video_key}"
                f"?versionId={candidate.raw_objects['video']['version_id']}"
                f"#camera={candidate.camera_role}"
            ),
        },
        "media": {
            "input": _media_record(Path("input_video.mp4"), input_probe),
            "target": _media_record(Path("target_video.mp4"), target_probe),
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "source_task": candidate.source_task,
            "prompt": prompt,
            "prompt_policy": PROMPT_POLICY,
            "video_annotation": {
                "record_digest": annotation["annotation_record_digest"],
                "action_steps": annotation["action_steps"],
                "quality": annotation["quality"],
                "video_frame_count": annotation["video_frame_count"],
                "frame_evidence": annotation["frame_evidence"],
            },
            "camera_role": candidate.camera_role,
            "source_episode": {
                "uuid": candidate.source_uuid,
                "lab": candidate.lab,
                "manifest_index": candidate.manifest_index,
            },
            "source_window": {
                "trajectory_length": split.trajectory_length,
                "motion_onset_index": split.motion_onset_index,
                "input_start_frame": 0,
                "input_end_frame_exclusive": split.split_frame,
                "target_start_frame": split.split_frame,
                "target_end_frame_exclusive": split.split_frame + split.target_frames,
            },
            "raw_objects": candidate.raw_objects,
        },
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(value, sample_id=sid, expected_commit=pipeline_commit, require_1_2=True)
    return value


def _existing_matches(path: Path, expected_fingerprint: str,
                      expected_commit: str) -> bool:
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        return False
    existing = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_metadata(existing, sample_id=path.name, expected_commit=expected_commit,
                      require_1_2=True)
    if existing.get("identity", {}).get("sample_fingerprint") != expected_fingerprint:
        raise ValueError(f"refusing identity-changing overwrite: {path.name}")
    required = {"input_video.mp4", "prompt.txt", "target_video.mp4", "metadata.json"}
    return required.issubset({item.name for item in path.iterdir() if item.is_file()})


def _generate_one(s3: Any, candidate: Candidate, annotation: dict[str, Any],
                  output_root: Path,
                  cache_root: Path, pipeline_commit: str) -> dict[str, Any]:
    sid = sample_id(candidate)
    trajectory_path = download_cached(
        s3, candidate.trajectory_key, candidate.raw_objects["trajectory"]["version_id"], cache_root
    )
    video_path = download_cached(
        s3, candidate.video_key, candidate.raw_objects["video"]["version_id"], cache_root
    )
    if trajectory_path.stat().st_size != candidate.raw_objects["trajectory"]["bytes"]:
        raise ValueError("cached_trajectory_size_mismatch")
    if video_path.stat().st_size != candidate.raw_objects["video"]["bytes"]:
        raise ValueError("cached_video_size_mismatch")
    source_probe = probe_video(video_path)
    trajectory_length, onset = detect_motion_onset(trajectory_path)
    split = derive_split(trajectory_length, onset, source_probe)
    if annotation["video_version_id"] != candidate.raw_objects["video"]["version_id"]:
        raise ValueError("video_annotation_version_mismatch")
    prompt = build_prompt(annotation["action_steps"])

    staging = output_root / f".{sid}.tmp"
    final = output_root / sid
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        input_path = staging / "input_video.mp4"
        target_path = staging / "target_video.mp4"
        split_video(video_path, split.split_frame, source_probe.num_frames, source_probe.fps,
                    input_path, target_path)
        full_decode(input_path)
        full_decode(target_path)
        if unique_frame_hashes(input_path) < 2:
            raise ValueError("input_effectively_frozen")
        if unique_frame_hashes(target_path) < 3:
            raise ValueError("target_effectively_frozen")
        input_probe = probe_video(input_path)
        target_probe = probe_video(target_path)
        if input_probe.num_frames != split.input_frames:
            raise ValueError("input_frame_count_mismatch")
        if target_probe.num_frames != split.target_frames:
            raise ValueError("target_frame_count_mismatch")
        metadata = _metadata(candidate, annotation, sid, prompt, split, input_probe,
                             target_probe, pipeline_commit)
        (staging / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if final.exists():
            if _existing_matches(final, metadata["identity"]["sample_fingerprint"],
                                 pipeline_commit):
                shutil.rmtree(staging)
                return {"ordinal": candidate.ordinal, "sample_id": sid, "status": "resume-skip"}
            raise ValueError(f"incomplete existing sample refuses overwrite: {sid}")
        staging.replace(final)
        return {
            "ordinal": candidate.ordinal,
            "sample_id": sid,
            "status": "generated",
            "lab": candidate.lab,
            "camera_role": candidate.camera_role,
            "prompt": prompt,
            "input_frames": split.input_frames,
            "target_frames": split.target_frames,
            "fps": source_probe.fps,
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def generate(ordinals: Iterable[int], output_root: Path, cache_root: Path,
             pipeline_commit: str, annotation_manifest: Path,
             *, candidate_inventory: Path | None = None,
             s3: Any | None = None) -> dict[str, Any]:
    selected = list(ordinals)
    if not selected:
        raise ValueError("generation requires explicit candidate ordinals")
    if len(selected) != len(set(selected)) or any(value < 0 for value in selected):
        raise ValueError("candidate ordinals must be unique nonnegative integers")
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    client = s3 or boto3.client("s3", region_name=REGION)
    inventory = (
        load_candidate_inventory(candidate_inventory)
        if candidate_inventory is not None
        else None
    )
    manifest = load_manifest(client) if inventory is None else None
    annotations = load_annotations(annotation_manifest)
    results = []
    failures = []
    for ordinal in selected:
        try:
            if inventory is None:
                candidate = resolve_candidate(client, manifest, ordinal)
            else:
                candidate = inventory.get(ordinal)
                if candidate is None:
                    raise ValueError("candidate_missing_from_frozen_inventory")
            key = (candidate.source_uuid, candidate.camera_role)
            if key not in annotations:
                raise ValueError("accepted_video_annotation_missing")
            results.append(_generate_one(
                client, candidate, annotations[key], output_root, cache_root,
                pipeline_commit,
            ))
        except Exception as error:
            failures.append({"ordinal": ordinal, "error": type(error).__name__,
                             "detail": str(error)})
    report = {
        "schema": "task298-generation-report/1",
        "pipeline_commit": pipeline_commit,
        "requested_ordinals": selected,
        "generated_or_resumed": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    return report
