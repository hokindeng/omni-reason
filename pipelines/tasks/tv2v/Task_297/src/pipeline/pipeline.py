"""Four-file Task 297 generation, resume validation, and no-overwrite."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .annotations import load_inventory
from .config import (
    ANNOTATION_COMMIT,
    DATASET,
    FPS,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
)
from .media import (
    load_endpoint_mask,
    load_hand_data,
    locate_video,
    render_sample,
    validate_media_pair,
)
from .models import Candidate, prompt_object_reference


EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _repository_commit(repository_root: Path, formal: bool) -> str:
    if formal:
        return resolve_clean_commit(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if len(commit) != 40:
        raise ValueError("repository HEAD is not a full commit")
    return commit


def prompt_for(candidate: Candidate) -> str:
    object_reference = prompt_object_reference(
        candidate.object_name,
        candidate.event_name,
    )
    return PROMPT_TEMPLATE.format(
        event_name=candidate.event_name,
        object_reference=object_reference,
    )


def _metadata(
    candidate: Candidate,
    commit: str,
    media: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    optional = {
        "event": {
            "priming_object_id": candidate.priming_object_id,
            "event_type": candidate.event_type,
            "event_name": candidate.event_name,
            "association_id": candidate.association_id,
            "object_name": candidate.object_name,
            "track_id": candidate.track_id,
            "primed_frame": candidate.primed_frame,
            "interaction_frame": candidate.interaction_frame,
            "prime_gap_seconds": candidate.prime_gap_seconds,
            "gaze_point_3d": list(candidate.gaze_point_3d),
        },
        "source_window": {
            "start_frame_inclusive": candidate.window_start_frame,
            "end_frame_inclusive": candidate.window_end_frame,
            "num_frames": candidate.num_frames,
            "source_video_num_frames": candidate.source_video_num_frames,
        },
        "hand_annotations": {
            "source": "publisher contours_preds COCO-RLE",
            "hand_frames_present": candidate.hand_frames_present,
            "left_hand_frames": candidate.left_hand_frames,
            "right_hand_frames": candidate.right_hand_frames,
            "any_hand_frames": candidate.any_hand_frames,
        },
        "endpoint_evidence": {
            "mask_id": candidate.endpoint_mask_id,
            "bbox": list(candidate.endpoint_bbox),
            "fixture": candidate.endpoint_fixture,
            "location_3d": list(candidate.endpoint_3d_location),
            "rendered_frame": candidate.interaction_frame,
            "dense_track_inferred": False,
        },
        "annotation_commit": ANNOTATION_COMMIT,
    }
    value: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": candidate.source_sample_id,
            "uri": candidate.source_video_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": int(media["input"]["width"]),
                "height": int(media["input"]["height"]),
                "fps": float(media["input"]["fps"]),
                "num_frames": int(media["input"]["num_frames"]),
            },
            "target": {
                "file": "target_video.mp4",
                "width": int(media["target"]["width"]),
                "height": int(media["target"]["height"]),
                "fps": float(media["target"]["fps"]),
                "num_frames": int(media["target"]["num_frames"]),
            },
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(
        value,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return value


def validate_packet(
    sample_dir: Path,
    *,
    candidate: Candidate,
    expected_commit: str,
) -> dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory is missing: {sample_dir}")
    names = {path.name for path in sample_dir.iterdir()}
    if names != EXPECTED_FILES:
        raise ValueError(f"sample has wrong file set: {sorted(names)}")
    for name in EXPECTED_FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"sample file is empty: {name}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if prompt != prompt_for(candidate):
        raise ValueError("existing Prompt does not match the candidate")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["source"]["sample_id"] != candidate.source_sample_id:
        raise ValueError("existing source identity does not match the candidate")
    media = validate_media_pair(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        candidate.num_frames,
    )
    for role in ("input", "target"):
        if metadata["media"][role] != {
            "file": f"{role}_video.mp4",
            **media[role],
        }:
            raise ValueError(f"existing {role} media disagrees with Metadata")
    return {"sample_id": candidate.sample_id, "status": "verified-existing"}


def _generate_one(
    *,
    candidate: Candidate,
    commit: str,
    video_root: Path,
    hand_zip: zipfile.ZipFile,
    endpoint_zip: zipfile.ZipFile,
    output_root: Path,
) -> dict[str, Any]:
    final_dir = output_root / candidate.sample_id
    if final_dir.exists():
        return validate_packet(
            final_dir,
            candidate=candidate,
            expected_commit=commit,
        )
    source_video = locate_video(video_root, candidate)
    hand_data = load_hand_data(hand_zip, candidate)
    endpoint_mask = load_endpoint_mask(endpoint_zip, candidate)
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=str(output_root))
    )
    try:
        render_sample(
            candidate=candidate,
            source_video=source_video,
            hand_data=hand_data,
            endpoint_mask=endpoint_mask,
            input_path=temp_dir / "input_video.mp4",
            target_path=temp_dir / "target_video.mp4",
        )
        prompt = prompt_for(candidate)
        (temp_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        media = validate_media_pair(
            temp_dir / "input_video.mp4",
            temp_dir / "target_video.mp4",
            candidate.num_frames,
        )
        metadata = _metadata(candidate, commit, media)
        (temp_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_packet(
            temp_dir,
            candidate=candidate,
            expected_commit=commit,
        )
        os.replace(temp_dir, final_dir)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return {"sample_id": candidate.sample_id, "status": "generated"}


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None,
    sample_indexes: list[int] | None,
) -> list[Candidate]:
    if num_samples is not None and sample_indexes:
        raise ValueError("use either num_samples or sample_indexes, not both")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        return candidates[:num_samples]
    if sample_indexes:
        if len(sample_indexes) != len(set(sample_indexes)):
            raise ValueError("sample indexes must be unique")
        if min(sample_indexes) < 0 or max(sample_indexes) >= len(candidates):
            raise ValueError("sample index is out of range")
        return [candidates[index] for index in sample_indexes]
    return candidates


def generate(
    *,
    repository_root: Path,
    candidate_inventory: Path,
    video_root: Path,
    hand_contours_zip: Path,
    endpoint_masks_zip: Path,
    output_root: Path,
    formal: bool,
    num_samples: int | None = None,
    sample_indexes: list[int] | None = None,
) -> dict[str, Any]:
    inventory, candidates = load_inventory(candidate_inventory)
    selected = select_candidates(
        candidates,
        num_samples=num_samples,
        sample_indexes=sample_indexes,
    )
    commit = _repository_commit(repository_root, formal)
    results: list[dict[str, Any]] = []
    with zipfile.ZipFile(hand_contours_zip) as hand_zip, zipfile.ZipFile(
        endpoint_masks_zip
    ) as endpoint_zip:
        for candidate in selected:
            results.append(
                _generate_one(
                    candidate=candidate,
                    commit=commit,
                    video_root=video_root,
                    hand_zip=hand_zip,
                    endpoint_zip=endpoint_zip,
                    output_root=output_root,
                )
            )
    return {
        "schema_version": "task297-generation-audit/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": commit,
        "formal": formal,
        "candidate_inventory_digest": inventory["inventory_digest"],
        "selected_count": len(selected),
        "generated_count": sum(item["status"] == "generated" for item in results),
        "verified_existing_count": sum(
            item["status"] == "verified-existing" for item in results
        ),
        "results": results,
        "status": "PASS",
    }
