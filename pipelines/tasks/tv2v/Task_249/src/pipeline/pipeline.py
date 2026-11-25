"""Task 249 four-file generation, validation, resume, and no-overwrite."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    MODALITY,
    OBSERVATION_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT_TEXT,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    display_category_name,
    display_ttc,
)
from .models import Candidate
from .source import load_candidates, select_candidates
from .video import (
    encode_video,
    load_cached_observation,
    render_target,
    verify_encoded_pair,
)


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _optional(candidate: Candidate, render_facts: dict[str, object]) -> dict[str, Any]:
    return {
        "annotation_uid": candidate.annotation_uid,
        "annotation_file": f"annotations/fho_sta_{candidate.split}.json",
        "video_uid": candidate.video_uid,
        "clip_uid": candidate.clip_uid,
        "annotation_frame": candidate.annotation_frame,
        "clip_frame": candidate.clip_frame,
        "observation_start_clip_frame": candidate.observation_start_clip_frame,
        "official_bbox_xyxy": list(candidate.obj.box_xyxy),
        "rendered_bbox_xyxy": render_facts["rendered_bbox_xyxy"],
        "noun_category_id": candidate.obj.noun_category_id,
        "noun_name": candidate.obj.noun_name,
        "display_noun_name": display_category_name(candidate.obj.noun_name),
        "verb_category_id": candidate.obj.verb_category_id,
        "verb_name": candidate.obj.verb_name,
        "display_verb_name": display_category_name(candidate.obj.verb_name),
        "time_to_contact_seconds": candidate.obj.time_to_contact,
        "display_time_to_contact_text": display_ttc(
            candidate.obj.time_to_contact
        ),
        "banner_text": render_facts["banner_text"],
        "banner_lines": render_facts["banner_lines"],
        "banner_start_frame_index": render_facts["banner_start_frame_index"],
        "banner_height_pixels": render_facts["banner_height"],
        "banner_placement": render_facts["banner_placement"],
        "banner_y_start": render_facts["banner_y_start"],
        "banner_y_end_exclusive": render_facts["banner_y_end_exclusive"],
        "banner_text_scale": render_facts["text_scale"],
        "box_thickness_pixels": render_facts["box_thickness"],
        "gt_scope": "official discrete STA annotation frame only",
    }


def _metadata(
    candidate: Candidate,
    *,
    commit: str,
    width: int,
    height: int,
    render_facts: dict[str, object],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": MODALITY,
        },
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": candidate.annotation_uid,
            "uri": candidate.source_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": width,
                "height": height,
                "fps": float(PRESENTATION_FPS),
                "num_frames": OBSERVATION_FRAMES,
            },
            "target": {
                "file": "target_video.mp4",
                "width": width,
                "height": height,
                "fps": float(PRESENTATION_FPS),
                "num_frames": OBSERVATION_FRAMES,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": _optional(candidate, render_facts),
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def validate_sample(
    sample_directory: str | Path,
    *,
    candidate: Candidate,
    commit: str,
    frame_cache: str | Path,
) -> dict[str, Any]:
    sample = Path(sample_directory)
    if not sample.is_dir():
        raise ValueError(f"sample directory does not exist: {sample}")
    names = {item.name for item in sample.iterdir()}
    if names != CANONICAL_FILES:
        raise ValueError(
            f"sample must contain exactly four canonical files: {sample}: {sorted(names)}"
        )
    for name in CANONICAL_FILES:
        path = sample / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"sample file is missing or empty: {path}")
    if (sample / "prompt.txt").read_bytes() != PROMPT_TEXT.encode("utf-8"):
        raise ValueError(f"Prompt bytes differ from the frozen task Prompt: {sample}")

    source_frames = load_cached_observation(frame_cache, candidate)
    expected_targets, change_masks, render_facts = render_target(
        source_frames, candidate
    )
    input_facts, target_facts, pair_audit = verify_encoded_pair(
        sample / "input_video.mp4",
        sample / "target_video.mp4",
        change_masks,
        expected_source_frames=source_frames,
        expected_target_frames=expected_targets,
    )
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    expected_metadata = _metadata(
        candidate,
        commit=commit,
        width=input_facts.width,
        height=input_facts.height,
        render_facts=render_facts,
    )
    if metadata != expected_metadata:
        raise ValueError(
            f"metadata does not match official annotation/render facts: {sample}"
        )
    if (
        input_facts.width != target_facts.width
        or input_facts.height != target_facts.height
        or input_facts.fps != target_facts.fps
        or input_facts.num_frames != target_facts.num_frames
    ):
        raise ValueError(f"Input and Target media identity differs: {sample}")
    return {
        "sample_id": candidate.sample_id,
        "input_bytes": input_facts.bytes,
        "input_sha256": input_facts.sha256,
        "target_bytes": target_facts.bytes,
        "target_sha256": target_facts.sha256,
        "prompt_bytes": len(PROMPT_TEXT.encode("utf-8")),
        "metadata_bytes": (sample / "metadata.json").stat().st_size,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "pair_audit": pair_audit,
    }


def generate_sample(
    candidate: Candidate,
    *,
    frame_cache: str | Path,
    output_root: str | Path,
    commit: str,
) -> tuple[str, dict[str, Any]]:
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    final = output / candidate.sample_id
    if final.exists():
        return "skipped", validate_sample(
            final,
            candidate=candidate,
            commit=commit,
            frame_cache=frame_cache,
        )

    lock = output / f".{candidate.sample_id}.lock"
    lock_descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(lock_descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(lock_descriptor)
    finally:
        os.close(lock_descriptor)
    try:
        if final.exists():
            raise FileExistsError(f"sample appeared after lock acquisition: {final}")
        source_frames = load_cached_observation(frame_cache, candidate)
        target_frames, change_masks, render_facts = render_target(
            source_frames, candidate
        )
        with tempfile.TemporaryDirectory(
            prefix=f".{candidate.sample_id}.", dir=output
        ) as temp:
            temporary = Path(temp) / candidate.sample_id
            temporary.mkdir()
            encode_video(source_frames, temporary / "input_video.mp4")
            encode_video(target_frames, temporary / "target_video.mp4")
            input_facts, _, _ = verify_encoded_pair(
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
                change_masks,
                expected_source_frames=source_frames,
                expected_target_frames=target_frames,
            )
            (temporary / "prompt.txt").write_bytes(PROMPT_TEXT.encode("utf-8"))
            metadata = _metadata(
                candidate,
                commit=commit,
                width=input_facts.width,
                height=input_facts.height,
                render_facts=render_facts,
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            audit = validate_sample(
                temporary,
                candidate=candidate,
                commit=commit,
                frame_cache=frame_cache,
            )
            if final.exists():
                raise FileExistsError(
                    f"refusing to overwrite concurrent sample: {final}"
                )
            os.rename(temporary, final)
        return "generated", audit
    finally:
        lock.unlink(missing_ok=True)


def generate_dataset(
    *,
    ego4d_root: str | Path,
    frame_cache: str | Path,
    output_root: str | Path,
    commit: str,
    num_samples: int | None = None,
    candidate_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    candidates, candidate_audit = load_candidates(ego4d_root)
    selected = select_candidates(
        candidates,
        num_samples=num_samples,
        candidate_indices=candidate_indices,
    )

    generated = 0
    skipped = 0
    samples: list[dict[str, Any]] = []
    for candidate in selected:
        disposition, audit = generate_sample(
            candidate,
            frame_cache=frame_cache,
            output_root=output_root,
            commit=commit,
        )
        generated += int(disposition == "generated")
        skipped += int(disposition == "skipped")
        samples.append(audit)
    return {
        "schema": "task249-generation-audit/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_name": PIPELINE_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": commit,
        "candidate_inventory": candidate_audit,
        "selected_candidate_count": len(selected),
        "selected_candidate_indices": [item.sample_index for item in selected],
        "generated_sample_count": generated,
        "skipped_sample_count": skipped,
        "sample_object_count": len(selected) * 4,
        "samples": samples,
    }
