"""Build canonical five-part Task 301 RV2V samples."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)
from src.config import (
    DATASET_NAME,
    DATASET_USE_BOUNDARY,
    FPS,
    INPUT_TO_REFERENCE_SCALE,
    INPUT_TO_TARGET_SCALE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_PATH,
    RAW_PREFIX,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_NAME,
)
from src.media import encode_frames, probe_video
from src.source import Candidate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_inventory(candidate: Candidate) -> dict[str, Any]:
    roles = {
        "input": candidate.input_frames,
        "reference": candidate.reference_frames,
        "target": candidate.target_frames,
    }
    inventories: dict[str, list[dict[str, Any]]] = {}
    for role, paths in roles.items():
        inventories[role] = [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in paths
        ]
    canonical = json.dumps(
        inventories, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "roles": inventories,
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _media_record(path: Path, role: str) -> dict[str, Any]:
    return {"file": f"{role}_video.mp4", **probe_video(path)}


def _sample_id(candidate: Candidate) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate.ordinal:09d}"


def _validate_generation_identity(
    *, pipeline_commit: str, source_archive_sha256: str, source_uri: str
) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", pipeline_commit):
        raise ValueError("pipeline_commit must be a full lowercase Git commit")
    if source_archive_sha256 != SOURCE_ARCHIVE_SHA256:
        raise ValueError("source_archive_sha256 does not match the sealed release")
    if not source_uri.startswith(RAW_PREFIX):
        raise ValueError("source_uri must be under the admitted Task 301 Raw prefix")


def verify_existing_sample(
    *,
    candidate: Candidate,
    output_root: Path,
    pipeline_commit: str,
    source_archive_sha256: str,
    source_uri: str,
) -> Path:
    """Verify an existing sample exactly; never repair or overwrite it."""
    _validate_generation_identity(
        pipeline_commit=pipeline_commit,
        source_archive_sha256=source_archive_sha256,
        source_uri=source_uri,
    )
    sample_id = _sample_id(candidate)
    sample = output_root / sample_id
    validate_sample_directory(sample, expected_commit=pipeline_commit)
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    expected_source = {
        "dataset": f"{DATASET_NAME}@sha256:{source_archive_sha256}",
        "split": candidate.split,
        "sample_id": candidate.source_sample_id,
        "uri": source_uri,
    }
    if metadata.get("source") != expected_source:
        raise ValueError(f"existing sample source identity drift: {sample_id}")
    optional = metadata.get("optional", {})
    if optional.get("source_archive_sha256") != source_archive_sha256:
        raise ValueError(f"existing sample archive identity drift: {sample_id}")
    if optional.get("source_frame_inventory") != _source_inventory(candidate):
        raise ValueError(f"existing sample source payload drift: {sample_id}")
    expected_encoded = optional.get("encoded_media_sha256")
    observed_encoded = {
        "input_video.mp4": sha256_file(sample / "input_video.mp4"),
        "target_video.mp4": sha256_file(sample / "target_video.mp4"),
        REFERENCE_PATH: sha256_file(sample / REFERENCE_PATH),
    }
    if expected_encoded != observed_encoded:
        raise ValueError(f"existing sample encoded payload drift: {sample_id}")

    return sample


def build_sample(
    *,
    candidate: Candidate,
    output_root: Path,
    pipeline_commit: str,
    source_archive_sha256: str,
    source_uri: str,
) -> Path:
    _validate_generation_identity(
        pipeline_commit=pipeline_commit,
        source_archive_sha256=source_archive_sha256,
        source_uri=source_uri,
    )
    sample_id = _sample_id(candidate)
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / sample_id
    temporary = output_root / f".{sample_id}.tmp"
    if final.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite sample state: {sample_id}")
    published = False
    temporary.mkdir()
    try:
        reference_root = temporary / "reference"
        reference_root.mkdir()
        input_video = temporary / "input_video.mp4"
        target_video = temporary / "target_video.mp4"
        reference_video = temporary / REFERENCE_PATH
        encode_frames(list(candidate.input_frames), input_video, FPS)
        encode_frames(list(candidate.target_frames), target_video, FPS)
        encode_frames(list(candidate.reference_frames), reference_video, FPS)

        input_media = _media_record(input_video, "input")
        target_media = _media_record(target_video, "target")
        reference_media = probe_video(reference_video)
        expected_temporal = {
            "fps": float(FPS),
            "num_frames": len(candidate.input_frames),
        }
        for role, media in (
            ("input", input_media),
            ("target", target_media),
            ("reference", reference_media),
        ):
            observed = {key: media[key] for key in expected_temporal}
            if observed != expected_temporal:
                raise ValueError(f"{role} temporal contract drift: {observed}")

        expected_spatial = {
            "reference": (
                input_media["width"] * INPUT_TO_REFERENCE_SCALE,
                input_media["height"] * INPUT_TO_REFERENCE_SCALE,
            ),
            "target": (
                input_media["width"] * INPUT_TO_TARGET_SCALE,
                input_media["height"] * INPUT_TO_TARGET_SCALE,
            ),
        }
        for role, media in (("reference", reference_media), ("target", target_media)):
            observed = (media["width"], media["height"])
            if observed != expected_spatial[role]:
                raise ValueError(f"{role} spatial contract drift: {observed}")

        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        reference_asset = {
            "path": REFERENCE_PATH,
            "mime_type": "video/mp4",
            "bytes": reference_video.stat().st_size,
            "sha256": sha256_file(reference_video),
            "properties": reference_media,
        }
        source_inventory = _source_inventory(candidate)
        metadata: dict[str, Any] = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
            "source": {
                "dataset": f"{DATASET_NAME}@sha256:{source_archive_sha256}",
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": source_uri,
            },
            "media": {"input": input_media, "target": target_media},
            "reference": {"directory": "reference", "assets": [reference_asset]},
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": pipeline_commit,
            },
            "optional": {
                "task_semantics": (
                    "paired_4x_ultra_wide_video_super_resolution_with_"
                    "synchronized_wide_angle_reference"
                ),
                "target_generation": "source_paired_no_model_inference",
                "dataset_use_boundary": DATASET_USE_BOUNDARY,
                "source_archive_sha256": source_archive_sha256,
                "source_trees": {
                    "input": f"{candidate.split}/LRx4/UW/{candidate.sequence}",
                    "reference": f"{candidate.split}/LRx2/W/{candidate.sequence}",
                    "target": f"{candidate.split}/HR/UW/{candidate.sequence}",
                },
                "source_frame_start": candidate.frame_start,
                "source_frame_end_exclusive": candidate.frame_end_exclusive,
                "source_frame_inventory": source_inventory,
                "encoded_media_sha256": {
                    "input_video.mp4": sha256_file(input_video),
                    "target_video.mp4": sha256_file(target_video),
                    REFERENCE_PATH: sha256_file(reference_video),
                },
                "reference_semantics": {
                    REFERENCE_PATH: {
                        "role": "synchronized_wide_angle_reference_video",
                        "same_frame_indices_as_input_and_target": True,
                    }
                },
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(
            metadata, sample_id=sample_id, expected_commit=pipeline_commit
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(final)
        published = True
        validate_sample_directory(final, expected_commit=pipeline_commit)
        return final
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        if published and final.exists():
            shutil.rmtree(final)
        raise
