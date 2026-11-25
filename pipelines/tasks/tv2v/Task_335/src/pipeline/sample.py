from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    FRAMES_PER_SCENE,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEXT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
    repository_for_scene_number,
)
from .exposure import (
    ExposurePair,
    NormalizationBounds,
    appearance_metrics,
    render_exposure_pair,
)
from .media import (
    decode_video,
    media_qc,
    probe_video,
    resize_frames,
    sha256_file,
    write_video,
)
from .selection import parse_scene_name
from .source import load_scene


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _source_uri(scene_name: str) -> str:
    scene_number, _ = parse_scene_name(scene_name)
    repository = repository_for_scene_number(scene_number)
    return f"{RAW_PREFIX}/{repository.key}/{repository.revision}/{scene_name}/"


def metadata_record(
    *,
    scene_name: str,
    ordinal: int,
    stratum: str,
    pipeline_commit: str,
    raw_records: list[dict[str, object]],
    pair: ExposurePair,
    input_probe: dict[str, Any],
    target_probe: dict[str, Any],
) -> dict[str, Any]:
    scene_number, observed_stratum = parse_scene_name(scene_name)
    if observed_stratum != stratum:
        raise ValueError("declared stratum differs from canonical scene name")
    repository = repository_for_scene_number(scene_number)
    optional = {
        "candidate_ordinal": ordinal,
        "motion_stratum": stratum,
        "source_repository": repository.key,
        "source_revision": repository.revision,
        "source_frame_sha256": [str(record["sha256"]) for record in raw_records],
        "normalization_bounds": {
            "low": pair.bounds.low,
            "high": pair.bounds.high,
        },
    }
    record: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": canonical_sample_id(ordinal),
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "S2R-HDR",
            "split": "all",
            "sample_id": scene_name,
            "uri": _source_uri(scene_name),
        },
        "media": {
            "input": input_probe,
            "target": target_probe,
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    record["identity"]["sample_fingerprint"] = compute_sample_fingerprint(record)
    return record


def validate_sample_directory(
    directory: Path,
    *,
    expected_commit: str,
    expected_scene: str | None = None,
    expected_ordinal: int | None = None,
) -> dict[str, Any]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("sample path must be a real directory")
    observed = {item.name for item in directory.iterdir()}
    if observed != CANONICAL_FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(observed)}")
    for filename in CANONICAL_FILES:
        path = directory / filename
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"canonical file is invalid: {filename}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("Task 335 identity mismatch")
    if metadata["pipeline"]["name"] != PIPELINE_NAME:
        raise ValueError("pipeline name mismatch")
    if metadata["pipeline"]["version"] != PIPELINE_VERSION:
        raise ValueError("pipeline version mismatch")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT_TEXT + "\n":
        raise ValueError("Prompt bytes drift")
    optional = metadata["optional"]
    ordinal = int(optional["candidate_ordinal"])
    if expected_ordinal is not None and ordinal != expected_ordinal:
        raise ValueError("candidate ordinal mismatch")
    if directory.name != canonical_sample_id(ordinal):
        raise ValueError("sample directory does not match candidate ordinal")
    scene_name = str(metadata["source"]["sample_id"])
    if expected_scene is not None and scene_name != expected_scene:
        raise ValueError("source scene mismatch")
    _, stratum = parse_scene_name(scene_name)
    if optional["motion_stratum"] != stratum:
        raise ValueError("motion stratum mismatch")
    if metadata["source"]["uri"] != _source_uri(scene_name):
        raise ValueError("Raw source URI mismatch")
    probes = {
        role: probe_video(directory / f"{role}_video.mp4")
        for role in ("input", "target")
    }
    for role, probe in probes.items():
        if probe != metadata["media"][role]:
            raise ValueError(f"{role} media metadata mismatch")
        expected_probe = {
            "file": f"{role}_video.mp4",
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": OUTPUT_FPS,
            "num_frames": FRAMES_PER_SCENE,
        }
        if probe != expected_probe:
            raise ValueError(f"{role} media contract mismatch")
    decoded_pair = ExposurePair(
        input_frames=decode_video(directory / "input_video.mp4"),
        target_frames=decode_video(directory / "target_video.mp4"),
        bounds=NormalizationBounds(low=0.0, high=1.0),
    )
    metrics = appearance_metrics(decoded_pair)
    return {
        "schema": "task335-four-file-validation/2",
        "sample_id": directory.name,
        "core_object_count": 4,
        "payload_object_count": 4,
        "appearance_metrics": metrics,
        "appearance_evaluation": "HUMAN_REVIEW_REQUIRED",
        "valid": True,
    }


def _expected_hashes(expected_roles: dict[str, np.ndarray]) -> dict[str, str]:
    with tempfile.TemporaryDirectory(prefix="task335-expected-") as temporary_name:
        root = Path(temporary_name)
        result: dict[str, str] = {}
        for role, frames in expected_roles.items():
            path = root / f"{role}_video.mp4"
            write_video(frames, path)
            result[role] = sha256_file(path)
        return result


def build_sample(
    *,
    scene_directory: Path,
    output_root: Path,
    ordinal: int,
    stratum: str,
    pipeline_commit: str,
) -> dict[str, Any]:
    if len(pipeline_commit) != 40 or any(
        character not in "0123456789abcdef" for character in pipeline_commit
    ):
        raise ValueError("pipeline commit must be a full lowercase Git SHA")
    sample_id = canonical_sample_id(ordinal)
    final_root = output_root / sample_id
    frames, raw_records = load_scene(scene_directory)
    pair = render_exposure_pair(frames)
    expected_roles = {
        "input": resize_frames(pair.input_frames),
        "target": resize_frames(pair.target_frames),
    }
    source_metrics = appearance_metrics(
        ExposurePair(
            input_frames=expected_roles["input"],
            target_frames=expected_roles["target"],
            bounds=pair.bounds,
        )
    )
    if final_root.exists():
        validation = validate_sample_directory(
            final_root,
            expected_commit=pipeline_commit,
            expected_scene=scene_directory.name,
            expected_ordinal=ordinal,
        )
        expected_hashes = _expected_hashes(expected_roles)
        observed_hashes = {
            role: sha256_file(final_root / f"{role}_video.mp4")
            for role in ("input", "target")
        }
        if observed_hashes != expected_hashes:
            raise ValueError("existing sample media differs from deterministic recipe")
        metadata = json.loads((final_root / "metadata.json").read_text(encoding="utf-8"))
        return {
            "sample_id": sample_id,
            "scene": scene_directory.name,
            "stratum": stratum,
            "status": "skipped-valid",
            "metadata": metadata,
            "validation": validation,
            "media": {
                role: {
                    "sha256": observed_hashes[role],
                    "bytes": (final_root / f"{role}_video.mp4").stat().st_size,
                }
                for role in ("input", "target")
            },
            "appearance_metrics": source_metrics,
            "appearance_evaluation": "HUMAN_REVIEW_REQUIRED",
        }
    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=output_root))
    temporary = temporary_parent / sample_id
    temporary.mkdir()
    try:
        paths = {
            role: temporary / f"{role}_video.mp4"
            for role in ("input", "target")
        }
        for role in ("input", "target"):
            write_video(expected_roles[role], paths[role])
        probes = {role: probe_video(path) for role, path in paths.items()}
        qc = {
            role: media_qc(paths[role], expected_roles[role])
            for role in ("input", "target")
        }
        metadata = metadata_record(
            scene_name=scene_directory.name,
            ordinal=ordinal,
            stratum=stratum,
            pipeline_commit=pipeline_commit,
            raw_records=raw_records,
            pair=pair,
            input_probe=probes["input"],
            target_probe=probes["target"],
        )
        (temporary / "prompt.txt").write_text(PROMPT_TEXT + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validation = validate_sample_directory(
            temporary,
            expected_commit=pipeline_commit,
            expected_scene=scene_directory.name,
            expected_ordinal=ordinal,
        )
        os.replace(temporary, final_root)
        return {
            "sample_id": sample_id,
            "scene": scene_directory.name,
            "stratum": stratum,
            "status": "written",
            "metadata": metadata,
            "validation": validation,
            "media": qc,
            "appearance_metrics": source_metrics,
            "appearance_evaluation": "HUMAN_REVIEW_REQUIRED",
        }
    finally:
        if temporary_parent.exists():
            shutil.rmtree(temporary_parent)
