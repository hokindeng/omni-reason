"""Metadata 1.2, four-file sample writing, resume, and no-overwrite."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import compute_sample_fingerprint, validate_metadata

from . import config
from .selection import Window


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError("pinned source must be a regular file")
    if path.stat().st_size != config.SOURCE_BYTES:
        raise ValueError("source byte count differs from the frozen identity")
    digest = sha256_file(path)
    if digest != config.SOURCE_SHA256:
        raise ValueError("source SHA-256 differs from the frozen identity")
    return {"bytes": path.stat().st_size, "sha256": digest, "raw_uri": config.RAW_URI}


def _media_item(role: str, report: dict[str, Any]) -> dict[str, Any]:
    facts = report[role]
    expected = {
        "width": config.WIDTH,
        "height": config.HEIGHT,
        "average_rate": "20",
        "num_frames": config.WINDOW_FRAMES,
        "video_stream_count": 1,
        "audio_stream_count": 0,
        "pts_strictly_increasing": True,
    }
    for key, value in expected.items():
        if facts.get(key) != value:
            raise ValueError(f"{role} media fact differs: {key}")
    return {
        "file": f"{role}_video.mp4",
        "width": config.WIDTH,
        "height": config.HEIGHT,
        "fps": config.FPS,
        "num_frames": config.WINDOW_FRAMES,
    }


def validate_packet(directory: Path, *, window: Window, expected_commit: str) -> dict[str, Any]:
    if not directory.is_dir():
        raise ValueError(f"sample directory is missing: {directory}")
    names = {path.name for path in directory.iterdir() if not path.name.startswith(".")}
    if names != EXPECTED_FILES:
        raise ValueError(f"sample must contain exactly four canonical files: {sorted(names)}")
    if any((directory / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError("sample contains an empty canonical file")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
        raise ValueError("Prompt differs from the frozen TV2V instruction")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=window.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["source"]["uri"] != config.RAW_URI:
        raise ValueError("Metadata source URI is not canonical Raw")
    if metadata["optional"]["temporal_mapping"]["source_steps"] != list(window.source_steps):
        raise ValueError("Metadata source-step mapping differs")
    return {"sample_id": window.sample_id, "payload_object_count": 4, "status": "PASS"}


def build_sample(
    *,
    output_root: Path,
    window: Window,
    media_root: Path,
    annotation_report: dict[str, Any],
    media_report: dict[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    destination = output_root / window.sample_id
    if destination.exists():
        return {"resumed": True, **validate_packet(destination, window=window, expected_commit=pipeline_commit)}

    if annotation_report.get("demo") != window.demo:
        raise ValueError("annotation demo differs from selection")
    if annotation_report.get("indices") != list(window.source_steps):
        raise ValueError("annotation source indices differ from selection")
    if annotation_report.get("action_playback_used") is not False:
        raise ValueError("annotation generation must use same-state replay")
    records = annotation_report.get("records")
    if not isinstance(records, list) or len(records) != config.WINDOW_FRAMES:
        raise ValueError("annotation record count differs")
    if annotation_report.get("all_outside_annotation_support_rgb_exact") is not True:
        raise ValueError("annotation modified RGB outside declared supports")
    if media_report.get("status") != "PASS" or not all(media_report.get("checks", {}).values()):
        raise ValueError("media report did not pass every check")
    input_media = _media_item("input", media_report)
    target_media = _media_item("target", media_report)

    required_media = {
        "input_video.mp4": media_root / "input_video.mp4",
        "target_video.mp4": media_root / "target_video.mp4",
    }
    for role, path in required_media.items():
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"generated media is missing or empty: {role}")

    optional = {
        "source_identity": {
            "revision": config.DATASET_REVISION,
            "relative_path": config.SOURCE_PATH,
            "bytes": config.SOURCE_BYTES,
            "sha256": config.SOURCE_SHA256,
        },
        "source_window": {
            "demo": window.demo,
            "demo_window_ordinal": window.demo_window_ordinal,
            "start_step": window.start_step,
            "stop_step_exclusive": window.stop_step_exclusive,
            "strata": list(window.strata),
            "transitions": list(window.transitions),
        },
        "temporal_mapping": {
            "input_frame_i": "same-state pinned 512x512 simulator rerender at source_steps[i]",
            "target_frame_i": "that same rerender plus annotations and bottom status band",
            "predicate_frame_i": "same direct simulator state at source_steps[i]",
            "action_playback_used": False,
            "source_steps": list(window.source_steps),
        },
        "rendering": {
            "resolution": [config.WIDTH, config.HEIGHT],
            "objects": list(config.OBJECT_NAMES),
            "identity_colors_rgb": {name: list(color) for name, color in config.IDENTITY_COLORS.items()},
            "held_cyan_rgb": list(config.HELD_CYAN_RGB),
            "correct_bin_gold_rgb": list(config.CORRECT_BIN_GOLD_RGB),
            "status_band_y": [config.STATUS_BAND_TOP, config.HEIGHT - 1],
            "active_object_is_causal": True,
            "future_timeline_dark": True,
            "reference_media": False,
        },
        "diagnostics": {
            "annotation_report_sha256": hashlib.sha256(
                json.dumps(annotation_report, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "media_report_sha256": hashlib.sha256(
                json.dumps(media_report, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": window.sample_id,
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": config.DATASET,
            "split": "all-demos-fixed-81-minimum-overlap",
            "sample_id": f"{window.demo}/steps_{window.start_step:06d}_{window.stop_step_exclusive - 1:06d}",
            "uri": config.RAW_URI,
        },
        "media": {"input": input_media, "target": target_media},
        "pipeline": {
            "name": config.PIPELINE_NAME,
            "version": config.PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=window.sample_id,
        expected_commit=pipeline_commit,
        require_1_2=True,
    )

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{window.sample_id}.", dir=output_root) as temporary:
        sample_root = Path(temporary) / window.sample_id
        sample_root.mkdir()
        for role, path in required_media.items():
            shutil.copyfile(path, sample_root / role)
        (sample_root / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
        (sample_root / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        result = validate_packet(sample_root, window=window, expected_commit=pipeline_commit)
        os.rename(sample_root, destination)
    return {"resumed": False, **result}
