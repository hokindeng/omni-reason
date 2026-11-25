"""Task 398 four-file generation and independent sample validation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .annotations import Candidate, sha256_file
from .config import DEFAULT_CONFIG, PipelineConfig
from .video import audit_pair, encode_input, encode_target, render_score_panel


CANONICAL_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def _validate_existing(
    sample_root: Path,
    *,
    expected_commit: str,
    config: PipelineConfig,
) -> dict[str, Any]:
    names = sorted(path.name for path in sample_root.iterdir() if path.is_file())
    if names != sorted(CANONICAL_FILES):
        raise ValueError(f"existing sample is incomplete: {sample_root}")
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if (sample_root / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("existing Prompt bytes differ")
    audit_pair(
        sample_root / "input_video.mp4",
        sample_root / "target_video.mp4",
        metadata["optional"]["score_panel"]["panel_bbox_xyxy"],
    )
    return {"status": "verified-existing", "sample_id": sample_root.name}


def generate_sample(
    candidate: Candidate,
    *,
    raw_root: str | Path,
    output_root: str | Path,
    expected_commit: str,
    source_record: dict[str, Any] | None = None,
    annotation_records: dict[str, dict[str, Any]] | None = None,
    formal: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    if len(expected_commit) != 40 or any(ch not in "0123456789abcdef" for ch in expected_commit):
        raise ValueError("expected_commit must be a full lowercase SHA")
    source_path = Path(raw_root) / candidate.member_name
    if not source_path.is_file() or source_path.is_symlink():
        raise FileNotFoundError(source_path)
    if formal and (source_record is None or annotation_records is None):
        raise ValueError("formal generation requires immutable source records")
    source_sha = sha256_file(source_path)
    source_size = source_path.stat().st_size
    if source_record is not None:
        required = {
            "archive_uri",
            "archive_version_id",
            "archive_sha256",
            "member_name",
            "member_sha256",
            "member_size_bytes",
            "server_side_encryption",
            "owner_tag",
        }
        if not required.issubset(source_record):
            raise ValueError("source record is incomplete")
        if (
            source_record["member_name"] != candidate.member_name
            or source_record["member_sha256"] != source_sha
            or int(source_record["member_size_bytes"]) != source_size
            or source_record["archive_uri"] != config.archive_uri(candidate.source_name)
            or source_record["server_side_encryption"] != "AES256"
            or source_record["owner_tag"] != "task-owner"
            or not source_record["archive_version_id"]
        ):
            raise ValueError("local source differs from immutable source record")
    if formal:
        expected_annotations = {"labels_train_test.csv", "labels_test_1080p.csv"}
        if set(annotation_records or {}) != expected_annotations:
            raise ValueError("formal generation requires both official annotations")
        for record in (annotation_records or {}).values():
            if (
                record.get("server_side_encryption") != "AES256"
                or record.get("owner_tag") != "task-owner"
                or not record.get("version_id")
                or not record.get("sha256")
            ):
                raise ValueError("annotation source record is incomplete")
    output = Path(output_root)
    sample_id = candidate.sample_id(config)
    sample_root = output / sample_id
    if sample_root.exists():
        if not sample_root.is_dir() or sample_root.is_symlink():
            raise ValueError(f"sample path is not a safe directory: {sample_root}")
        return _validate_existing(sample_root, expected_commit=expected_commit, config=config)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{sample_id}-", dir=output) as temporary:
        temp_root = Path(temporary) / sample_id
        temp_root.mkdir()
        input_path = temp_root / "input_video.mp4"
        target_path = temp_root / "target_video.mp4"
        panel_path = Path(temporary) / "score-panel.png"
        source_probe, input_probe = encode_input(source_path, input_path, config=config)
        if (
            source_probe.width != candidate.declared_width
            or source_probe.height != candidate.declared_height
        ):
            raise ValueError("decoded source geometry differs from official annotation")
        panel = render_score_panel(
            displayed_mos=candidate.displayed_mos,
            mos=candidate.mos,
            width=input_probe.width,
            height=input_probe.height,
            destination=panel_path,
            config=config,
        )
        target_probe = encode_target(input_path, panel_path, target_path, config=config)
        pair_audit = audit_pair(
            input_path,
            target_path,
            panel["panel_bbox_xyxy"],
        )
        (temp_root / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {
                "id": config.task_id,
                "name": config.task_name,
                "modality": "v2v",
            },
            "source": {
                "dataset": config.dataset,
                "split": candidate.split,
                "sample_id": candidate.source_name,
                "uri": config.archive_uri(candidate.source_name),
            },
            "media": {
                "input": input_probe.media_dict("input_video.mp4"),
                "target": target_probe.media_dict("target_video.mp4"),
            },
            "pipeline": {
                "name": config.task_name,
                "version": config.pipeline_version,
                "commit": expected_commit,
            },
            "optional": {
                "candidate_index": candidate.index,
                "annotation": {
                    "file": candidate.annotation_file,
                    "row": candidate.annotation_row,
                    "global_mos_source_text": candidate.mos_source_text,
                    "global_mos": candidate.mos,
                    "displayed_mos": candidate.displayed_mos,
                    "version_id": (
                        (annotation_records or {}).get(candidate.annotation_file, {}).get(
                            "version_id"
                        )
                    ),
                    "sha256": (
                        (annotation_records or {}).get(candidate.annotation_file, {}).get(
                            "sha256"
                        )
                    ),
                },
                "source_video": {
                    "archive": candidate.archive_name,
                    "member": candidate.member_name,
                    "member_sha256": source_sha,
                    "member_size_bytes": source_size,
                    "archive_version_id": (
                        source_record.get("archive_version_id") if source_record else None
                    ),
                    "archive_sha256": (
                        source_record.get("archive_sha256") if source_record else None
                    ),
                    "decoded_width": source_probe.width,
                    "decoded_height": source_probe.height,
                    "decoded_fps": source_probe.fps,
                    "decoded_num_frames": source_probe.num_frames,
                    "declared_num_frames": candidate.declared_frame_count,
                },
                "normalization": {
                    "operation": (
                        "zero-based-timeline-right-bottom-even-padding-"
                        "and-h264-normalization"
                    ),
                    "padded_width_pixels": input_probe.width - source_probe.width,
                    "padded_height_pixels": input_probe.height - source_probe.height,
                    "audio_removed": True,
                },
                "score_panel": panel,
                "pair_audit": pair_audit,
                "output_sha256": {
                    "input_video.mp4": sha256_file(input_path),
                    "target_video.mp4": sha256_file(target_path),
                    "prompt.txt": sha256_file(temp_root / "prompt.txt"),
                },
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=expected_commit,
            require_1_2=True,
        )
        (temp_root / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for name in CANONICAL_FILES:
            if not (temp_root / name).is_file() or (temp_root / name).stat().st_size <= 0:
                raise ValueError(f"generated sample is missing {name}")
        os.replace(temp_root, sample_root)
    return {
        "status": "generated",
        "sample_id": sample_id,
        "source_name": candidate.source_name,
        "displayed_mos": candidate.displayed_mos,
        "input_sha256": sha256_file(sample_root / "input_video.mp4"),
        "target_sha256": sha256_file(sample_root / "target_video.mp4"),
    }


def audit_sample(
    sample_root: str | Path,
    *,
    expected_commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(sample_root)
    _validate_existing(root, expected_commit=expected_commit, config=config)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    hashes = metadata["optional"]["output_sha256"]
    for name in ("input_video.mp4", "target_video.mp4", "prompt.txt"):
        if sha256_file(root / name) != hashes[name]:
            raise ValueError(f"{root.name}: output hash drift for {name}")
    return {
        "status": "valid",
        "sample_id": root.name,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
    }
