"""Task 380 four-file sample generation, resume, and independent audit."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from core.base import compute_sample_fingerprint, validate_metadata

from .annotations import load_frame_labels
from .candidates import Candidate, sha256_file
from .config import (
    ARCHIVE_BYTES,
    ARCHIVE_MD5,
    CANONICAL_FILES,
    DEFAULT_CONFIG,
    PipelineConfig,
)
from .media import encode_pair, probe_video
from .pose import load_pose, pose_window
from .render import render_target_frame
from .seq import SeqReader


def _member_identity(path: Path, relative_path: str) -> dict[str, Any]:
    return {
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def source_member_identities(
    candidate: Candidate,
    raw_root: str | Path,
) -> dict[str, dict[str, Any]]:
    root = Path(raw_root)
    return {
        "seq": _member_identity(
            root / candidate.seq_relative_path, candidate.seq_relative_path
        ),
        "pose": _member_identity(
            root / candidate.pose_relative_path, candidate.pose_relative_path
        ),
        "annotation": _member_identity(
            root / candidate.annotation_relative_path,
            candidate.annotation_relative_path,
        ),
    }


def _validate_member_identities(
    identities: dict[str, dict[str, Any]],
    candidate: Candidate,
    raw_root: Path,
) -> None:
    expected_paths = {
        "seq": candidate.seq_relative_path,
        "pose": candidate.pose_relative_path,
        "annotation": candidate.annotation_relative_path,
    }
    if set(identities) != set(expected_paths):
        raise ValueError("source member identity set is incomplete")
    for role, relative_path in expected_paths.items():
        row = identities[role]
        path = raw_root / relative_path
        if (
            set(row) != {"relative_path", "size_bytes", "sha256"}
            or row["relative_path"] != relative_path
            or row["size_bytes"] != path.stat().st_size
            or not isinstance(row["sha256"], str)
            or len(row["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in row["sha256"])
        ):
            raise ValueError(f"source member bytes drifted: {role}")


def _load_archive_binding(
    path: str | Path | None, split: str, config: PipelineConfig
) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task-380-mars-s3-inventory/1":
        raise ValueError("MARS S3 inventory schema is invalid")
    rows = payload.get("archives")
    if not isinstance(rows, list):
        raise ValueError("MARS S3 inventory archives must be a list")
    matches = [row for row in rows if row.get("split") == split]
    if len(matches) != 1:
        raise ValueError(f"MARS S3 inventory does not bind exactly one {split} archive")
    row = matches[0]
    required = {"split", "uri", "version_id", "etag", "size_bytes", "md5", "sha256"}
    if set(row) != required:
        raise ValueError("MARS S3 archive binding fields are invalid")
    if (
        row["uri"] != config.archive_uri(split)
        or row["size_bytes"] != ARCHIVE_BYTES[split]
        or row["md5"] != ARCHIVE_MD5[split]
        or not row["version_id"]
        or not row["etag"]
        or len(row["sha256"]) != 64
    ):
        raise ValueError("MARS S3 archive binding differs from the frozen authority")
    return row


def _frame_pairs(
    reader: SeqReader,
    candidate: Candidate,
    pose: Any,
    labels: list[str],
    stats: Counter[str],
    *,
    config: PipelineConfig,
) -> Iterator[tuple[Any, Any]]:
    for offset, source in enumerate(
        reader.iter_frames(candidate.start_frame, candidate.stop_frame)
    ):
        target, row = render_target_frame(
            source,
            pose.keypoints[offset],
            pose.scores[offset],
            labels[candidate.start_frame + offset],
            config=config,
        )
        stats[f"behavior:{row['behavior']}"] += 1
        stats["resident_heading_frames"] += int(row["resident_heading_drawn"])
        stats["intruder_heading_frames"] += int(row["intruder_heading_drawn"])
        stats["interaction_direction_frames"] += int(row["interaction_direction_drawn"])
        yield source, target


def _existing_sample(
    sample_root: Path, expected_commit: str, config: PipelineConfig
) -> dict[str, Any]:
    result = audit_sample(sample_root, expected_commit=expected_commit, config=config)
    return {**result, "status": "verified-existing"}


def generate_sample(
    candidate: Candidate,
    *,
    raw_root: str | Path,
    output_root: str | Path,
    expected_commit: str,
    member_identities: dict[str, dict[str, Any]] | None = None,
    pose_payload: dict[str, Any] | None = None,
    frame_labels: list[str] | None = None,
    s3_inventory: str | Path | None = None,
    formal: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate(frozen_geometry=formal)
    if len(expected_commit) != 40 or any(
        char not in "0123456789abcdef" for char in expected_commit
    ):
        raise ValueError("expected_commit must be a full lowercase SHA")
    root, output = Path(raw_root), Path(output_root)
    sample_id = candidate.sample_id(config)
    sample_root = output / sample_id
    if sample_root.exists():
        if not sample_root.is_dir() or sample_root.is_symlink():
            raise ValueError("existing sample path is not a safe directory")
        return _existing_sample(sample_root, expected_commit, config)
    seq_path = root / candidate.seq_relative_path
    pose_path = root / candidate.pose_relative_path
    annotation_path = root / candidate.annotation_relative_path
    for path in (seq_path, pose_path, annotation_path):
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
    identities = member_identities or source_member_identities(candidate, root)
    _validate_member_identities(identities, candidate, root)
    archive = _load_archive_binding(s3_inventory, candidate.split, config)
    if formal and archive is None:
        raise ValueError(
            "formal generation requires an immutable MARS S3 archive binding"
        )
    payload = pose_payload or load_pose(pose_path)
    if len(payload["keypoints"]) != candidate.source_seq_frames:
        raise ValueError("pose frame count differs from the bundled SEQ frame count")
    labels = frame_labels or load_frame_labels(
        annotation_path, candidate.source_seq_frames
    )
    if len(labels) != candidate.source_seq_frames:
        raise ValueError("frame label count differs from the bundled SEQ frame count")
    pose = pose_window(
        payload, candidate.start_frame, candidate.stop_frame, config=config
    )
    output.mkdir(parents=True, exist_ok=True)
    with SeqReader(seq_path) as reader:
        if reader.header.allocated_frames != candidate.source_seq_frames or (
            reader.header.width,
            reader.header.height,
        ) != (config.width, config.height):
            raise ValueError("SEQ bytes differ from the candidate inventory")
        with tempfile.TemporaryDirectory(
            prefix=f"{sample_id}-", dir=output
        ) as temporary:
            temporary_root = Path(temporary) / sample_id
            temporary_root.mkdir()
            input_path = temporary_root / "input_video.mp4"
            target_path = temporary_root / "target_video.mp4"
            render_stats: Counter[str] = Counter()
            input_probe, target_probe = encode_pair(
                _frame_pairs(
                    reader, candidate, pose, labels, render_stats, config=config
                ),
                input_path,
                target_path,
                config=config,
            )
            label_counts = {
                name: render_stats[f"behavior:{name}"]
                for name in ("attack", "investigation", "mount", "other")
            }
            archive_row = archive or {
                "split": candidate.split,
                "uri": config.archive_uri(candidate.split),
                "version_id": "local-preflight-unversioned",
                "etag": "local-preflight-unversioned",
                "size_bytes": ARCHIVE_BYTES[candidate.split],
                "md5": ARCHIVE_MD5[candidate.split],
                "sha256": "0" * 64,
            }
            metadata: dict[str, Any] = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {
                    "id": config.task_id,
                    "name": config.task_name,
                    "modality": "v2v",
                },
                "source": {
                    "dataset": config.source_dataset,
                    "split": candidate.split,
                    "sample_id": candidate.source_sample_id(),
                    "uri": config.archive_uri(candidate.split),
                },
                "media": {
                    "input": input_probe.media_dict("input_video.mp4"),
                    "target": target_probe.media_dict("target_video.mp4"),
                },
                "pipeline": {
                    "name": f"{config.task_id}_{config.task_name}",
                    "version": config.pipeline_version,
                    "commit": expected_commit,
                },
                "optional": {
                    "source_release": {
                        "version": config.source_release,
                        "doi": "10.22002/D1.2012",
                        "archive": archive_row,
                    },
                    "source_members": identities,
                    "window": {
                        "recording_key": candidate.recording_key,
                        "correlation_group": candidate.recording_key,
                        "start_frame_inclusive": candidate.start_frame,
                        "stop_frame_exclusive": candidate.stop_frame,
                        "source_seq_frames": candidate.source_seq_frames,
                        "source_annotation_frames": candidate.source_annotation_frames,
                        "source_header_fps": candidate.source_header_fps,
                        "output_fps": config.output_fps,
                    },
                    "annotation": {
                        "preferred_format": Path(
                            candidate.annotation_relative_path
                        ).suffix.lower(),
                        "mapping": "official-MARS-four-class-compatible-v1",
                        "frame_counts": label_counts,
                    },
                    "pose": {
                        "version": candidate.pose_version,
                        "mouse_order": ["resident", "intruder"],
                        "body_parts": [
                            "nose",
                            "ear_1",
                            "ear_2",
                            "neck",
                            "hip_1",
                            "hip_2",
                            "tail_base",
                        ],
                        "minimum_keypoint_score": config.min_keypoint_score,
                        "minimum_valid_points_per_mouse": (
                            config.minimum_valid_points_per_mouse
                        ),
                        "maximum_invalid_frame_fraction": (
                            config.maximum_invalid_frame_fraction
                        ),
                        "invalid_frame_count": pose.invalid_frame_count,
                        "valid_point_fraction": pose.valid_point_fraction,
                    },
                    "rendering": {
                        "resident_rgb": list(config.resident_rgb),
                        "intruder_rgb": list(config.intruder_rgb),
                        "heading": "neck-to-nose",
                        "interaction_direction": "resident-nose-to-intruder-nose",
                        "resident_heading_frames": render_stats[
                            "resident_heading_frames"
                        ],
                        "intruder_heading_frames": render_stats[
                            "intruder_heading_frames"
                        ],
                        "interaction_direction_frames": render_stats[
                            "interaction_direction_frames"
                        ],
                    },
                },
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
                metadata
            )
            validate_metadata(
                metadata,
                sample_id=sample_id,
                expected_commit=expected_commit,
                require_1_2=True,
            )
            (temporary_root / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
            (temporary_root / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if sample_root.exists():
                raise FileExistsError(
                    "sample appeared during generation; refusing overwrite"
                )
            temporary_root.rename(sample_root)
    result = audit_sample(sample_root, expected_commit=expected_commit, config=config)
    return {**result, "status": "generated"}


def audit_sample(
    sample_root: str | Path,
    *,
    expected_commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(sample_root)
    names = sorted(path.name for path in root.iterdir() if path.is_file())
    if names != sorted(CANONICAL_FILES) or any(
        path.is_dir() for path in root.iterdir()
    ):
        raise ValueError("sample must contain exactly four canonical files")
    if any((root / name).stat().st_size <= 0 for name in CANONICAL_FILES):
        raise ValueError("sample contains an empty canonical file")
    if (root / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("Prompt bytes differ from the frozen Task 380 Prompt")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("sample task identity is invalid")
    input_probe = probe_video(root / "input_video.mp4")
    target_probe = probe_video(root / "target_video.mp4")
    if input_probe != target_probe:
        raise ValueError("Input and Target media are not aligned")
    if input_probe.media_dict("input_video.mp4") != metadata["media"]["input"]:
        raise ValueError("Input probe differs from Metadata")
    if target_probe.media_dict("target_video.mp4") != metadata["media"]["target"]:
        raise ValueError("Target probe differs from Metadata")
    input_digest = hashlib.sha256((root / "input_video.mp4").read_bytes()).hexdigest()
    target_digest = hashlib.sha256((root / "target_video.mp4").read_bytes()).hexdigest()
    if input_digest == target_digest:
        raise ValueError("Target is byte-identical to Input; overlay is absent")
    frame_counts = metadata["optional"]["annotation"]["frame_counts"]
    if (
        set(frame_counts) != {"attack", "investigation", "mount", "other"}
        or sum(frame_counts.values()) != config.window_frames
    ):
        raise ValueError("Metadata behavior frame counts are invalid")
    return {
        "schema_version": "task-380-sample-audit/1",
        "sample_id": root.name,
        "status": "valid",
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "input_sha256": input_digest,
        "target_sha256": target_digest,
    }
