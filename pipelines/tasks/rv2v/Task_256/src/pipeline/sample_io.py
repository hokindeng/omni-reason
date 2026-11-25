"""Atomic five-part RV2V sample writer and Raw/Reference relationship audit."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from core import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)

from .catalog import Candidate
from .config import (
    DEFAULT_CONFIG,
    REFERENCE_FRAME_ROLES,
    REFERENCE_PATHS,
    PipelineConfig,
)
from .geometry import interpolate_pose
from .render import (
    RenderStats,
    load_input_frame,
    load_pose_table,
    load_scene_map,
    render_candidate,
    render_overlay_frame,
)

CORE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
ROOT_ENTRIES = {*CORE_FILES, "reference"}


def reference_frame_indices(frame_count: int) -> tuple[int, int, int]:
    """Freeze three distinct Target frames spanning the complete clip."""
    if frame_count < 3:
        raise ValueError("Task 256 RV2V requires at least three frames")
    indices = (0, frame_count // 2, frame_count - 1)
    if len(set(indices)) != len(REFERENCE_PATHS):
        raise ValueError("Reference frame indices must be distinct")
    return indices


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: Fraction
    num_frames: int
    codec_name: str
    profile: str
    pixel_format: str
    color_range: str
    color_space: str
    color_transfer: str
    color_primaries: str

    def metadata_dict(self, filename: str) -> dict[str, object]:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "num_frames": self.num_frames,
        }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: str | Path) -> VideoProbe:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            (
                "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,"
                "nb_frames,codec_name,profile,pix_fmt,color_range,color_space,"
                "color_transfer,color_primaries"
            ),
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    frame_count = stream.get("nb_read_frames") or stream.get("nb_frames")
    fps = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    if frame_count in (None, "N/A") or fps in (None, "0/0"):
        raise ValueError(f"incomplete ffprobe result: {path}")
    return VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=Fraction(str(fps)),
        num_frames=int(frame_count),
        codec_name=str(stream.get("codec_name") or ""),
        profile=str(stream.get("profile") or ""),
        pixel_format=str(stream.get("pix_fmt") or ""),
        color_range=str(stream.get("color_range") or ""),
        color_space=str(stream.get("color_space") or ""),
        color_transfer=str(stream.get("color_transfer") or ""),
        color_primaries=str(stream.get("color_primaries") or ""),
    )


def write_reference_frames(
    target_video: str | Path,
    reference_root: str | Path,
    *,
    frame_count: int,
) -> list[dict[str, Any]]:
    """Decode the frozen start/middle/end Target frames into lossless PNGs."""
    root = Path(reference_root)
    root.mkdir(parents=False, exist_ok=False)
    reader = imageio.get_reader(target_video, format="FFMPEG")
    assets: list[dict[str, Any]] = []
    try:
        for role, relative, frame_index in zip(
            REFERENCE_FRAME_ROLES,
            REFERENCE_PATHS,
            reference_frame_indices(frame_count),
            strict=True,
        ):
            frame = np.asarray(reader.get_data(frame_index), dtype=np.uint8)
            path = root.parent / relative
            Image.fromarray(frame).save(
                path,
                format="PNG",
                compress_level=3,
                optimize=False,
            )
            assets.append(
                {
                    "path": relative,
                    "mime_type": "image/png",
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "properties": {
                        "width": int(frame.shape[1]),
                        "height": int(frame.shape[0]),
                    },
                    "role": role,
                    "target_frame_index": frame_index,
                    "decoded_rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                }
            )
    finally:
        reader.close()
    return assets


def reference_inventory(reference_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the canonical Metadata Reference inventory without semantic sidecars."""
    return [
        {
            key: row[key]
            for key in ("path", "mime_type", "bytes", "sha256", "properties")
        }
        for row in reference_rows
    ]


def build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    stats: RenderStats,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    reference_rows: list[dict[str, Any]],
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    optional = {
        "source_identity": candidate.row.get(
            "raw_identity",
            {
                "annotation_archive": {"status": "not-yet-staged"},
                "av2_scene": {"status": "not-yet-staged"},
            },
        ),
        "source_window": {
            "candidate_index": candidate.candidate_index,
            "clip_index": candidate.clip_index,
            "frame_start_index": candidate.frame_start,
            "frame_end_exclusive": candidate.frame_end_exclusive,
            "openlane_segment_id": candidate.segment_id,
            "av2_log_id": candidate.av2_log_id,
            **stats.metadata_dict(),
        },
        "geometry_contract": {
            "lane_geometry": "static-city-frame-longest-observation-per-stable-lane-id",
            "current_frame_transform": "AV2 high-frequency ego pose",
            "pose_lookup": "exact else linear-translation+slerp-rotation",
            "projection": "official OpenLane-V2 pinhole K; distortion ignored",
            "media_standardization": {
                "width": config.output_width,
                "height": config.output_height,
                "filter": config.resize_filter,
                "applied_identically_to_input_and_target_before_overlay": True,
            },
            "media_packaging": {
                "codec": "H.264 High 4:4:4 Predictive lossless",
                "pixel_format": config.decoded_pixel_format,
                "color_range": config.video_color_range,
                "color_space": config.video_color_space,
                "color_transfer": config.video_color_transfer,
                "color_primaries": config.video_color_primaries,
                "raw_roundtrip_max_abs_channel_error": (
                    config.raw_roundtrip_max_abs_channel_error
                ),
                "outside_overlay_input_target_equality": "byte-exact RGB decode",
            },
            "roi_m": {
                "x": [config.roi_x_min_m, config.roi_x_max_m],
                "y": [config.roi_y_min_m, config.roi_y_max_m],
            },
            "camera_near_plane_m": config.camera_near_plane_m,
        },
        "reference_semantics": {
            row["path"]: {
                "role": "annotated_target_style_and_color_example",
                "temporal_role": row["role"],
                "source": "target_video.mp4",
                "target_frame_index": row["target_frame_index"],
                "decoded_rgb_sha256": row["decoded_rgb_sha256"],
                "shows": [
                    "scene-stable lane-instance colors",
                    "centerline stroke style",
                    "directed successor-arrow style",
                ],
            }
            for row in reference_rows
        },
        "conditioning": {
            "reference_assets": [row["path"] for row in reference_rows],
            "known_target_frame_indices": [
                row["target_frame_index"] for row in reference_rows
            ],
        },
        "evaluation": {
            "excluded_known_target_frame_indices": [
                row["target_frame_index"] for row in reference_rows
            ],
            "scored_target_frame_count": (
                target_probe.num_frames - len(reference_rows)
            ),
            "all_other_target_frames_scored": True,
        },
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": candidate.sample_id,
        "task": {"id": config.task_id, "name": config.task_name, "modality": config.modality},
        "source": {
            "dataset": config.source_dataset,
            "split": candidate.split,
            "sample_id": (
                f"{candidate.segment_id}:{candidate.av2_log_id}:"
                f"frames-{candidate.frame_start:03d}-{candidate.frame_end_exclusive:03d}"
            ),
            "uri": candidate.source_uri(config),
        },
        "media": {
            "input": input_probe.metadata_dict("input_video.mp4"),
            "target": target_probe.metadata_dict("target_video.mp4"),
        },
        "reference": {
            "directory": "reference",
            "assets": reference_inventory(reference_rows),
        },
        "pipeline": {"name": config.task_name, "version": config.pipeline_version, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_media(
    sample_dir: Path,
    candidate: Candidate,
    metadata: dict[str, Any],
    config: PipelineConfig,
) -> tuple[VideoProbe, VideoProbe]:
    input_probe = probe_video(sample_dir / "input_video.mp4")
    target_probe = probe_video(sample_dir / "target_video.mp4")
    expected_frames = len(candidate.frames)
    for role, probe in (("input", input_probe), ("target", target_probe)):
        if (
            probe.fps != Fraction(10, 1)
            or probe.num_frames != expected_frames
            or probe.codec_name != "h264"
            or probe.profile != "High 4:4:4 Predictive"
            or probe.pixel_format != config.decoded_pixel_format
            or probe.color_range != config.video_color_range
            or probe.color_space != config.video_color_space
            or probe.color_transfer != config.video_color_transfer
            or probe.color_primaries != config.video_color_primaries
            or probe.width != config.output_width
            or probe.height != config.output_height
        ):
            raise ValueError(f"{role} violates frozen Task 256 media contract: {probe}")
        if metadata["media"][role] != probe.metadata_dict(f"{role}_video.mp4"):
            raise ValueError(f"{role} media metadata disagrees with ffprobe")
    if (input_probe.width, input_probe.height) != (target_probe.width, target_probe.height):
        raise ValueError("Input/Target geometry differs")
    return input_probe, target_probe


def validate_reference_relationship(
    sample_dir: Path,
    *,
    target_probe: VideoProbe,
) -> dict[str, Any]:
    """Prove each Reference is the exact decoded RGB of its declared Target frame."""
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    semantics = metadata["optional"]["reference_semantics"]
    expected_indices = reference_frame_indices(target_probe.num_frames)
    reader = imageio.get_reader(sample_dir / "target_video.mp4", format="FFMPEG")
    verified: list[dict[str, Any]] = []
    try:
        for asset, expected_path, expected_index in zip(
            metadata["reference"]["assets"],
            REFERENCE_PATHS,
            expected_indices,
            strict=True,
        ):
            if asset["path"] != expected_path:
                raise ValueError("Reference inventory path or order drift")
            semantic = semantics[expected_path]
            if semantic["target_frame_index"] != expected_index:
                raise ValueError("Reference target-frame identity drift")
            decoded_target = np.asarray(reader.get_data(expected_index), dtype=np.uint8)
            with Image.open(sample_dir / expected_path) as image:
                decoded_reference = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if not np.array_equal(decoded_reference, decoded_target):
                raise ValueError(f"Reference pixels differ from Target frame: {expected_path}")
            digest = hashlib.sha256(decoded_target.tobytes()).hexdigest()
            if semantic["decoded_rgb_sha256"] != digest:
                raise ValueError("Reference decoded RGB identity drift")
            verified.append(
                {
                    "path": expected_path,
                    "target_frame_index": expected_index,
                    "decoded_rgb_sha256": digest,
                }
            )
    finally:
        reader.close()
    return {
        "reference_relationship_verified": True,
        "reference_object_count": len(verified),
        "references": verified,
    }


def verify_raw_relationship(
    sample_dir: Path,
    *,
    candidate: Candidate,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    scene = load_scene_map(candidate, config=config)
    poses = load_pose_table(candidate.pose_path)
    input_reader = imageio.get_reader(sample_dir / "input_video.mp4", format="FFMPEG")
    target_reader = imageio.get_reader(sample_dir / "target_video.mp4", format="FFMPEG")
    input_error_sum = 0
    target_error_sum = 0
    input_error_channels = 0
    target_error_channels = 0
    input_max_error = 0
    target_max_error = 0
    outside_overlay_mismatch = 0
    verified_channels = 0
    frame_count = 0
    try:
        for index, frame_path in enumerate(candidate.frames):
            source, intrinsic_scale = load_input_frame(frame_path, config=config)
            pose, _method, _bracket = interpolate_pose(
                int(frame_path.stem),
                poses.timestamps_ns,
                poses.quaternions_wxyz,
                poses.translations_m,
                config=config,
            )
            expected_target, mask = render_overlay_frame(
                source,
                scene=scene,
                ego_pose=pose,
                intrinsic_scale=intrinsic_scale,
                config=config,
            )
            decoded_input = np.asarray(input_reader.get_data(index), dtype=np.uint8)
            decoded_target = np.asarray(target_reader.get_data(index), dtype=np.uint8)
            input_error = np.abs(
                decoded_input.astype(np.int16) - source.astype(np.int16)
            )
            target_error = np.abs(
                decoded_target.astype(np.int16) - expected_target.astype(np.int16)
            )
            input_error_sum += int(input_error.sum())
            target_error_sum += int(target_error.sum())
            input_error_channels += int(
                np.count_nonzero(
                    input_error > config.raw_roundtrip_max_abs_channel_error
                )
            )
            target_error_channels += int(
                np.count_nonzero(
                    target_error > config.raw_roundtrip_max_abs_channel_error
                )
            )
            input_max_error = max(input_max_error, int(input_error.max(initial=0)))
            target_max_error = max(target_max_error, int(target_error.max(initial=0)))
            outside_overlay_mismatch += int(
                np.count_nonzero(
                    decoded_target[mask == 0] != decoded_input[mask == 0]
                )
            )
            verified_channels += int(source.size)
            frame_count += 1
    finally:
        input_reader.close()
        target_reader.close()
    if input_error_channels or target_error_channels or outside_overlay_mismatch:
        raise ValueError(
            "browser-safe decoded videos violate Raw tolerance or exact outside-overlay equality"
        )
    return {
        "raw_relationship_verified": True,
        "verified_frame_count": frame_count,
        "raw_roundtrip_max_abs_channel_error_limit": (
            config.raw_roundtrip_max_abs_channel_error
        ),
        "decoded_input_raw_max_abs_channel_error": input_max_error,
        "decoded_target_rerender_max_abs_channel_error": target_max_error,
        "decoded_input_raw_mean_abs_channel_error": (
            input_error_sum / verified_channels
        ),
        "decoded_target_rerender_mean_abs_channel_error": (
            target_error_sum / verified_channels
        ),
        "decoded_input_raw_channel_error_over_limit_count": input_error_channels,
        "decoded_target_rerender_channel_error_over_limit_count": target_error_channels,
        "outside_overlay_input_target_channel_mismatch_count": outside_overlay_mismatch,
    }


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    candidate: Candidate,
    expected_commit: str,
    verify_raw: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(sample_dir)
    names = {path.name for path in root.iterdir()} if root.is_dir() else set()
    if names != ROOT_ENTRIES or any(not (root / name).is_file() for name in CORE_FILES):
        raise ValueError(
            "sample directory must contain four core files and non-empty reference/"
        )
    if any((root / name).stat().st_size <= 0 for name in CORE_FILES):
        raise ValueError("sample contains an empty canonical file")
    if (root / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("prompt.txt does not equal frozen Task 256 bytes")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=expected_commit)
    validate_sample_directory(root, expected_commit=expected_commit)
    if root.name != candidate.sample_id:
        raise ValueError("sample directory does not match deterministic ID")
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": config.modality,
    }:
        raise ValueError("Task 256 metadata identity drift")
    candidate_raw = candidate.row.get("raw_identity")
    if candidate_raw is not None and metadata["optional"]["source_identity"] != candidate_raw:
        raise ValueError("Task 256 Metadata Raw identity differs from source inventory")
    input_probe, target_probe = _validate_media(root, candidate, metadata, config)
    reference_audit = validate_reference_relationship(
        root,
        target_probe=target_probe,
    )
    raw_audit: dict[str, Any] = {"raw_relationship_verified": False}
    if verify_raw:
        raw_audit = verify_raw_relationship(root, candidate=candidate, config=config)
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.candidate_index,
        "split": candidate.split,
        "segment_id": candidate.segment_id,
        "av2_log_id": candidate.av2_log_id,
        "num_frames": input_probe.num_frames,
        "width": input_probe.width,
        "height": input_probe.height,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "core_object_count": 4,
        "reference_object_count": len(metadata["reference"]["assets"]),
        "payload_object_count": 4 + len(metadata["reference"]["assets"]),
        "files": {
            name: {"bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)}
            for name in sorted(CORE_FILES)
        },
        "reference_files": {
            asset["path"]: {
                "bytes": (root / asset["path"]).stat().st_size,
                "sha256": sha256_file(root / asset["path"]),
            }
            for asset in metadata["reference"]["assets"]
        },
        **reference_audit,
        **raw_audit,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    output_root: str | Path,
    commit: str,
    verify_raw: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    destination = Path(output_root) / candidate.sample_id
    if destination.exists():
        return validate_sample_dir(
            destination,
            candidate=candidate,
            expected_commit=commit,
            verify_raw=verify_raw,
            config=config,
        )
    Path(output_root).mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root))
    try:
        stats = render_candidate(candidate, temporary, config=config)
        (temporary / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
        input_probe = probe_video(temporary / "input_video.mp4")
        target_probe = probe_video(temporary / "target_video.mp4")
        reference_rows = write_reference_frames(
            temporary / "target_video.mp4",
            temporary / "reference",
            frame_count=target_probe.num_frames,
        )
        metadata = build_metadata(
            candidate,
            commit=commit,
            stats=stats,
            input_probe=input_probe,
            target_probe=target_probe,
            reference_rows=reference_rows,
            config=config,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return validate_sample_dir(
        destination,
        candidate=candidate,
        expected_commit=commit,
        verify_raw=verify_raw,
        config=config,
    )
