"""Frame-exact TartanGround RGB and fixed-scale TURBO rendering."""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from .catalog import Candidate, canonical_sha256
from .config import DEFAULT_CONFIG, PipelineConfig


IMAGE_RE = re.compile(r"^image_lcam_front/(\d+)_lcam_front\.png$")
DEPTH_RE = re.compile(r"^depth_lcam_front/(\d+)_lcam_front_depth\.png$")


@dataclass(frozen=True)
class RenderStats:
    frame_ids: tuple[int, ...]
    frame_manifest_sha256: str
    invalid_fraction_min: float
    invalid_fraction_median: float
    invalid_fraction_max: float
    clipped_near_fraction: float
    clipped_far_fraction: float
    valid_depth_min_m: float
    valid_depth_median_m: float
    valid_depth_p95_m: float
    valid_depth_max_m: float

    def optional_dict(self, candidate: Candidate) -> dict[str, object]:
        return {
            "environment": candidate.source_row["environment"],
            "motion": candidate.source_row["motion"],
            "trajectory": candidate.source_row["trajectory"],
            "candidate_index": candidate.candidate_index,
            "segment_index": candidate.segment_index,
            "segment_count": candidate.source_row["segment_count"],
            "frame_start_index": candidate.frame_start,
            "frame_end_exclusive": candidate.frame_end_exclusive,
            "first_frame_id": self.frame_ids[0],
            "last_frame_id": self.frame_ids[-1],
            "frame_manifest_sha256": self.frame_manifest_sha256,
            "image_archive_sha256": candidate.source_row["archives"]["image"]["sha256"],
            "depth_archive_sha256": candidate.source_row["archives"]["depth"]["sha256"],
            "invalid_depth_fraction": {
                "minimum": self.invalid_fraction_min,
                "median": self.invalid_fraction_median,
                "maximum": self.invalid_fraction_max,
            },
            "clipped_valid_depth_fraction": {
                "near": self.clipped_near_fraction,
                "far": self.clipped_far_fraction,
            },
            "valid_depth_m": {
                "minimum": self.valid_depth_min_m,
                "median": self.valid_depth_median_m,
                "p95": self.valid_depth_p95_m,
                "maximum": self.valid_depth_max_m,
            },
        }


def depth_to_turbo(
    depth_m: np.ndarray,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Apply the frozen fixed linear range and OpenCV TURBO colormap."""
    config.validate()
    if depth_m.shape != (config.height, config.width) or depth_m.dtype.kind != "f":
        raise ValueError("TartanGround depth must be one 640x640 floating array")
    valid = np.isfinite(depth_m) & (depth_m > 0)
    clipped = np.clip(depth_m, config.minimum_depth_m, config.maximum_depth_m)
    normalized = (clipped - config.minimum_depth_m) / (
        config.maximum_depth_m - config.minimum_depth_m
    )
    normalized = np.where(valid, normalized, 0.0)
    scalar = np.rint(normalized * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(scalar, cv2.COLORMAP_TURBO)
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    rgb[~valid] = np.asarray(config.invalid_color_rgb, dtype=np.uint8)
    if np.any(rgb[~valid] != 0):
        raise AssertionError("invalid depth was not rendered exact black")
    return rgb


def decode_depth(payload: bytes, *, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        packed = np.asarray(image).copy()
    if packed.shape != (config.height, config.width, 4) or packed.dtype != np.uint8:
        raise ValueError("TartanGround packed depth PNG must be 640x640 RGBA uint8")
    return np.ascontiguousarray(packed).view("<f4").reshape(config.height, config.width)


def decode_rgb(payload: bytes, *, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        if image.mode != "RGB" or image.size != (config.width, config.height):
            raise ValueError("TartanGround RGB PNG must be 640x640 RGB")
        return np.asarray(image, dtype=np.uint8).copy()


def _member_map(source: zipfile.ZipFile, pattern: re.Pattern[str]) -> dict[int, str]:
    result: dict[int, str] = {}
    for info in source.infolist():
        if info.is_dir():
            continue
        match = pattern.fullmatch(info.filename)
        if match is None:
            raise ValueError(f"unexpected ZIP member: {info.filename}")
        frame_id = int(match.group(1))
        if frame_id in result:
            raise ValueError(f"duplicate ZIP frame ID: {frame_id}")
        result[frame_id] = info.filename
    return result


def _write_video(
    path: Path,
    frames: Iterable[np.ndarray],
    *,
    crf: int,
    config: PipelineConfig,
) -> None:
    writer = imageio.get_writer(
        path,
        format="FFMPEG",
        mode="I",
        fps=config.fps,
        codec=config.video_codec,
        pixelformat=config.video_pixel_format,
        macro_block_size=None,
        output_params=[
            "-crf",
            str(crf),
            "-preset",
            config.video_preset,
            "-threads",
            str(config.video_threads),
            "-g",
            str(int(config.fps)),
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
        ffmpeg_log_level="error",
    )
    count = 0
    try:
        for frame in frames:
            if frame.shape != (config.height, config.width, 3) or frame.dtype != np.uint8:
                raise ValueError("video frame violates frozen RGB24 geometry")
            writer.append_data(frame)
            count += 1
    finally:
        writer.close()
    if count == 0:
        raise ValueError("refusing to write an empty video")


def render_candidate(
    candidate: Candidate,
    image_archive: Path,
    depth_archive: Path,
    output_directory: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> RenderStats:
    config.validate()
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    expected_ids = candidate.frame_ids
    invalid_fractions: list[float] = []
    near_counts = far_counts = valid_counts = 0
    valid_samples: list[np.ndarray] = []

    with zipfile.ZipFile(image_archive) as image_zip, zipfile.ZipFile(depth_archive) as depth_zip:
        image_map = _member_map(image_zip, IMAGE_RE)
        depth_map = _member_map(depth_zip, DEPTH_RE)
        inventory_ids = tuple(
            range(
                int(candidate.source_row["first_frame_id"]),
                int(candidate.source_row["last_frame_id"]) + 1,
            )
        )
        if set(image_map) != set(depth_map) or tuple(sorted(image_map)) != inventory_ids:
            raise ValueError(f"source frame pairing drift for {candidate.source_id}")

        def rgb_frames() -> Iterable[np.ndarray]:
            for frame_id in expected_ids:
                yield decode_rgb(image_zip.read(image_map[frame_id]), config=config)

        def depth_frames() -> Iterable[np.ndarray]:
            nonlocal near_counts, far_counts, valid_counts
            for frame_id in expected_ids:
                depth = decode_depth(depth_zip.read(depth_map[frame_id]), config=config)
                valid = np.isfinite(depth) & (depth > 0)
                invalid_fractions.append(float(np.mean(~valid)))
                valid_values = depth[valid]
                if valid_values.size:
                    valid_samples.append(valid_values.astype(np.float32, copy=True))
                    near_counts += int(np.count_nonzero(valid_values < config.minimum_depth_m))
                    far_counts += int(np.count_nonzero(valid_values > config.maximum_depth_m))
                    valid_counts += int(valid_values.size)
                yield depth_to_turbo(depth, config=config)

        _write_video(
            directory / "input_video.mp4",
            rgb_frames(),
            crf=config.input_crf,
            config=config,
        )
        _write_video(
            directory / "target_video.mp4",
            depth_frames(),
            crf=config.target_crf,
            config=config,
        )

    if len(invalid_fractions) != len(expected_ids) or not valid_samples or not valid_counts:
        raise ValueError("candidate has no usable depth statistics")
    flat = np.concatenate(valid_samples)
    invalid = np.quantile(invalid_fractions, [0.0, 0.5, 1.0])
    depth_q = np.quantile(flat, [0.0, 0.5, 0.95, 1.0])
    return RenderStats(
        frame_ids=expected_ids,
        frame_manifest_sha256=canonical_sha256(list(expected_ids)),
        invalid_fraction_min=round(float(invalid[0]), 12),
        invalid_fraction_median=round(float(invalid[1]), 12),
        invalid_fraction_max=round(float(invalid[2]), 12),
        clipped_near_fraction=round(near_counts / valid_counts, 12),
        clipped_far_fraction=round(far_counts / valid_counts, 12),
        valid_depth_min_m=round(float(depth_q[0]), 6),
        valid_depth_median_m=round(float(depth_q[1]), 6),
        valid_depth_p95_m=round(float(depth_q[2]), 6),
        valid_depth_max_m=round(float(depth_q[3]), 6),
    )
