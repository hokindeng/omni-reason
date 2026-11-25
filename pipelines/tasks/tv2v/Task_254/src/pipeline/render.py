"""Frame-exact RGB and metric-depth pseudocolor rendering."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from .catalog import Candidate, pair_manifest_sha256, timestamp_from_stem
from .config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class RenderStats:
    frame_stems: tuple[str, ...]
    pair_manifest_sha256: str
    intrinsics_manifest_sha256: str
    invalid_fractions_per_frame: tuple[float, ...]
    invalid_fraction_min: float
    invalid_fraction_median: float
    invalid_fraction_max: float
    valid_depth_mm_min: int
    valid_depth_mm_p05: int
    valid_depth_mm_median: int
    valid_depth_mm_p95: int
    valid_depth_mm_max: int

    def metadata_dict(self) -> dict[str, object]:
        return {
            "frame_count": len(self.frame_stems),
            "first_frame_stem": self.frame_stems[0],
            "last_frame_stem": self.frame_stems[-1],
            "pair_manifest_sha256": self.pair_manifest_sha256,
            "intrinsics_manifest_sha256": self.intrinsics_manifest_sha256,
            "invalid_depth_fraction": {
                "minimum": self.invalid_fraction_min,
                "median": self.invalid_fraction_median,
                "maximum": self.invalid_fraction_max,
                "per_frame": list(self.invalid_fractions_per_frame),
            },
            "valid_depth_mm": {
                "minimum": self.valid_depth_mm_min,
                "p05": self.valid_depth_mm_p05,
                "median": self.valid_depth_mm_median,
                "p95": self.valid_depth_mm_p95,
                "maximum": self.valid_depth_mm_max,
            },
        }


def depth_to_pseudocolor(
    raw_depth: np.ndarray,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Render uint16 millimeters with the fixed warm-near/cool-far scale."""
    config.validate()
    if raw_depth.ndim != 2 or raw_depth.dtype.kind not in {"u", "i"}:
        raise ValueError("ARKitScenes depth must be a 2D integer array")
    if np.any(raw_depth < 0):
        raise ValueError("ARKitScenes depth cannot be negative")
    valid = raw_depth != config.invalid_raw_depth
    depth_m = raw_depth.astype(np.float64) / config.depth_units_per_meter
    stops = np.asarray(config.palette_stops_m, dtype=np.float64)
    colors = np.asarray(config.palette_colors_rgb, dtype=np.float64)
    clamped = np.clip(depth_m, stops[0], stops[-1])
    log_values = np.log(clamped)
    log_stops = np.log(stops)
    output = np.zeros((*raw_depth.shape, 3), dtype=np.float64)
    for channel in range(3):
        output[..., channel] = np.interp(log_values, log_stops, colors[:, channel])
    output[~valid] = np.asarray(config.invalid_color_rgb, dtype=np.float64)
    rendered = np.rint(output).astype(np.uint8)
    if np.any(rendered[~valid] != 0):
        raise AssertionError("invalid depth was not rendered as exact RGB black")
    return rendered


def load_source_frame(
    candidate: Candidate,
    stem: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    frames_dir = candidate.frames_dir
    rgb_path = frames_dir / "lowres_wide" / f"{stem}.png"
    depth_path = frames_dir / "lowres_depth" / f"{stem}.png"
    with Image.open(rgb_path) as image:
        if image.size != (config.width, config.height) or image.mode != "RGB":
            raise ValueError(f"unexpected ARKitScenes RGB frame: {rgb_path}")
        rgb = np.asarray(image, dtype=np.uint8).copy()
    with Image.open(depth_path) as image:
        if image.size != (config.width, config.height) or image.mode != "I;16":
            raise ValueError(f"unexpected ARKitScenes depth frame: {depth_path}")
        depth = np.asarray(image).copy()
    return rgb, depth


def _write_video(
    path: Path,
    frames: Iterable[np.ndarray],
    *,
    crf: int,
    codec: str,
    pixel_format: str,
    config: PipelineConfig,
) -> None:
    writer = imageio.get_writer(
        path,
        format="FFMPEG",
        mode="I",
        fps=config.fps,
        codec=codec,
        pixelformat=pixel_format,
        macro_block_size=None,
        output_params=[
            "-crf",
            str(crf),
            "-preset",
            config.video_preset,
            "-threads",
            str(config.video_threads),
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
    output_directory: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> RenderStats:
    config.validate()
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    stems = candidate.paired_stems()
    if len(stems) != candidate.num_frames:
        raise ValueError("candidate frame count drift")
    invalid_fractions: list[float] = []
    valid_values: list[np.ndarray] = []

    def rgb_frames() -> Iterable[np.ndarray]:
        for stem in stems:
            rgb, _depth = load_source_frame(candidate, stem, config=config)
            yield rgb

    def depth_frames() -> Iterable[np.ndarray]:
        for stem in stems:
            _rgb, depth = load_source_frame(candidate, stem, config=config)
            invalid_fractions.append(float(np.mean(depth == config.invalid_raw_depth)))
            valid = depth[depth != config.invalid_raw_depth]
            if valid.size:
                valid_values.append(valid.astype(np.uint16, copy=True))
            yield depth_to_pseudocolor(depth, config=config)

    _write_video(
        directory / "input_video.mp4",
        rgb_frames(),
        crf=config.input_crf,
        codec=config.input_video_codec,
        pixel_format=config.input_video_pixel_format,
        config=config,
    )
    _write_video(
        directory / "target_video.mp4",
        depth_frames(),
        crf=config.target_crf,
        codec=config.target_video_codec,
        pixel_format=config.target_writer_pixel_format,
        config=config,
    )
    if len(invalid_fractions) != len(stems) or not valid_values:
        raise ValueError("candidate has no usable depth statistics")
    flat_valid = np.concatenate(valid_values)
    depth_quantiles = np.rint(
        np.quantile(flat_valid, [0.0, 0.05, 0.5, 0.95, 1.0])
    ).astype(np.int64)
    invalid_quantiles = np.quantile(invalid_fractions, [0.0, 0.5, 1.0])
    intrinsics_digest = hashlib.sha256()
    for stem in stems:
        path = candidate.frames_dir / "lowres_wide_intrinsics" / f"{stem}.pincam"
        intrinsics_digest.update(stem.encode("utf-8"))
        intrinsics_digest.update(b"\0")
        intrinsics_digest.update(path.read_bytes())
        intrinsics_digest.update(b"\0")
    return RenderStats(
        frame_stems=stems,
        pair_manifest_sha256=pair_manifest_sha256(stems),
        intrinsics_manifest_sha256=intrinsics_digest.hexdigest(),
        invalid_fractions_per_frame=tuple(
            round(float(value), 12) for value in invalid_fractions
        ),
        invalid_fraction_min=round(float(invalid_quantiles[0]), 9),
        invalid_fraction_median=round(float(invalid_quantiles[1]), 9),
        invalid_fraction_max=round(float(invalid_quantiles[2]), 9),
        valid_depth_mm_min=int(depth_quantiles[0]),
        valid_depth_mm_p05=int(depth_quantiles[1]),
        valid_depth_mm_median=int(depth_quantiles[2]),
        valid_depth_mm_p95=int(depth_quantiles[3]),
        valid_depth_mm_max=int(depth_quantiles[4]),
    )


def sample_window_facts(
    candidate: Candidate,
    stats: RenderStats,
) -> dict[str, object]:
    return {
        "candidate_index": candidate.candidate_index,
        "video_id": candidate.video_id,
        "segment_index": candidate.segment_index,
        "frame_start_index": candidate.frame_start,
        "frame_end_exclusive": candidate.frame_end_exclusive,
        "first_timestamp_s": timestamp_from_stem(
            stats.frame_stems[0], video_id=candidate.video_id
        ),
        "last_timestamp_s": timestamp_from_stem(
            stats.frame_stems[-1], video_id=candidate.video_id
        ),
        **stats.metadata_dict(),
    }
