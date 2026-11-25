"""Frame-exact temporal visibility rendering for Task 374."""

from __future__ import annotations

import io
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.geometry_gate_a import (
    CLIP_FRAMES,
    HEIGHT,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PALETTE,
    WIDTH,
    View,
    encode_png_sequence,
    pose_matrix,
    render_target_frame,
    target_masks,
)

from .catalog import Candidate, canonical_sha256
from .config import DEFAULT_CONFIG, PipelineConfig
from .sources import InvalidSourceError, SourceBundle


IMAGE_RE = re.compile(r"^image_lcam_front/(\d{6})_lcam_front\.png$")
DEPTH_RE = re.compile(r"^depth_lcam_front/(\d{6})_lcam_front_depth\.png$")


@dataclass(frozen=True)
class RenderStats:
    frame_manifest_sha256: str
    pose_manifest_sha256: str
    pair_metrics_sha256: str
    source_valid_fraction_min: float
    destination_valid_fraction_min: float
    source_occluded_fraction_mean: float
    destination_newly_visible_fraction_mean: float
    round_trip_p95_max_px: float
    class_pixel_counts: dict[str, int]
    source_bindings: dict[str, dict[str, object]]

    def optional_dict(self, candidate: Candidate) -> dict[str, Any]:
        environment, platform, trajectory = candidate.source_identity.split("/")
        return {
            "dataset_revision": DEFAULT_CONFIG.upstream_revision,
            "toolkit_revision": DEFAULT_CONFIG.toolkit_revision,
            "census_sha256": candidate.census_sha256,
            "config_sha256": DEFAULT_CONFIG.digest(),
            "split_unit": "environment",
            "split": candidate.split,
            "environment": environment,
            "robot_type": platform.removeprefix("Data_"),
            "trajectory": trajectory,
            "primary_source_identity": candidate.primary_identity,
            "effective_source_identity": candidate.source_identity,
            "start_frame": candidate.start_frame,
            "end_frame": candidate.end_frame,
            "source_window_key": candidate.source_row["sample_key"],
            "replacement_used": candidate.replacement_used,
            "replacement_rank": candidate.replacement_rank,
            "frame_manifest_sha256": self.frame_manifest_sha256,
            "pose_manifest_sha256": self.pose_manifest_sha256,
            "pair_metrics_sha256": self.pair_metrics_sha256,
            "geometry": {
                "pose_convention": "NED camera-to-world multiplied by NED_R_OPENCV",
                "depth_convention": "little-endian float32 planar camera Z metres",
                "depth_valid_m": [0.1, 100.0],
                "fov": "z>0 and -0.5<=u<639.5 and -0.5<=v<639.5",
                "depth_consistency": "abs(error) < 0.1 + 0.01*expected_radial_depth - log(0.5)*0.1",
                "round_trip_tolerance_px": 1.0,
            },
            "qc_metrics": {
                "source_valid_fraction_min": self.source_valid_fraction_min,
                "destination_valid_fraction_min": self.destination_valid_fraction_min,
                "source_occluded_or_out_fraction_mean": self.source_occluded_fraction_mean,
                "destination_newly_visible_fraction_mean": self.destination_newly_visible_fraction_mean,
                "round_trip_p95_max_px": self.round_trip_p95_max_px,
                "class_pixel_counts": self.class_pixel_counts,
            },
            "raw_bindings": self.source_bindings,
        }


def _member_map(source: zipfile.ZipFile, pattern: re.Pattern[str]) -> dict[int, str]:
    result: dict[int, str] = {}
    for info in source.infolist():
        if info.is_dir():
            continue
        match = pattern.fullmatch(info.filename)
        if match is None:
            raise InvalidSourceError(f"unexpected archive member: {info.filename}")
        frame_id = int(match.group(1))
        if frame_id in result:
            raise InvalidSourceError(f"duplicate frame ID: {frame_id}")
        result[frame_id] = info.filename
    return result


def decode_rgb(payload: bytes, *, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (config.height, config.width, 3):
        raise InvalidSourceError("TartanGround RGB must decode as 640x640 RGB")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_depth(payload: bytes, *, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    packed = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if packed is None or packed.shape != (config.height, config.width, 4) or packed.dtype != np.uint8:
        raise InvalidSourceError("TartanGround depth must decode as packed 640x640x4 uint8")
    return packed.view("<f4").reshape(config.height, config.width).astype(np.float64)


def _load_poses(source: zipfile.ZipFile, *, expected_count: int) -> np.ndarray:
    matches = [
        info.filename
        for info in source.infolist()
        if not info.is_dir() and Path(info.filename).name == "pose_lcam_front.txt"
    ]
    if len(matches) != 1:
        raise InvalidSourceError("metadata.zip must contain exactly one pose_lcam_front.txt")
    try:
        poses = np.loadtxt(io.StringIO(source.read(matches[0]).decode("utf-8")), dtype=np.float64)
    except Exception as error:
        raise InvalidSourceError("cannot parse lcam_front poses") from error
    if poses.ndim != 2 or poses.shape != (expected_count, 7) or not np.isfinite(poses).all():
        raise InvalidSourceError(
            f"pose/frame count mismatch: observed {poses.shape}, expected ({expected_count}, 7)"
        )
    return poses


def _encode_frames(frames: list[np.ndarray], output: Path, *, rgb: bool) -> None:
    if len(frames) != CLIP_FRAMES:
        raise InvalidSourceError("Task 374 media requires exactly 40 frames")
    with tempfile.TemporaryDirectory(prefix="task374-frames-") as name:
        root = Path(name)
        for index, frame in enumerate(frames):
            expected_shape = (HEIGHT, WIDTH, 3) if rgb else (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)
            if frame.shape != expected_shape or frame.dtype != np.uint8:
                raise InvalidSourceError("rendered frame geometry/type drift")
            if not cv2.imwrite(
                str(root / f"{index:06d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ):
                raise InvalidSourceError("temporary PNG encode failed")
        encode_png_sequence(
            root,
            output,
            width=WIDTH if rgb else OUTPUT_WIDTH,
            height=HEIGHT if rgb else OUTPUT_HEIGHT,
        )


def render_candidate(
    candidate: Candidate,
    bundle: SourceBundle,
    output_directory: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> RenderStats:
    config.validate()
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    expected_count = int(candidate.archive_row["frame_count"])
    if candidate.end_frame >= expected_count:
        raise InvalidSourceError("window exceeds frozen trajectory length")

    try:
        with (
            zipfile.ZipFile(bundle.rgb) as image_zip,
            zipfile.ZipFile(bundle.depth) as depth_zip,
            zipfile.ZipFile(bundle.metadata) as metadata_zip,
        ):
            image_map = _member_map(image_zip, IMAGE_RE)
            depth_map = _member_map(depth_zip, DEPTH_RE)
            expected_inventory = set(range(expected_count))
            if set(image_map) != expected_inventory or set(depth_map) != expected_inventory:
                raise InvalidSourceError("RGB/depth archive membership differs from frozen frame count")
            poses = _load_poses(metadata_zip, expected_count=expected_count)
            input_frames: list[np.ndarray] = []
            target_frames: list[np.ndarray] = []
            pair_metrics: list[dict[str, Any]] = []
            class_counts = {name: 0 for name in PALETTE}
            previous: View | None = None
            for local_index, frame_id in enumerate(candidate.frame_ids):
                rgb = decode_rgb(image_zip.read(image_map[frame_id]), config=config)
                depth = decode_depth(depth_zip.read(depth_map[frame_id]), config=config)
                current = View(depth=depth, pose_world_from_camera=pose_matrix(poses[frame_id]))
                input_frames.append(rgb)
                if local_index == 0:
                    target = render_target_frame(None, None)
                    class_counts["NO_PREDECESSOR"] += 2 * WIDTH * HEIGHT
                else:
                    source_labels, destination_labels, metrics = target_masks(previous, current)
                    metrics["target_frame"] = local_index
                    metrics["source_frame"] = frame_id - 1
                    metrics["destination_frame"] = frame_id
                    pair_metrics.append(metrics)
                    for name in ("STABLE_VISIBLE", "OCCLUDED_OR_OUT_OF_VIEW", "INVALID_DEPTH"):
                        class_counts[name] += int(np.count_nonzero(source_labels == name))
                    for name in ("STABLE_VISIBLE", "NEWLY_VISIBLE", "INVALID_DEPTH"):
                        class_counts[name] += int(np.count_nonzero(destination_labels == name))
                    target = render_target_frame(source_labels, destination_labels)
                target_frames.append(target)
                previous = current
    except (zipfile.BadZipFile, KeyError, IndexError, ValueError) as error:
        if isinstance(error, InvalidSourceError):
            raise
        raise InvalidSourceError(f"source decode/geometry failure: {error}") from error

    if len(pair_metrics) != CLIP_FRAMES - 1:
        raise InvalidSourceError("temporal geometry pair count drift")
    round_trip_values = [
        float(value)
        for row in pair_metrics
        for value in (row["forward_round_trip_p95_px"], row["backward_round_trip_p95_px"])
        if value is not None
    ]
    if not round_trip_values or max(round_trip_values) > config.round_trip_tolerance_px:
        raise InvalidSourceError("round-trip contract failure")
    source_sums = [
        row["source_stable_fraction_of_valid"]
        + row["source_occluded_or_out_fraction_of_valid"]
        for row in pair_metrics
    ]
    destination_sums = [
        row["destination_stable_fraction_of_valid"]
        + row["destination_newly_visible_fraction_of_valid"]
        for row in pair_metrics
    ]
    if any(abs(value - 1.0) > 1e-12 for value in source_sums + destination_sums):
        raise InvalidSourceError("categorical partition is not complete/exclusive")

    _encode_frames(input_frames, directory / "input_video.mp4", rgb=True)
    _encode_frames(target_frames, directory / "target_video.mp4", rgb=False)
    pose_rows = poses[candidate.start_frame : candidate.end_frame + 1].tolist()
    return RenderStats(
        frame_manifest_sha256=canonical_sha256(list(candidate.frame_ids)),
        pose_manifest_sha256=canonical_sha256(pose_rows),
        pair_metrics_sha256=canonical_sha256(pair_metrics),
        source_valid_fraction_min=float(min(row["source_valid_fraction"] for row in pair_metrics)),
        destination_valid_fraction_min=float(
            min(row["destination_valid_fraction"] for row in pair_metrics)
        ),
        source_occluded_fraction_mean=float(
            np.mean([row["source_occluded_or_out_fraction_of_valid"] for row in pair_metrics])
        ),
        destination_newly_visible_fraction_mean=float(
            np.mean([row["destination_newly_visible_fraction_of_valid"] for row in pair_metrics])
        ),
        round_trip_p95_max_px=max(round_trip_values),
        class_pixel_counts=class_counts,
        source_bindings=bundle.bindings,
    )
