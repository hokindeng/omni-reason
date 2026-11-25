"""Task_145 deterministic complete-capture generation pipeline."""

from __future__ import annotations

import json
import tempfile
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

from core.base import TaskSample, canonical_fingerprint, validate_sample, write_sample
from .config import (
    DEPTH_ABSOLUTE_TOLERANCE_METERS, DEPTH_RELATIVE_TOLERANCE,
    LINE_THICKNESS, MIN_VISIBLE_EDGE_RATIO, MIN_VISIBLE_EDGE_SAMPLES,
    FPS, NEAR_PLANE_METERS, PIPELINE_NAME, PIPELINE_VERSION, SEGMENT_FRAME_LIMIT,
    SEGMENT_SECONDS, TASK_ID, TASK_NAME,
)
from .geometry import camera_corners, cuboid_corners, depth_visible_segments, parse_pose
from .mapping import (
    mapped_prompt,
    object_box_color_mapping,
    validate_mapped_prompt,
    validate_sample_mapping,
)
from .render import encode
from .source import Candidate, load_candidates, obtain_archive, safe_extract


def frame_timestamp(path: Path) -> float:
    try:
        timestamp = float(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"invalid RGB timestamp filename: {path.name}") from error
    if not np.isfinite(timestamp):
        raise ValueError(f"non-finite RGB timestamp: {path.name}")
    return timestamp


def nearest_pose(
    timestamp: float, pose_times: list[float], poses: list[np.ndarray]
) -> tuple[np.ndarray, float]:
    position = bisect_left(pose_times, timestamp)
    choices = [index for index in (position - 1, position) if 0 <= index < len(pose_times)]
    index = min(choices, key=lambda item: (abs(pose_times[item] - timestamp), item))
    return poses[index], abs(pose_times[index] - timestamp)


class Task145Pipeline:
    def __init__(
        self, manifest: Path, archives: Path, output: Path, *,
        commit: str, download_raw: bool = False,
    ):
        self.candidate_manifest = manifest
        self.archives = archives
        self.output = output
        self.commit = commit
        self.download_raw = download_raw

    def candidates(self) -> list[Candidate]:
        return load_candidates(self.candidate_manifest)

    @staticmethod
    def _single(root: Path, pattern: str) -> Path:
        matches = [item for item in root.rglob(pattern) if item.is_file()]
        if len(matches) != 1:
            raise ValueError(f"expected one {pattern}, found {len(matches)}")
        return matches[0]

    @classmethod
    def _capture_assets(
        cls, root: Path, video_id: str
    ) -> tuple[list[Path], Path, Path, Path, Path]:
        frames_root_matches = [item for item in root.rglob(f"{video_id}_frames") if item.is_dir()]
        if len(frames_root_matches) != 1:
            raise ValueError(f"expected one {video_id}_frames directory")
        frames_root = frames_root_matches[0]
        rgb_dir = frames_root / "lowres_wide"
        intrinsics_dir = frames_root / "lowres_wide_intrinsics"
        depth_dir = frames_root / "lowres_depth"
        rgb = sorted(rgb_dir.glob("*.png"), key=frame_timestamp)
        if not rgb:
            raise ValueError(f"no RGB frames for {video_id}")
        timestamps = [frame_timestamp(path) for path in rgb]
        if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
            raise ValueError(f"non-monotonic or duplicate RGB timestamps for {video_id}")
        if not intrinsics_dir.is_dir():
            raise ValueError(f"missing intrinsics directory for {video_id}")
        if not depth_dir.is_dir():
            raise ValueError(f"missing depth directory for {video_id}")
        trajectory = cls._single(root, "lowres_wide.traj")
        annotation = cls._single(root, f"{video_id}_3dod_annotation.json")
        return rgb, intrinsics_dir, depth_dir, trajectory, annotation

    @staticmethod
    def _intrinsics(path: Path) -> np.ndarray:
        values = np.asarray(np.loadtxt(path), dtype=np.float64).reshape(-1)
        if values.size != 6 or not np.isfinite(values).all() or np.any(values[2:4] <= 0):
            raise ValueError(f"invalid pincam intrinsics: {path}")
        _, _, fx, fy, cx, cy = values
        return np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    def generate_one(
        self, candidate: Candidate, archive_path: Path, segment_index: int = 0
    ) -> tuple[Path, bool]:
        if segment_index < 0 or segment_index >= 1000:
            raise ValueError("segment_index must be in [0, 999]")
        sample_number = candidate.index * 1000 + segment_index
        sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_number:09d}"
        source_segment_id = f"{candidate.video_id}#segment-{segment_index:04d}"
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            if archive_path.is_dir():
                extracted = archive_path
            else:
                extracted = temporary / "source"
                safe_extract(archive_path, extracted)
            rgb, intrinsics_dir, depth_dir, trajectory_path, annotation_path = self._capture_assets(
                extracted, candidate.video_id
            )
            source_frame_count = len(rgb)
            segment_start = segment_index * SEGMENT_FRAME_LIMIT
            if segment_start >= source_frame_count:
                raise StopIteration(f"no segment {segment_index} for {candidate.video_id}")
            # Keep input and target on exactly the same short temporal window.
            rgb = rgb[segment_start:segment_start + SEGMENT_FRAME_LIMIT]
            if not rgb:
                raise ValueError(f"empty {SEGMENT_SECONDS}s segment for {candidate.video_id}")
            pose_rows = [
                parse_pose(line)
                for line in trajectory_path.read_text().splitlines()
                if line.strip()
            ]
            if not pose_rows:
                raise ValueError(f"empty trajectory for {candidate.video_id}")
            pose_rows.sort(key=lambda item: item[0])
            pose_times = [item[0] for item in pose_rows]
            if any(later <= earlier for earlier, later in zip(pose_times, pose_times[1:])):
                raise ValueError(f"non-monotonic or duplicate trajectory for {candidate.video_id}")
            poses = [item[1] for item in pose_rows]
            objects = json.loads(annotation_path.read_text()).get("data")
            if not isinstance(objects, list):
                raise ValueError(f"invalid 3DOD annotation for {candidate.video_id}")
            boxes = [cuboid_corners(obj) for obj in objects]
            color_mapping = object_box_color_mapping(objects)
            prompt = mapped_prompt(color_mapping)
            validate_mapped_prompt(prompt, color_mapping)

            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            input_media = encode(rgb, input_path)
            rendered = temporary / "rendered"
            rendered.mkdir()
            visible_counts = []
            visible_ratio_maxima = []
            max_pose_delta = 0.0
            for frame_index, rgb_path in enumerate(rgb):
                image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"unreadable RGB frame: {rgb_path}")
                height, width = image.shape[:2]
                timestamp_text = rgb_path.stem.rsplit("_", 1)[1]
                pincam = intrinsics_dir / f"{candidate.video_id}_{timestamp_text}.pincam"
                depth_path = depth_dir / f"{candidate.video_id}_{timestamp_text}.png"
                if not pincam.is_file():
                    raise ValueError(f"missing paired intrinsics: {pincam.name}")
                if not depth_path.is_file():
                    raise ValueError(f"missing paired depth: {depth_path.name}")
                intrinsics = self._intrinsics(pincam)
                depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if depth_raw is None or depth_raw.shape != (height, width):
                    raise ValueError(f"invalid paired depth: {depth_path}")
                depth_meters = depth_raw.astype(np.float64) / 1000.0
                camera_to_world, pose_delta = nearest_pose(
                    frame_timestamp(rgb_path), pose_times, poses
                )
                max_pose_delta = max(max_pose_delta, pose_delta)
                world_to_camera = np.linalg.inv(camera_to_world)
                visible = 0
                frame_ratio_max = 0.0
                for object_index, box in enumerate(boxes):
                    segments, visible_ratio, _ = depth_visible_segments(
                        camera_corners(box, world_to_camera),
                        intrinsics,
                        depth_meters,
                        NEAR_PLANE_METERS,
                        DEPTH_ABSOLUTE_TOLERANCE_METERS,
                        DEPTH_RELATIVE_TOLERANCE,
                        MIN_VISIBLE_EDGE_RATIO,
                        MIN_VISIBLE_EDGE_SAMPLES,
                    )
                    frame_ratio_max = max(frame_ratio_max, visible_ratio)
                    if not segments:
                        continue
                    visible += 1
                    rgb_color = tuple(color_mapping[object_index]["box_color_rgb"])
                    bgr_color = tuple(reversed(rgb_color))
                    for first, second in segments:
                        cv2.line(
                            image, first, second, bgr_color,
                            LINE_THICKNESS, lineType=cv2.LINE_AA,
                        )
                visible_counts.append(visible)
                visible_ratio_maxima.append(frame_ratio_max)
                if not cv2.imwrite(str(rendered / f"{frame_index:06d}.png"), image):
                    raise RuntimeError(f"failed to write rendered frame {frame_index}")
            target_media = encode(sorted(rendered.glob("*.png")), target_path)
            if input_media != target_media:
                raise ValueError(f"input/target alignment mismatch: {candidate.video_id}")

            optional = {
                "source_frame_count": len(rgb),
                "source_total_frame_count": source_frame_count,
                "segment_index": segment_index,
                "segment_start_frame": segment_start,
                "segment_end_frame": segment_start + len(rgb),
                "segment_duration_seconds": round(len(rgb) / FPS, 6),
                "annotation_object_count": len(objects),
                "projectable_object_count_min": min(visible_counts),
                "projectable_object_count_max": max(visible_counts),
                "max_pose_time_delta_seconds": round(max_pose_delta, 9),
                "near_plane_meters": NEAR_PLANE_METERS,
                "line_thickness_pixels": LINE_THICKNESS,
                "depth_absolute_tolerance_meters": DEPTH_ABSOLUTE_TOLERANCE_METERS,
                "depth_relative_tolerance": DEPTH_RELATIVE_TOLERANCE,
                "minimum_visible_edge_ratio": MIN_VISIBLE_EDGE_RATIO,
                "minimum_visible_edge_samples": MIN_VISIBLE_EDGE_SAMPLES,
                "maximum_visible_edge_ratio": round(max(visible_ratio_maxima), 6),
                "object_box_color_mapping": color_mapping,
                "source_archive_bytes": candidate.content_length,
                "source_archive_etag": candidate.etag,
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "ARKitScenes 3DOD",
                    "split": candidate.split,
                    "sample_id": source_segment_id,
                    "uri": candidate.source_uri,
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(sample_id, input_path, target_path, prompt, metadata), self.output
            )
            if not skipped:
                validate_sample_mapping(destination)
            return destination, skipped

    def run(
        self, num_samples: int | None = None, source_ids: list[str] | None = None,
        segment_indices: list[int] | None = None,
    ) -> dict[str, int]:
        candidates = self.candidates()
        if num_samples is not None and source_ids:
            raise ValueError("--num-samples and --source-ids are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            candidates = candidates[:num_samples]
        elif source_ids:
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("--source-ids must not contain duplicates")
            by_id = {candidate.video_id: candidate for candidate in candidates}
            missing = sorted(set(source_ids) - set(by_id))
            if missing:
                raise ValueError(f"unknown source IDs: {missing}")
            candidates = [by_id[source_id] for source_id in source_ids]
        if segment_indices is not None and (
            not segment_indices or len(segment_indices) != len(set(segment_indices))
            or any(index < 0 or index >= 1000 for index in segment_indices)
        ):
            raise ValueError("--segment-indices must be unique values in [0, 999]")

        counts = {"processed": 0, "skipped": 0, "failed": 0}
        for candidate in candidates:
            archive = None
            downloaded = False
            try:
                archive, downloaded = obtain_archive(
                    candidate, self.archives, self.download_raw
                )
                with tempfile.TemporaryDirectory(
                    prefix=f"{TASK_ID}-{candidate.video_id}-source-"
                ) as extracted_name:
                    extracted = Path(extracted_name) / "source"
                    safe_extract(archive, extracted)
                    requested_segments = (
                        segment_indices if segment_indices is not None else None
                    )
                    segment_index = 0
                    while requested_segments is None or segment_index < len(requested_segments):
                        current_segment = (
                            requested_segments[segment_index]
                            if requested_segments is not None else segment_index
                        )
                        try:
                            _, skipped = self.generate_one(
                                candidate, extracted, current_segment
                            )
                        except StopIteration:
                            if requested_segments is not None:
                                raise ValueError(
                                    f"requested segment {current_segment} is absent for "
                                    f"{candidate.video_id}"
                                )
                            break
                        counts["skipped" if skipped else "processed"] += 1
                        segment_index += 1
            except Exception:
                counts["failed"] += 1
                raise
            finally:
                if downloaded and archive is not None:
                    archive.unlink(missing_ok=True)
        return counts
