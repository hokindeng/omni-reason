"""Deterministic ARKitScenes prompt-guided single-object 3D grounding."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from core.base import compute_sample_fingerprint

from .config import (
    BOX_COLOR_RGB,
    BOX_LINE_THICKNESS_PIXELS,
    DEPTH_ABSOLUTE_TOLERANCE_METERS,
    DEPTH_RELATIVE_TOLERANCE,
    ELIGIBILITY_POLICY_VERSION,
    FPS,
    LABEL_NAMES,
    MANIFEST_URI,
    MAX_ANNOTATIONS_PER_CAPTURE,
    MIN_MAXIMUM_VISIBLE_EDGE_RATIO,
    MIN_RECOGNIZABLE_DEPTH_SUPPORT_RATIO,
    MIN_RECOGNIZABLE_FRAMES,
    MIN_RECOGNIZABLE_PROJECTED_AREA_FRACTION,
    MIN_RECOGNIZABLE_PROJECTED_IN_FRAME_RATIO,
    MIN_SEGMENT_FRAMES,
    MIN_VISIBLE_EDGE_RATIO,
    MIN_VISIBLE_EDGE_SAMPLES,
    MIN_VISIBLE_FRAME_FRACTION,
    MIN_VISIBLE_FRAMES,
    NEAR_PLANE_METERS,
    OFFICIAL_INVENTORY_IDENTITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    SEGMENT_FRAME_LIMIT,
    SEGMENT_SECONDS,
    SOURCE_MEDIAN_FRAME_INTERVAL_SECONDS,
    SOURCE_MEDIAN_FRAME_INTERVAL_TOLERANCE_SECONDS,
    TASK_ID,
    TASK_NAME,
    InventoryIdentity,
)
from .geometry import (
    camera_corners,
    cuboid_corners,
    depth_visible_segments,
    parse_pose,
    projected_box_recognizability,
    projected_center_region,
)
from .media import encode, publish_sample
from .source import Candidate, load_candidates, obtain_archive, safe_extract


@dataclass(frozen=True)
class ObjectObservation:
    annotation_index: int
    annotation: dict
    box: np.ndarray
    segments_by_frame: tuple[tuple[tuple[tuple[int, int], tuple[int, int]], ...], ...]
    visible_frame_indices: tuple[int, ...]
    recognizable_frame_indices: tuple[int, ...]
    first_visible_region: str
    first_visible_region_basis: str
    center_regions_by_frame: tuple[str | None, ...]
    camera_distances_by_frame: tuple[float | None, ...]
    maximum_visible_edge_ratio: float
    maximum_projected_box_in_frame_ratio: float
    maximum_projected_box_area_fraction: float
    visible_edge_sample_count: int

    @property
    def uid(self) -> str:
        return str(self.annotation["uid"])

    @property
    def label(self) -> str:
        return str(self.annotation["label"])


@dataclass(frozen=True)
class GroundedObject:
    observation: ObjectObservation
    selection_phrase: str
    prompt_description_policy: str
    disambiguation_frame_index: int
    same_label_visible_instance_count: int


@dataclass(frozen=True)
class SegmentAnalysis:
    rgb_all: tuple[Path, ...]
    selected: tuple[Path, ...]
    objects: tuple[dict, ...]
    eligible: tuple[GroundedObject, ...]
    counts: Counter
    max_pose_delta: float
    source_median_frame_interval_seconds: float


class ShortTailSegment(StopIteration):
    def __init__(self, frame_count: int):
        super().__init__(f"discarded short tail with {frame_count} frames")
        self.frame_count = frame_count


def frame_timestamp(path: Path) -> float:
    try:
        value = float(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"invalid frame timestamp filename: {path.name}") from error
    if not np.isfinite(value):
        raise ValueError(f"non-finite frame timestamp: {path.name}")
    return value


def nearest_pose(
    timestamp: float, pose_times: list[float], poses: list[np.ndarray]
) -> tuple[np.ndarray, float]:
    position = bisect_left(pose_times, timestamp)
    choices = [index for index in (position - 1, position) if 0 <= index < len(pose_times)]
    if not choices:
        raise ValueError("empty trajectory")
    index = min(choices, key=lambda item: (abs(pose_times[item] - timestamp), item))
    return poses[index], abs(pose_times[index] - timestamp)


def visible_segment_region(
    segments: list[tuple[tuple[int, int], tuple[int, int]]], width: int, height: int
) -> str:
    points = np.asarray([point for segment in segments for point in segment], dtype=float)
    x, y = points.mean(axis=0)
    horizontal = ("left", "center", "right")[min(2, max(0, int(3 * x / width)))]
    vertical = ("upper", "middle", "lower")[min(2, max(0, int(3 * y / height)))]
    if horizontal == "center" and vertical == "middle":
        return "center"
    if horizontal == "center":
        return f"{vertical}-center"
    if vertical == "middle":
        return f"middle-{horizontal}"
    return f"{vertical}-{horizontal}"


def prompt_for(selection_phrase: str) -> str:
    return (
        f"Highlight only {selection_phrase}. Draw a clean red, temporally consistent oriented "
        f"3D bounding box around that same "
        f"physical object wherever its visible box edges are supported by the video depth. Do "
        f"not draw the box when the object is fully occluded or out of view, and keep everything "
        f"else unchanged."
    )


class Task263Pipeline:
    def __init__(
        self,
        manifest: Path,
        archives: Path,
        output: Path,
        *,
        commit: str,
        inventory: Path | None = None,
        inventory_identity: InventoryIdentity | None = OFFICIAL_INVENTORY_IDENTITY,
        download_raw: bool = False,
    ):
        self.candidate_manifest = manifest
        self.archives = archives
        self.output = output
        self.commit = commit
        self.inventory = inventory
        self.inventory_identity = inventory_identity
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
        matches = [item for item in root.rglob(f"{video_id}_frames") if item.is_dir()]
        if len(matches) != 1:
            raise ValueError(f"expected one {video_id}_frames directory")
        frames = matches[0]
        rgb_dir = frames / "lowres_wide"
        depth_dir = frames / "lowres_depth"
        intrinsics_dir = frames / "lowres_wide_intrinsics"
        rgb = sorted(rgb_dir.glob("*.png"), key=frame_timestamp)
        if not rgb or not depth_dir.is_dir() or not intrinsics_dir.is_dir():
            raise ValueError(f"incomplete RGB/depth/intrinsics for {video_id}")
        timestamps = [frame_timestamp(path) for path in rgb]
        if any(later <= earlier for earlier, later in pairwise(timestamps)):
            raise ValueError(f"non-monotonic or duplicate RGB timestamps for {video_id}")
        trajectory = cls._single(root, "lowres_wide.traj")
        annotation = cls._single(root, f"{video_id}_3dod_annotation.json")
        return rgb, depth_dir, intrinsics_dir, trajectory, annotation

    @staticmethod
    def _intrinsics(path: Path) -> np.ndarray:
        values = np.asarray(np.loadtxt(path), dtype=np.float64).reshape(-1)
        if values.size != 6 or not np.isfinite(values).all() or np.any(values[2:4] <= 0):
            raise ValueError(f"invalid pincam intrinsics: {path}")
        _, _, fx, fy, cx, cy = values
        return np.asarray(((fx, 0, cx), (0, fy, cy), (0, 0, 1)), dtype=np.float64)

    @staticmethod
    def _source_coordinate_number(
        candidate: Candidate, segment_index: int, annotation_index: int
    ) -> int:
        if annotation_index < 0 or annotation_index >= MAX_ANNOTATIONS_PER_CAPTURE:
            raise ValueError(
                f"annotation index {annotation_index} exceeds the frozen two-digit identity slot"
            )
        value = candidate.index * 1_000_000 + segment_index * 100 + annotation_index
        if value > 999_999_999:
            raise ValueError("sample identity exceeds the canonical nine-digit range")
        return value

    def _generation_inventory(self) -> list[dict]:
        if self.inventory_identity is None:
            raise ValueError(
                "v1.2 generation is blocked until the replacement official census is sealed"
            )
        if self.inventory is None or not self.inventory.is_file():
            raise ValueError(
                "generation requires the frozen continuous inventory; pass --inventory"
            )
        payload = json.loads(self.inventory.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "task263-eligibility-inventory/2":
            raise ValueError("generation inventory must use task263-eligibility-inventory/2")
        if payload.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
            raise ValueError("generation inventory task identity differs")
        if payload.get("source_manifest_uri") != MANIFEST_URI:
            raise ValueError("generation inventory source manifest differs")
        manifest_digest = hashlib.sha256(self.candidate_manifest.read_bytes()).hexdigest()
        if manifest_digest != self.inventory_identity.source_manifest_sha256:
            raise ValueError("source manifest digest differs from the frozen official manifest")
        if payload.get("policy") != self._inventory_policy():
            raise ValueError("generation inventory policy differs")
        if payload.get("policy_digest") != self._canonical_digest(payload["policy"]):
            raise ValueError("generation inventory policy digest is invalid")
        frozen = dict(payload)
        observed_digest = frozen.pop("inventory_digest", None)
        if observed_digest != self._canonical_digest(frozen):
            raise ValueError("generation inventory digest is invalid")
        if observed_digest != self.inventory_identity.continuous_inventory_digest:
            raise ValueError("generation inventory is not the frozen official continuous census")
        if (
            payload.get("source_inventory_digest")
            != self.inventory_identity.source_inventory_digest
        ):
            raise ValueError("generation inventory does not bind the approved source census")
        if (
            payload.get("source_capture_count")
            != self.inventory_identity.source_capture_count
        ):
            raise ValueError("generation inventory source capture count differs")
        entries = payload.get("eligible_candidates")
        if not isinstance(entries, list) or payload.get("counts", {}).get(
            "eligible_candidates"
        ) != len(entries):
            raise ValueError("generation inventory eligible count differs")
        if len(entries) != self.inventory_identity.eligible_candidate_count:
            raise ValueError("generation inventory is not the complete official candidate set")
        selectors = []
        for dataset_index, entry in enumerate(entries):
            expected_id = f"{TASK_ID}_{TASK_NAME}_{dataset_index:09d}"
            if (
                entry.get("dataset_index") != dataset_index
                or entry.get("sample_id") != expected_id
            ):
                raise ValueError("generation inventory IDs are not zero-based continuous")
            selectors.append(
                (entry.get("video_id"), entry.get("segment_index"), entry.get("uid"))
            )
        if any(
            not isinstance(video_id, str)
            or not video_id
            or not isinstance(segment_index, int)
            or segment_index < 0
            or not isinstance(uid, str)
            or not uid
            for video_id, segment_index, uid in selectors
        ) or len(selectors) != len(set(selectors)):
            raise ValueError("generation inventory selectors are invalid or duplicated")
        return entries

    def _observe_objects(
        self,
        candidate: Candidate,
        selected: list[Path],
        depth_dir: Path,
        intrinsics_dir: Path,
        pose_times: list[float],
        poses: list[np.ndarray],
        objects: list[dict],
    ) -> tuple[list[ObjectObservation], float]:
        boxes = [cuboid_corners(obj) for obj in objects]
        segments_by_object: list[list[tuple[tuple[tuple[int, int], tuple[int, int]], ...]]] = [
            [] for _ in objects
        ]
        visible_frames: list[list[int]] = [[] for _ in objects]
        recognizable_frames: list[list[int]] = [[] for _ in objects]
        first_regions: list[str | None] = [None for _ in objects]
        first_region_bases: list[str | None] = [None for _ in objects]
        center_regions: list[list[str | None]] = [[] for _ in objects]
        camera_distances: list[list[float | None]] = [[] for _ in objects]
        maximum_ratios = [0.0 for _ in objects]
        maximum_in_frame_ratios = [0.0 for _ in objects]
        maximum_area_fractions = [0.0 for _ in objects]
        visible_samples = [0 for _ in objects]
        max_pose_delta = 0.0

        for frame_index, rgb_path in enumerate(selected):
            stamp = rgb_path.stem.rsplit("_", 1)[1]
            image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            depth_path = depth_dir / f"{candidate.video_id}_{stamp}.png"
            pincam_path = intrinsics_dir / f"{candidate.video_id}_{stamp}.pincam"
            depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if image is None or depth_raw is None or depth_raw.shape != image.shape[:2]:
                raise ValueError(f"invalid RGB/depth pair {candidate.video_id}@{stamp}")
            if not pincam_path.is_file():
                raise ValueError(f"missing paired intrinsics: {pincam_path.name}")
            intrinsics = self._intrinsics(pincam_path)
            camera_to_world, pose_delta = nearest_pose(
                frame_timestamp(rgb_path), pose_times, poses
            )
            max_pose_delta = max(max_pose_delta, pose_delta)
            world_to_camera = np.linalg.inv(camera_to_world)
            depth_meters = depth_raw.astype(np.float64) / 1000.0
            height, width = image.shape[:2]
            for object_index, box in enumerate(boxes):
                corners_camera = camera_corners(box, world_to_camera)
                segments, ratio, sample_count = depth_visible_segments(
                    corners_camera,
                    intrinsics,
                    depth_meters,
                    near=NEAR_PLANE_METERS,
                    absolute_tolerance=DEPTH_ABSOLUTE_TOLERANCE_METERS,
                    relative_tolerance=DEPTH_RELATIVE_TOLERANCE,
                    min_visible_ratio=MIN_VISIBLE_EDGE_RATIO,
                    min_visible_samples=MIN_VISIBLE_EDGE_SAMPLES,
                )
                frozen_segments = tuple(segments)
                segments_by_object[object_index].append(frozen_segments)
                recognizable_geometry, in_frame_ratio, area_fraction = (
                    projected_box_recognizability(
                        corners_camera,
                        intrinsics,
                        width,
                        height,
                        near=NEAR_PLANE_METERS,
                        minimum_in_frame_ratio=(
                            MIN_RECOGNIZABLE_PROJECTED_IN_FRAME_RATIO
                        ),
                        minimum_area_fraction=(
                            MIN_RECOGNIZABLE_PROJECTED_AREA_FRACTION
                        ),
                    )
                )
                maximum_in_frame_ratios[object_index] = max(
                    maximum_in_frame_ratios[object_index], in_frame_ratio
                )
                maximum_area_fractions[object_index] = max(
                    maximum_area_fractions[object_index], area_fraction
                )
                center_region = projected_center_region(
                    corners_camera, intrinsics, width, height
                )
                center_regions[object_index].append(
                    center_region
                    if segments
                    else None
                )
                camera_distances[object_index].append(
                    float(np.linalg.norm(corners_camera.mean(axis=0)))
                    if segments
                    else None
                )
                maximum_ratios[object_index] = max(maximum_ratios[object_index], ratio)
                visible_samples[object_index] += sample_count
                if not segments:
                    continue
                visible_frames[object_index].append(frame_index)
                if (
                    recognizable_geometry
                    and ratio >= MIN_RECOGNIZABLE_DEPTH_SUPPORT_RATIO
                ):
                    recognizable_frames[object_index].append(frame_index)
                if first_regions[object_index] is None:
                    if center_region is not None:
                        first_regions[object_index] = center_region
                        first_region_bases[object_index] = "projected-3d-box-center"
                    else:
                        first_regions[object_index] = visible_segment_region(
                            segments, width, height
                        )
                        first_region_bases[object_index] = "visible-box-edge-support"

        observations = []
        for index, (obj, box) in enumerate(zip(objects, boxes)):
            uid = obj.get("uid")
            label = obj.get("label")
            if not isinstance(uid, str) or not uid or not isinstance(label, str) or not label:
                raise ValueError(f"annotation[{index}] lacks a stable uid/label")
            observations.append(
                ObjectObservation(
                    annotation_index=index,
                    annotation=obj,
                    box=box,
                    segments_by_frame=tuple(segments_by_object[index]),
                    visible_frame_indices=tuple(visible_frames[index]),
                    recognizable_frame_indices=tuple(recognizable_frames[index]),
                    first_visible_region=first_regions[index] or "unknown",
                    first_visible_region_basis=(
                        first_region_bases[index] or "unknown"
                    ),
                    center_regions_by_frame=tuple(center_regions[index]),
                    camera_distances_by_frame=tuple(camera_distances[index]),
                    maximum_visible_edge_ratio=maximum_ratios[index],
                    maximum_projected_box_in_frame_ratio=(
                        maximum_in_frame_ratios[index]
                    ),
                    maximum_projected_box_area_fraction=(
                        maximum_area_fractions[index]
                    ),
                    visible_edge_sample_count=visible_samples[index],
                )
            )
        return observations, max_pose_delta

    @staticmethod
    def _eligibility(
        observations: list[ObjectObservation], frame_count: int
    ) -> tuple[list[GroundedObject], Counter]:
        counts: Counter = Counter()
        candidate_observations = []
        visible_label_counts = Counter(
            observation.label
            for observation in observations
            if observation.label in LABEL_NAMES and observation.visible_frame_indices
        )
        for observation in observations:
            if observation.label not in LABEL_NAMES:
                counts["excluded_unsupported_category"] += 1
            elif (
                frame_count < MIN_VISIBLE_FRAMES
                or len(observation.visible_frame_indices)
                < max(
                    MIN_VISIBLE_FRAMES,
                    math.ceil(frame_count * MIN_VISIBLE_FRAME_FRACTION),
                )
            ):
                counts["excluded_low_visibility"] += 1
            elif (
                observation.maximum_visible_edge_ratio
                < MIN_MAXIMUM_VISIBLE_EDGE_RATIO
            ):
                counts["excluded_incomplete_box"] += 1
            elif len(observation.recognizable_frame_indices) < MIN_RECOGNIZABLE_FRAMES:
                counts["excluded_unrecognizable_object"] += 1
            else:
                candidate_observations.append(observation)
        eligible: list[GroundedObject] = []
        for observation in candidate_observations:
            name = LABEL_NAMES[observation.label]
            same_label_visible_instance_count = visible_label_counts[observation.label]
            if same_label_visible_instance_count != 1:
                counts["excluded_ambiguous_label"] += 1
                continue
            eligible.append(
                GroundedObject(
                    observation=observation,
                    selection_phrase=(
                        f"the {name} that is the only visible {name} in this clip"
                    ),
                    prompt_description_policy="unique-visible-category",
                    disambiguation_frame_index=observation.visible_frame_indices[0],
                    same_label_visible_instance_count=same_label_visible_instance_count,
                )
            )
        eligible.sort(key=lambda item: item.observation.annotation_index)
        return eligible, counts

    def analyze_segment(
        self, candidate: Candidate, extracted: Path, segment_index: int
    ) -> SegmentAnalysis:
        if segment_index < 0 or segment_index >= 1000:
            raise ValueError("segment_index must be in [0, 999]")
        rgb_all, depth_dir, intrinsics_dir, trajectory, annotation_path = (
            self._capture_assets(extracted, candidate.video_id)
        )
        start = segment_index * SEGMENT_FRAME_LIMIT
        if start >= len(rgb_all):
            raise StopIteration(f"no segment {segment_index} for {candidate.video_id}")
        selected = rgb_all[start : start + SEGMENT_FRAME_LIMIT]
        if len(selected) < MIN_SEGMENT_FRAMES:
            raise ShortTailSegment(len(selected))
        selected_timestamps = np.asarray(
            [frame_timestamp(path) for path in selected], dtype=np.float64
        )
        median_frame_interval = float(np.median(np.diff(selected_timestamps)))
        if (
            not np.isfinite(median_frame_interval)
            or abs(median_frame_interval - SOURCE_MEDIAN_FRAME_INTERVAL_SECONDS)
            > SOURCE_MEDIAN_FRAME_INTERVAL_TOLERANCE_SECONDS
        ):
            raise ValueError(
                f"source RGB timing is not compatible with frozen {FPS} FPS output: "
                f"median interval {median_frame_interval:.9f}s"
            )
        pose_rows = sorted(
            (
                parse_pose(line)
                for line in trajectory.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ),
            key=lambda row: row[0],
        )
        pose_times = [row[0] for row in pose_rows]
        if not pose_rows or any(later <= earlier for earlier, later in pairwise(pose_times)):
            raise ValueError(f"invalid trajectory for {candidate.video_id}")
        poses = [row[1] for row in pose_rows]
        objects = json.loads(annotation_path.read_text(encoding="utf-8")).get("data")
        if not isinstance(objects, list):
            raise ValueError(f"invalid 3DOD annotation for {candidate.video_id}")
        if not objects:
            return SegmentAnalysis(
                rgb_all=tuple(rgb_all),
                selected=tuple(selected),
                objects=(),
                eligible=(),
                counts=Counter(excluded_no_3dod_objects=1),
                max_pose_delta=0.0,
                source_median_frame_interval_seconds=median_frame_interval,
            )
        observations, max_pose_delta = self._observe_objects(
            candidate,
            selected,
            depth_dir,
            intrinsics_dir,
            pose_times,
            poses,
            objects,
        )
        eligible, counts = self._eligibility(observations, len(selected))
        counts["eligible"] = len(eligible)
        return SegmentAnalysis(
            rgb_all=tuple(rgb_all),
            selected=tuple(selected),
            objects=tuple(objects),
            eligible=tuple(eligible),
            counts=counts,
            max_pose_delta=max_pose_delta,
            source_median_frame_interval_seconds=median_frame_interval,
        )

    def generate_segment(
        self,
        candidate: Candidate,
        extracted: Path,
        segment_index: int,
        *,
        remaining: int | None = None,
        requested_uids: set[str] | None = None,
        dataset_indices: dict[str, int] | None = None,
    ) -> tuple[list[tuple[Path, bool]], Counter, set[str]]:
        analysis = self.analyze_segment(candidate, extracted, segment_index)
        rgb_all = list(analysis.rgb_all)
        selected = list(analysis.selected)
        objects = list(analysis.objects)
        eligible = list(analysis.eligible)
        counts = analysis.counts
        max_pose_delta = analysis.max_pose_delta
        source_median_frame_interval_seconds = (
            analysis.source_median_frame_interval_seconds
        )
        start = segment_index * SEGMENT_FRAME_LIMIT
        if requested_uids is not None:
            eligible = [item for item in eligible if item.observation.uid in requested_uids]
        if remaining is not None:
            eligible = eligible[:remaining]
        matched = {item.observation.uid for item in eligible}
        results: list[tuple[Path, bool]] = []

        with tempfile.TemporaryDirectory(prefix=f"{TASK_ID}-{candidate.video_id}-segment-") as name:
            temporary = Path(name)
            input_path = temporary / "input_video.mp4"
            input_media = encode(selected, input_path, FPS)
            for grounded in eligible:
                observation = grounded.observation
                if dataset_indices is None or observation.uid not in dataset_indices:
                    raise ValueError("eligible object lacks a frozen dataset index")
                sample_number = dataset_indices[observation.uid]
                sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_number:09d}"
                target_frames = temporary / f"target-{observation.annotation_index:02d}"
                target_frames.mkdir()
                modified_pixels = 0
                rendered_edge_runs = 0
                for frame_index, rgb_path in enumerate(selected):
                    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"unreadable RGB frame: {rgb_path}")
                    target = image.copy()
                    segments = observation.segments_by_frame[frame_index]
                    for first, second in segments:
                        cv2.line(
                            target,
                            first,
                            second,
                            tuple(reversed(BOX_COLOR_RGB)),
                            BOX_LINE_THICKNESS_PIXELS,
                            lineType=cv2.LINE_AA,
                        )
                    changed = np.any(target != image, axis=2)
                    if bool(segments) != bool(np.any(changed)):
                        raise ValueError("rendered visibility and changed pixels disagree")
                    modified_pixels += int(changed.sum())
                    rendered_edge_runs += len(segments)
                    target_file = target_frames / f"{frame_index:06d}.png"
                    if not cv2.imwrite(str(target_file), target):
                        raise RuntimeError(f"failed to write target frame {frame_index}")
                if modified_pixels <= 0:
                    raise ValueError(f"eligible object {observation.uid} produced an empty target")
                target_path = temporary / f"target-{observation.annotation_index:02d}.mp4"
                target_media = encode(sorted(target_frames.glob("*.png")), target_path, FPS)
                if input_media != target_media:
                    raise ValueError("input/target timing or geometry mismatch")
                prompt = prompt_for(grounded.selection_phrase)
                obb = observation.annotation["segments"]["obbAligned"]
                optional = {
                    "source_visit_id": candidate.visit_id,
                    "source_total_frame_count": len(rgb_all),
                    "segment_index": segment_index,
                    "segment_start_frame": start,
                    "segment_end_frame": start + len(selected),
                    "segment_duration_seconds": round(len(selected) / FPS, 6),
                    "source_median_frame_interval_seconds": round(
                        source_median_frame_interval_seconds, 9
                    ),
                    "source_estimated_fps": round(
                        1.0 / source_median_frame_interval_seconds, 6
                    ),
                    "annotation_object_count": len(objects),
                    "selected_object": {
                        "annotation_index": observation.annotation_index,
                        "uid": observation.uid,
                        "label": observation.label,
                        "object_id": observation.annotation.get("objectId"),
                        "obb_aligned": obb,
                    },
                    "prompt_description_policy": grounded.prompt_description_policy,
                    "prompt_selection_phrase": grounded.selection_phrase,
                    "disambiguation_frame_index": grounded.disambiguation_frame_index,
                    "first_visible_region": observation.first_visible_region,
                    "first_visible_region_basis": (
                        observation.first_visible_region_basis
                    ),
                    "same_label_visible_instance_count": (
                        grounded.same_label_visible_instance_count
                    ),
                    "minimum_visible_frames": min(MIN_VISIBLE_FRAMES, len(selected)),
                    "minimum_visible_frame_fraction": MIN_VISIBLE_FRAME_FRACTION,
                    "minimum_maximum_visible_edge_ratio": (
                        MIN_MAXIMUM_VISIBLE_EDGE_RATIO
                    ),
                    "minimum_recognizable_frames": MIN_RECOGNIZABLE_FRAMES,
                    "minimum_recognizable_projected_in_frame_ratio": (
                        MIN_RECOGNIZABLE_PROJECTED_IN_FRAME_RATIO
                    ),
                    "minimum_recognizable_projected_area_fraction": (
                        MIN_RECOGNIZABLE_PROJECTED_AREA_FRACTION
                    ),
                    "minimum_recognizable_depth_support_ratio": (
                        MIN_RECOGNIZABLE_DEPTH_SUPPORT_RATIO
                    ),
                    "eligible_label_names": dict(sorted(LABEL_NAMES.items())),
                    "visible_frame_count": len(observation.visible_frame_indices),
                    "visible_frame_indices": list(observation.visible_frame_indices),
                    "recognizable_frame_count": len(
                        observation.recognizable_frame_indices
                    ),
                    "recognizable_frame_indices": list(
                        observation.recognizable_frame_indices
                    ),
                    "rendered_edge_run_count": rendered_edge_runs,
                    "modified_pixel_count_before_encoding": modified_pixels,
                    "maximum_visible_edge_ratio": round(
                        observation.maximum_visible_edge_ratio, 9
                    ),
                    "maximum_projected_box_in_frame_ratio": round(
                        observation.maximum_projected_box_in_frame_ratio, 9
                    ),
                    "maximum_projected_box_area_fraction": round(
                        observation.maximum_projected_box_area_fraction, 9
                    ),
                    "visible_edge_sample_count": observation.visible_edge_sample_count,
                    "max_pose_time_delta_seconds": round(max_pose_delta, 9),
                    "box_color_rgb": list(BOX_COLOR_RGB),
                    "box_line_thickness_pixels": BOX_LINE_THICKNESS_PIXELS,
                    "near_plane_meters": NEAR_PLANE_METERS,
                    "depth_absolute_tolerance_meters": DEPTH_ABSOLUTE_TOLERANCE_METERS,
                    "depth_relative_tolerance": DEPTH_RELATIVE_TOLERANCE,
                    "minimum_visible_edge_ratio": MIN_VISIBLE_EDGE_RATIO,
                    "minimum_visible_edge_samples": MIN_VISIBLE_EDGE_SAMPLES,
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
                        "sample_id": (
                            f"{candidate.video_id}#segment-{segment_index:04d}#uid-{observation.uid}"
                        ),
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
                metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                results.append(
                    publish_sample(
                        self.output,
                        sample_id,
                        input_path,
                        target_path,
                        prompt,
                        metadata,
                        self.commit,
                    )
                )
        return results, counts, matched

    @staticmethod
    def _inventory_policy() -> dict:
        return {
            "eligibility_policy_version": ELIGIBILITY_POLICY_VERSION,
            "segment_frame_limit": SEGMENT_FRAME_LIMIT,
            "fps": FPS,
            "source_median_frame_interval_seconds": (
                SOURCE_MEDIAN_FRAME_INTERVAL_SECONDS
            ),
            "source_median_frame_interval_tolerance_seconds": (
                SOURCE_MEDIAN_FRAME_INTERVAL_TOLERANCE_SECONDS
            ),
            "minimum_segment_frames": MIN_SEGMENT_FRAMES,
            "minimum_visible_frames": MIN_VISIBLE_FRAMES,
            "minimum_visible_edge_ratio": MIN_VISIBLE_EDGE_RATIO,
            "minimum_visible_edge_samples": MIN_VISIBLE_EDGE_SAMPLES,
            "minimum_visible_frame_fraction": MIN_VISIBLE_FRAME_FRACTION,
            "minimum_maximum_visible_edge_ratio": MIN_MAXIMUM_VISIBLE_EDGE_RATIO,
            "minimum_recognizable_frames": MIN_RECOGNIZABLE_FRAMES,
            "minimum_recognizable_projected_in_frame_ratio": (
                MIN_RECOGNIZABLE_PROJECTED_IN_FRAME_RATIO
            ),
            "minimum_recognizable_projected_area_fraction": (
                MIN_RECOGNIZABLE_PROJECTED_AREA_FRACTION
            ),
            "minimum_recognizable_depth_support_ratio": (
                MIN_RECOGNIZABLE_DEPTH_SUPPORT_RATIO
            ),
            "supported_label_names": dict(sorted(LABEL_NAMES.items())),
        }

    @staticmethod
    def _canonical_digest(payload: dict) -> str:
        return hashlib.sha256(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _write_json_once(path: Path, payload: dict) -> None:
        content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"refusing to overwrite a different inventory file: {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}-",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        try:
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def build_inventory(
        self,
        output_directory: Path,
        *,
        num_sources: int | None = None,
        source_start: int | None = None,
        source_end: int | None = None,
        finalize: bool = True,
    ) -> dict:
        """Build a resumable eligibility census without encoding or publishing videos."""
        candidates = self.candidates()
        if num_sources is not None and (source_start is not None or source_end is not None):
            raise ValueError("--num-sources and source range are mutually exclusive")
        if num_sources is not None:
            if num_sources <= 0:
                raise ValueError("--num-sources must be positive")
            candidates = candidates[:num_sources]
        elif source_start is not None or source_end is not None:
            start = 0 if source_start is None else source_start
            end = len(candidates) if source_end is None else source_end
            if start < 0 or end <= start or end > len(candidates):
                raise ValueError("source range must satisfy 0 <= start < end <= source count")
            candidates = candidates[start:end]
        policy = self._inventory_policy()
        policy_digest = self._canonical_digest(policy)
        shard_root = output_directory / "captures"
        shards = []

        for candidate in candidates:
            shard_path = shard_root / f"{candidate.index:04d}_{candidate.video_id}.json"
            if shard_path.exists():
                shard = json.loads(shard_path.read_text(encoding="utf-8"))
                expected = {
                    "schema_version": "task263-capture-eligibility/1",
                    "manifest_index": candidate.index,
                    "video_id": candidate.video_id,
                    "source_uri": candidate.source_uri,
                    "source_etag": candidate.etag,
                    "source_bytes": candidate.content_length,
                    "policy_digest": policy_digest,
                }
                if any(shard.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"stale or mismatched inventory shard: {shard_path}")
                frozen = dict(shard)
                observed_digest = frozen.pop("shard_digest", None)
                if observed_digest != self._canonical_digest(frozen):
                    raise ValueError(f"invalid inventory shard digest: {shard_path}")
                shards.append(shard)
                continue

            archive = None
            downloaded = False
            try:
                archive, downloaded = obtain_archive(
                    candidate, self.archives, self.download_raw
                )
                with tempfile.TemporaryDirectory(
                    prefix=f"{TASK_ID}-{candidate.video_id}-inventory-"
                ) as extracted_name:
                    extracted = Path(extracted_name) / "source"
                    safe_extract(archive, extracted)
                    entries = []
                    counts: Counter = Counter(segments=0, annotated_objects=0)
                    segment_index = 0
                    while True:
                        try:
                            analysis = self.analyze_segment(
                                candidate, extracted, segment_index
                            )
                        except ShortTailSegment as short_tail:
                            counts["excluded_short_tail_segments"] += 1
                            counts["excluded_short_tail_frames"] += short_tail.frame_count
                            break
                        except StopIteration:
                            break
                        counts["segments"] += 1
                        counts["annotated_objects"] += len(analysis.objects)
                        for key, value in analysis.counts.items():
                            counts[key] += value
                        for grounded in analysis.eligible:
                            observation = grounded.observation
                            source_coordinate_number = self._source_coordinate_number(
                                candidate,
                                segment_index,
                                observation.annotation_index,
                            )
                            entries.append(
                                {
                                    "sample_id": (
                                        f"{TASK_ID}_{TASK_NAME}_{source_coordinate_number:09d}"
                                    ),
                                    "source_coordinate_id": (
                                        f"{TASK_ID}_{TASK_NAME}_{source_coordinate_number:09d}"
                                    ),
                                    "video_id": candidate.video_id,
                                    "visit_id": candidate.visit_id,
                                    "split": candidate.split,
                                    "segment_index": segment_index,
                                    "segment_frame_count": len(analysis.selected),
                                    "segment_start_frame": (
                                        segment_index * SEGMENT_FRAME_LIMIT
                                    ),
                                    "source_total_frame_count": len(analysis.rgb_all),
                                    "source_median_frame_interval_seconds": round(
                                        analysis.source_median_frame_interval_seconds,
                                        9,
                                    ),
                                    "annotation_index": observation.annotation_index,
                                    "uid": observation.uid,
                                    "label": observation.label,
                                    "prompt_selection_phrase": grounded.selection_phrase,
                                    "prompt_description_policy": (
                                        grounded.prompt_description_policy
                                    ),
                                    "disambiguation_frame_index": (
                                        grounded.disambiguation_frame_index
                                    ),
                                    "same_label_visible_instance_count": (
                                        grounded.same_label_visible_instance_count
                                    ),
                                    "first_visible_region": (
                                        observation.first_visible_region
                                    ),
                                    "first_visible_region_basis": (
                                        observation.first_visible_region_basis
                                    ),
                                    "visible_frame_count": len(
                                        observation.visible_frame_indices
                                    ),
                                    "visible_frame_fraction": round(
                                        len(observation.visible_frame_indices)
                                        / len(analysis.selected),
                                        9,
                                    ),
                                    "recognizable_frame_count": len(
                                        observation.recognizable_frame_indices
                                    ),
                                    "recognizable_frame_fraction": round(
                                        len(observation.recognizable_frame_indices)
                                        / len(analysis.selected),
                                        9,
                                    ),
                                    "maximum_visible_edge_ratio": round(
                                        observation.maximum_visible_edge_ratio, 9
                                    ),
                                    "maximum_projected_box_in_frame_ratio": round(
                                        observation.maximum_projected_box_in_frame_ratio,
                                        9,
                                    ),
                                    "maximum_projected_box_area_fraction": round(
                                        observation.maximum_projected_box_area_fraction,
                                        9,
                                    ),
                                    "max_pose_time_delta_seconds": round(
                                        analysis.max_pose_delta, 9
                                    ),
                                }
                            )
                        segment_index += 1
                    if counts["segments"] == 0:
                        counts["excluded_captures_no_retained_segments"] = 1
                    elif counts["annotated_objects"] == 0:
                        counts["excluded_captures_no_3dod_objects"] = 1
            finally:
                if downloaded and archive is not None:
                    archive.unlink(missing_ok=True)

            shard = {
                "schema_version": "task263-capture-eligibility/1",
                "manifest_index": candidate.index,
                "video_id": candidate.video_id,
                "visit_id": candidate.visit_id,
                "split": candidate.split,
                "source_uri": candidate.source_uri,
                "source_etag": candidate.etag,
                "source_bytes": candidate.content_length,
                "policy_digest": policy_digest,
                "counts": dict(sorted(counts.items())),
                "eligible_candidates": entries,
            }
            shard["shard_digest"] = self._canonical_digest(shard)
            self._write_json_once(shard_path, shard)
            shards.append(shard)

        if not finalize:
            return {
                "schema_version": "task263-inventory-shards/1",
                "policy_digest": policy_digest,
                "counts": {"captures": len(shards)},
                "shard_digests": [shard["shard_digest"] for shard in shards],
            }
        return self._aggregate_inventory(output_directory, candidates)

    def _aggregate_inventory(
        self, output_directory: Path, candidates: list[Candidate]
    ) -> dict:
        policy = self._inventory_policy()
        policy_digest = self._canonical_digest(policy)
        shards = []
        for candidate in candidates:
            shard_path = (
                output_directory
                / "captures"
                / f"{candidate.index:04d}_{candidate.video_id}.json"
            )
            if not shard_path.is_file():
                raise ValueError(f"missing inventory shard: {shard_path}")
            shard = json.loads(shard_path.read_text(encoding="utf-8"))
            frozen = dict(shard)
            observed_digest = frozen.pop("shard_digest", None)
            if (
                shard.get("manifest_index") != candidate.index
                or shard.get("video_id") != candidate.video_id
                or shard.get("source_uri") != candidate.source_uri
                or shard.get("source_etag") != candidate.etag
                or shard.get("source_bytes") != candidate.content_length
                or shard.get("policy_digest") != policy_digest
                or observed_digest != self._canonical_digest(frozen)
            ):
                raise ValueError(f"invalid inventory shard: {shard_path}")
            shards.append(shard)

        totals: Counter = Counter(captures=len(shards))
        eligible_candidates = []
        shard_digests = []
        for shard in shards:
            for key, value in shard["counts"].items():
                totals[key] += int(value)
            eligible_candidates.extend(shard["eligible_candidates"])
            shard_digests.append(shard["shard_digest"])
        if eligible_candidates != sorted(
            eligible_candidates,
            key=lambda item: (
                item["source_coordinate_id"],
                item["video_id"],
                item["uid"],
            ),
        ):
            raise ValueError("inventory candidates are not in canonical order")
        source_coordinates = [item.get("source_coordinate_id") for item in eligible_candidates]
        selectors = [
            (item.get("video_id"), item.get("segment_index"), item.get("uid"))
            for item in eligible_candidates
        ]
        if (
            any(not value for value in source_coordinates)
            or len(source_coordinates) != len(set(source_coordinates))
            or len(selectors) != len(set(selectors))
        ):
            raise ValueError("inventory candidate identity is missing or duplicated")
        totals["eligible_candidates"] = len(eligible_candidates)
        source_payload = {
            "schema_version": "task263-eligibility-inventory/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "source_manifest_uri": MANIFEST_URI,
            "source_capture_count": len(shards),
            "policy": policy,
            "policy_digest": policy_digest,
            "shard_digests": shard_digests,
            "counts": dict(sorted(totals.items())),
            "eligible_candidates": eligible_candidates,
        }
        source_payload["inventory_digest"] = self._canonical_digest(source_payload)
        self._write_json_once(
            output_directory / "source_inventory.json", source_payload
        )

        continuous_candidates = [dict(item) for item in eligible_candidates]
        for dataset_index, item in enumerate(continuous_candidates):
            item["dataset_index"] = dataset_index
            item["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{dataset_index:09d}"
        payload = {
            "schema_version": "task263-eligibility-inventory/2",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "source_manifest_uri": MANIFEST_URI,
            "source_capture_count": len(shards),
            "policy": policy,
            "policy_digest": policy_digest,
            "source_inventory_digest": source_payload["inventory_digest"],
            "shard_digests": shard_digests,
            "counts": dict(sorted(totals.items())),
            "eligible_candidates": continuous_candidates,
        }
        payload["inventory_digest"] = self._canonical_digest(payload)
        self._write_json_once(output_directory / "inventory.json", payload)
        return payload

    def finalize_inventory(self, output_directory: Path) -> dict:
        """Seal the complete 1,000-capture inventory after disjoint workers finish."""
        return self._aggregate_inventory(output_directory, self.candidates())

    def run(
        self,
        num_samples: int | None = None,
        source_objects: list[tuple[str, int, str]] | None = None,
    ) -> dict[str, int]:
        if num_samples is not None and num_samples <= 0:
            raise ValueError("--num-samples must be positive")
        if num_samples is not None and source_objects:
            raise ValueError("--num-samples and --source-objects are mutually exclusive")
        if source_objects is not None:
            if not source_objects or len(source_objects) != len(set(source_objects)):
                raise ValueError("--source-objects must contain unique selectors")
            if any(not video_id or segment < 0 or segment >= 1000 or not uid for video_id, segment, uid in source_objects):
                raise ValueError("--source-objects contains an invalid selector")
        inventory = self._generation_inventory()
        inventory_by_selector = {
            (entry["video_id"], entry["segment_index"], entry["uid"]): entry
            for entry in inventory
        }
        requested_selectors = set(source_objects or [])
        if requested_selectors:
            missing = sorted(requested_selectors - set(inventory_by_selector))
            if missing:
                raise ValueError(f"requested source objects are not eligible: {missing}")
            selected_entries = [
                entry
                for entry in inventory
                if (entry["video_id"], entry["segment_index"], entry["uid"])
                in requested_selectors
            ]
        elif num_samples is not None:
            selected_entries = inventory[:num_samples]
        else:
            selected_entries = inventory
        if num_samples is not None and len(selected_entries) != num_samples:
            raise ValueError(
                f"eligible source exhausted after {len(selected_entries)} of {num_samples} samples"
            )
        selectors = {
            (entry["video_id"], entry["segment_index"], entry["uid"])
            for entry in selected_entries
        }
        by_video: dict[str, dict[int, dict[str, int]]] = {}
        for entry in selected_entries:
            by_video.setdefault(entry["video_id"], {}).setdefault(
                entry["segment_index"], {}
            )[entry["uid"]] = entry["dataset_index"]

        candidates = self.candidates()
        known = {candidate.video_id for candidate in candidates}
        missing_videos = sorted(set(by_video) - known)
        if missing_videos:
            raise ValueError(f"unknown source IDs: {missing_videos}")
        candidates = [candidate for candidate in candidates if candidate.video_id in by_video]

        counts: Counter = Counter(
            processed=0, skipped=0, failed=0, selected=0, segments_scanned=0
        )
        matched_selectors: set[tuple[str, int, str]] = set()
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
                    segment_indices = sorted(by_video[candidate.video_id])
                    ordinal = 0
                    while ordinal < len(segment_indices):
                        segment_index = segment_indices[ordinal]
                        dataset_indices = by_video[candidate.video_id][segment_index]
                        requested_uids = set(dataset_indices)
                        try:
                            outputs, observed, matched = self.generate_segment(
                                candidate,
                                extracted,
                                segment_index,
                                requested_uids=requested_uids,
                                dataset_indices=dataset_indices,
                            )
                        except StopIteration:
                            if segment_indices is not None:
                                raise ValueError(
                                    f"requested segment {segment_index} is absent for {candidate.video_id}"
                                )
                            break
                        counts["segments_scanned"] += 1
                        for key, value in observed.items():
                            counts[key] += value
                        for _, skipped in outputs:
                            counts["skipped" if skipped else "processed"] += 1
                        counts["selected"] += len(outputs)
                        matched_selectors.update(
                            (candidate.video_id, segment_index, uid) for uid in matched
                        )
                        ordinal += 1
            except Exception:
                counts["failed"] += 1
                raise
            finally:
                if downloaded and archive is not None:
                    archive.unlink(missing_ok=True)
        missing_selectors = sorted(selectors - matched_selectors)
        if missing_selectors:
            raise ValueError(f"requested source objects are not eligible: {missing_selectors}")
        if counts["selected"] != len(selected_entries):
            raise ValueError(
                f"selected {counts['selected']} of {len(selected_entries)} frozen candidates"
            )
        return dict(sorted(counts.items()))
