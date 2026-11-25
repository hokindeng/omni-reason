"""Content-aware, fail-closed target-camera selection for Task_334.

The NumPy NMS and output-grid decoding are adapted from the Apache-2.0 YOLOX
inference utilities, Copyright (c) Megvii, Inc. and its affiliates.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import onnxruntime

from .camera import camera_position, describe_segment
from .candidates import Candidate, ShotSegment, validate_candidate
from .config import (
    CAMERAS,
    INPUT_HIGH_VISIBLE_MOTION_P75,
    MAX_TARGET_QUALITY_SCORE_DELTA,
    MAX_CENTER_DRIFT,
    MAX_ELEVATION_PERCENTILE,
    MAX_HORIZONTAL_CENTER_OFFSET,
    MAX_SUBJECT_HEIGHT_RATIO,
    MAX_VERTICAL_CENTER,
    MIN_DETECTION_RATE,
    MIN_CUT_ELEVATION_DELTA,
    MIN_CUT_HEIGHT_DELTA,
    MIN_CUT_MOTION_DELTA,
    MIN_FULL_FRAME_LIMITED_Y_MEAN,
    MIN_HORIZONTAL_SAFE_MARGIN,
    MIN_PERFORMER_ROI_LIMITED_Y_MEAN,
    MIN_SHOT_ELEVATION_DELTA,
    MIN_SHOT_HEIGHT_DELTA,
    MIN_SHOT_MOTION_DELTA,
    MIN_SHOT_QUALITY_GAIN,
    MIN_SUBJECT_HEIGHT_RATIO,
    MIN_VERTICAL_CENTER,
    MIN_VERTICAL_SAFE_MARGIN,
    MIN_TARGET_INPUT_MOTION_RATIO,
    MIN_VISIBLE_MOTION_P75,
    PERSON_DETECTOR_INPUT_SIZE,
    PERSON_DETECTOR_NAME,
    PERSON_DETECTOR_SHA256,
    PERSON_NMS_THRESHOLD,
    PERSON_SCORE_THRESHOLD,
)
from .visual import VideoVisualAnalyzer


class IneligibleCandidateError(ValueError):
    """Raised when no human-acceptable distinct target-camera plan exists."""


@dataclass(frozen=True)
class PersonBox:
    confidence: float
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2.0

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []
    left, top, right, bottom = boxes.T
    areas = np.maximum(0.0, right - left) * np.maximum(0.0, bottom - top)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        intersection_left = np.maximum(left[index], left[order[1:]])
        intersection_top = np.maximum(top[index], top[order[1:]])
        intersection_right = np.minimum(right[index], right[order[1:]])
        intersection_bottom = np.minimum(bottom[index], bottom[order[1:]])
        width = np.maximum(0.0, intersection_right - intersection_left)
        height = np.maximum(0.0, intersection_bottom - intersection_top)
        intersection = width * height
        union = areas[index] + areas[order[1:]] - intersection
        overlap = intersection / np.maximum(union, 1e-12)
        order = order[np.where(overlap <= threshold)[0] + 1]
    return keep


def _postprocess(raw: np.ndarray) -> np.ndarray:
    grids: list[np.ndarray] = []
    strides: list[np.ndarray] = []
    size = PERSON_DETECTOR_INPUT_SIZE
    for stride in (8, 16, 32):
        height = size // stride
        width = size // stride
        x_grid, y_grid = np.meshgrid(np.arange(width), np.arange(height))
        grid = np.stack((x_grid, y_grid), axis=2).reshape(1, -1, 2)
        grids.append(grid)
        strides.append(np.full((*grid.shape[:2], 1), stride))
    grid = np.concatenate(grids, axis=1)
    expanded_stride = np.concatenate(strides, axis=1)
    result = raw.copy()
    result[..., :2] = (result[..., :2] + grid) * expanded_stride
    result[..., 2:4] = np.exp(result[..., 2:4]) * expanded_stride
    return result


class YoloXPersonDetector:
    """Pinned YOLOX-Nano person detector with deterministic NumPy post-processing."""

    def __init__(self, model_path: Path):
        if not model_path.is_file():
            raise ValueError(f"person detector model is missing: {model_path}")
        observed_sha256 = _sha256(model_path)
        if observed_sha256 != PERSON_DETECTOR_SHA256:
            raise ValueError(
                "person detector SHA256 mismatch: "
                f"expected {PERSON_DETECTOR_SHA256}, observed {observed_sha256}"
            )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        model_input = self._session.get_inputs()[0]
        if model_input.shape != [1, 3, 416, 416]:
            raise ValueError(f"unexpected YOLOX model input: {model_input.shape}")
        self._input_name = model_input.name

    def _detect_frame(self, frame: np.ndarray) -> PersonBox | None:
        tensor = np.ascontiguousarray(
            frame.transpose(2, 0, 1)[None, ...], dtype=np.float32
        )
        raw = self._session.run(None, {self._input_name: tensor})[0]
        predictions = _postprocess(raw)[0]
        boxes = predictions[:, :4]
        scores = predictions[:, 4] * predictions[:, 5]
        valid = scores >= PERSON_SCORE_THRESHOLD
        if not np.any(valid):
            return None
        boxes = boxes[valid]
        scores = scores[valid]
        corners = np.empty_like(boxes)
        corners[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        corners[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        corners[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
        corners[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
        keep = _nms(corners, scores, PERSON_NMS_THRESHOLD)
        if not keep:
            return None
        size = float(PERSON_DETECTOR_INPUT_SIZE)
        ranked = max(
            keep,
            key=lambda index: float(scores[index])
            * math.sqrt(
                max(0.0, float(corners[index, 2] - corners[index, 0]))
                * max(0.0, float(corners[index, 3] - corners[index, 1]))
            ),
        )
        left, top, right, bottom = np.clip(corners[ranked] / size, 0.0, 1.0)
        return PersonBox(
            confidence=float(scores[ranked]),
            left=float(left),
            top=float(top),
            right=float(right),
            bottom=float(bottom),
        )

    @lru_cache(maxsize=32)
    def _detect_video_cached(
        self, video_path_text: str, frame_indices: tuple[int, ...]
    ) -> tuple[tuple[int, PersonBox | None], ...]:
        video_path = Path(video_path_text)
        if not frame_indices or tuple(sorted(set(frame_indices))) != frame_indices:
            raise ValueError("frame indices must be non-empty, sorted, and unique")
        expression = "+".join(f"eq(n\\,{index})" for index in frame_indices)
        size = PERSON_DETECTOR_INPUT_SIZE
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"select={expression},scale={size}:{size}:flags=bilinear",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(frame_indices)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        process = subprocess.run(command, check=True, capture_output=True)
        frame_bytes = size * size * 3
        expected_bytes = frame_bytes * len(frame_indices)
        if len(process.stdout) != expected_bytes:
            raise ValueError(
                f"decoded anchor-frame size mismatch for {video_path}: "
                f"expected {expected_bytes}, observed {len(process.stdout)}"
            )
        frames = np.frombuffer(process.stdout, dtype=np.uint8).reshape(
            len(frame_indices), size, size, 3
        )
        return tuple(
            (frame_index, self._detect_frame(frame))
            for frame_index, frame in zip(frame_indices, frames)
        )

    def detect_video(
        self, video_path: Path, frame_indices: tuple[int, ...]
    ) -> dict[int, PersonBox | None]:
        if not frame_indices or tuple(sorted(set(frame_indices))) != frame_indices:
            raise ValueError("frame indices must be non-empty, sorted, and unique")
        return dict(self._detect_video_cached(str(video_path.resolve()), frame_indices))


def _anchor_frames(segment: ShotSegment) -> tuple[int, ...]:
    return (
        segment.start_frame,
        (segment.start_frame + segment.end_frame) // 2,
        segment.end_frame,
    )


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _shot_scale(height_ratio: float) -> str:
    if height_ratio >= 0.58:
        return "medium-full performer view"
    if height_ratio >= 0.38:
        return "balanced full-body performer view"
    return "contextual wide performer view"


def _viewpoint(elevation_percentile: float) -> str:
    if elevation_percentile <= 0.22:
        return "slightly low human-operated viewpoint"
    if elevation_percentile <= 0.48:
        return "eye-level human-operated viewpoint"
    return "gently elevated human-operated viewpoint"


def _segment_composition(
    *,
    camera: str,
    segment: ShotSegment,
    detections: dict[int, PersonBox | None],
    elevation_percentile: float,
    visual: dict[str, Any],
    trajectory: dict[str, Any],
) -> dict[str, Any]:
    anchors = _anchor_frames(segment)
    boxes = [detections[frame] for frame in anchors if detections[frame] is not None]
    detection_rate = len(boxes) / len(anchors)
    rejections: list[str] = []
    if detection_rate < MIN_DETECTION_RATE:
        rejections.append("main_performer_not_detected_at_every_anchor")

    if boxes:
        confidences = [box.confidence for box in boxes]
        heights = [box.height for box in boxes]
        centers_x = [box.center_x for box in boxes]
        centers_y = [box.center_y for box in boxes]
        left_margin = min(box.left for box in boxes)
        right_margin = min(1.0 - box.right for box in boxes)
        top_margin = min(box.top for box in boxes)
        bottom_margin = min(1.0 - box.bottom for box in boxes)
        height_ratio = _median(heights)
        center_x = _median(centers_x)
        center_y = _median(centers_y)
        center_drift = (
            max(
                math.dist(
                    (left.center_x, left.center_y), (right.center_x, right.center_y)
                )
                for left, right in zip(boxes, boxes[1:])
            )
            if len(boxes) > 1
            else 0.0
        )

        if min(left_margin, right_margin) < MIN_HORIZONTAL_SAFE_MARGIN:
            rejections.append("performer_touches_horizontal_safe_margin")
        if min(top_margin, bottom_margin) < MIN_VERTICAL_SAFE_MARGIN:
            rejections.append("performer_touches_vertical_safe_margin")
        if height_ratio < MIN_SUBJECT_HEIGHT_RATIO:
            rejections.append("performer_too_small")
        if height_ratio > MAX_SUBJECT_HEIGHT_RATIO:
            rejections.append("performer_too_large")
        if max(abs(value - 0.5) for value in centers_x) > MAX_HORIZONTAL_CENTER_OFFSET:
            rejections.append("performer_off_center_horizontally")
        if min(centers_y) < MIN_VERTICAL_CENTER or max(centers_y) > MAX_VERTICAL_CENTER:
            rejections.append("performer_off_center_vertically")
        if center_drift > MAX_CENTER_DRIFT:
            rejections.append("performer_framing_drift")
    else:
        confidences = []
        left_margin = right_margin = top_margin = bottom_margin = 0.0
        height_ratio = center_x = center_y = center_drift = 0.0

    if elevation_percentile > MAX_ELEVATION_PERCENTILE:
        rejections.append("overhead_camera_height")

    limited_y = visual["limited_range_y"]
    if float(limited_y["minimum_full_frame_mean"]) < MIN_FULL_FRAME_LIMITED_Y_MEAN:
        rejections.append("full_frame_too_dark")
    minimum_roi_y = limited_y["minimum_performer_roi_mean"]
    if (
        minimum_roi_y is not None
        and float(minimum_roi_y) < MIN_PERFORMER_ROI_LIMITED_Y_MEAN
    ):
        rejections.append("performer_roi_too_dark")
    visible_motion_score = float(visual["visible_motion"]["score"])
    if (
        str(trajectory["motion_class"]) != "locked"
        and visible_motion_score < MIN_VISIBLE_MOTION_P75
    ):
        rejections.append("described_camera_motion_not_visible")

    quality_score = (
        2.2 * abs(center_x - 0.5)
        + 1.5 * abs(center_y - 0.52)
        + 1.4 * abs(height_ratio - 0.48)
        + 1.2 * center_drift
        + 0.6 * elevation_percentile
        + (1.0 - _median(confidences) if confidences else 2.0)
    )
    frames: list[dict[str, Any]] = []
    for frame in anchors:
        box = detections[frame]
        frames.append(
            {
                "frame": frame,
                "person_box": (
                    None
                    if box is None
                    else {
                        "confidence": round(box.confidence, 6),
                        "left": round(box.left, 6),
                        "top": round(box.top, 6),
                        "right": round(box.right, 6),
                        "bottom": round(box.bottom, 6),
                    }
                ),
            }
        )
    return {
        "detector": PERSON_DETECTOR_NAME,
        "camera": camera,
        "anchor_frames": list(anchors),
        "frames": frames,
        "detection_rate": round(detection_rate, 6),
        "median_subject_height_ratio": round(height_ratio, 6),
        "median_subject_center": [round(center_x, 6), round(center_y, 6)],
        "minimum_safe_margins": {
            "left": round(left_margin, 6),
            "right": round(right_margin, 6),
            "top": round(top_margin, 6),
            "bottom": round(bottom_margin, 6),
        },
        "center_drift": round(center_drift, 6),
        "elevation_percentile": round(elevation_percentile, 6),
        "shot_scale": _shot_scale(height_ratio),
        "viewpoint": _viewpoint(elevation_percentile),
        "quality_score": round(quality_score, 6),
        "trajectory": trajectory,
        "visual": visual,
        "accepted": not rejections,
        "rejections": rejections,
    }


def _elevation_percentiles(
    extrinsics: dict[str, dict[str, str]], segment: ShotSegment
) -> dict[str, float]:
    midpoint = (segment.start_frame + segment.end_frame) // 2
    heights = {
        camera: camera_position(extrinsics, midpoint, camera)[2] for camera in CAMERAS
    }
    ordered = sorted(CAMERAS, key=lambda camera: (heights[camera], camera))
    return {camera: rank / (len(ordered) - 1) for rank, camera in enumerate(ordered)}


def _visible_motion_score(composition: dict[str, Any]) -> float:
    return float(composition["visual"]["visible_motion"]["score"])


def _shot_value(
    input_composition: dict[str, Any], target_composition: dict[str, Any]
) -> dict[str, Any]:
    quality_gain = float(input_composition["quality_score"]) - float(
        target_composition["quality_score"]
    )
    height_delta = abs(
        float(input_composition["median_subject_height_ratio"])
        - float(target_composition["median_subject_height_ratio"])
    )
    elevation_delta = abs(
        float(input_composition["elevation_percentile"])
        - float(target_composition["elevation_percentile"])
    )
    input_motion = _visible_motion_score(input_composition)
    target_motion = _visible_motion_score(target_composition)
    motion_delta = abs(input_motion - target_motion)
    reasons: list[str] = []
    if quality_gain >= MIN_SHOT_QUALITY_GAIN:
        reasons.append("improved_performer_composition")
    if height_delta >= MIN_SHOT_HEIGHT_DELTA:
        reasons.append("meaningfully_distinct_shot_scale")
    if elevation_delta >= MIN_SHOT_ELEVATION_DELTA:
        reasons.append("meaningfully_distinct_viewpoint")
    if (
        motion_delta >= MIN_SHOT_MOTION_DELTA
        and max(
            input_motion,
            target_motion,
        )
        >= MIN_VISIBLE_MOTION_P75
    ):
        reasons.append("meaningfully_distinct_visible_camera_motion")
    quality_delta = float(target_composition["quality_score"]) - float(
        input_composition["quality_score"]
    )
    rejections: list[str] = []
    if not reasons:
        rejections.append("target_shot_lacks_measurable_value")
    if quality_delta > MAX_TARGET_QUALITY_SCORE_DELTA:
        rejections.append("target_shot_materially_degrades_input_composition")
    motion_ratio: float | None = None
    if input_motion >= INPUT_HIGH_VISIBLE_MOTION_P75:
        motion_ratio = target_motion / input_motion
        if target_motion < input_motion * MIN_TARGET_INPUT_MOTION_RATIO:
            rejections.append("target_shot_materially_reduces_input_visible_motion")
    return {
        "accepted": not rejections,
        "reasons": reasons,
        "rejections": rejections,
        "target_minus_input_quality_score": round(quality_delta, 6),
        "absolute_subject_height_delta": round(height_delta, 6),
        "absolute_elevation_percentile_delta": round(elevation_delta, 6),
        "absolute_visible_motion_delta": round(motion_delta, 6),
        "target_input_visible_motion_ratio": (
            None if motion_ratio is None else round(motion_ratio, 6)
        ),
    }


def _cut_value(
    left: dict[str, Any], right: dict[str, Any], cut_before_frame: int
) -> dict[str, Any]:
    height_delta = abs(
        float(left["median_subject_height_ratio"])
        - float(right["median_subject_height_ratio"])
    )
    elevation_delta = abs(
        float(left["elevation_percentile"]) - float(right["elevation_percentile"])
    )
    motion_delta = abs(_visible_motion_score(left) - _visible_motion_score(right))
    reasons: list[str] = []
    if height_delta >= MIN_CUT_HEIGHT_DELTA:
        reasons.append("shot_scale_change")
    if elevation_delta >= MIN_CUT_ELEVATION_DELTA:
        reasons.append("viewpoint_change")
    if (
        str(left["trajectory"]["motion_class"])
        != str(right["trajectory"]["motion_class"])
        and max(_visible_motion_score(left), _visible_motion_score(right))
        >= MIN_VISIBLE_MOTION_P75
    ):
        reasons.append("visible_motion_class_change")
    if (
        motion_delta >= MIN_CUT_MOTION_DELTA
        and max(_visible_motion_score(left), _visible_motion_score(right))
        >= MIN_VISIBLE_MOTION_P75
    ):
        reasons.append("visible_motion_intensity_change")
    return {
        "cut_before_frame": cut_before_frame,
        "accepted": bool(reasons),
        "reasons": reasons,
        "absolute_subject_height_delta": round(height_delta, 6),
        "absolute_elevation_percentile_delta": round(elevation_delta, 6),
        "absolute_visible_motion_delta": round(motion_delta, 6),
    }


def _evaluate_plan(
    *,
    cameras: tuple[str, ...],
    input_compositions: tuple[dict[str, Any], ...],
    target_compositions: tuple[dict[str, Any], ...],
    cut_before_frames: tuple[int, ...],
) -> dict[str, Any]:
    shot_values = [
        _shot_value(input_composition, target_composition)
        for input_composition, target_composition in zip(
            input_compositions, target_compositions
        )
    ]
    cut_values = [
        _cut_value(left, right, cut)
        for left, right, cut in zip(
            target_compositions,
            target_compositions[1:],
            cut_before_frames,
        )
    ]
    input_motion = _median([_visible_motion_score(item) for item in input_compositions])
    target_motion = _median(
        [_visible_motion_score(item) for item in target_compositions]
    )
    target_moving_shots = sum(
        _visible_motion_score(item) >= MIN_VISIBLE_MOTION_P75
        for item in target_compositions
    )
    input_moving_shots = sum(
        _visible_motion_score(item) >= INPUT_HIGH_VISIBLE_MOTION_P75
        for item in input_compositions
    )
    reasons: list[str] = []
    if any(not item["accepted"] for item in shot_values):
        reasons.append("one_or_more_target_shots_lack_value_or_degrade_input")
    if any(not item["accepted"] for item in cut_values):
        reasons.append("one_or_more_cuts_lack_measurable_editorial_value")
    if input_motion >= INPUT_HIGH_VISIBLE_MOTION_P75:
        if target_motion < input_motion * MIN_TARGET_INPUT_MOTION_RATIO:
            reasons.append("target_materially_reduces_visible_camera_motion")
        required_moving_shots = max(1, len(target_compositions) - 1)
        if input_moving_shots >= required_moving_shots and (
            target_moving_shots < required_moving_shots
        ):
            reasons.append("target_replaces_coherent_input_motion_with_static_shots")

    base_quality = sum(float(item["quality_score"]) for item in target_compositions)
    motion_shortfall = max(0.0, input_motion - target_motion)
    objective = base_quality + 0.60 * motion_shortfall
    return {
        "cameras": list(cameras),
        "accepted": not reasons,
        "rejections": reasons,
        "objective_score": round(objective, 6),
        "input_median_visible_motion": round(input_motion, 6),
        "target_median_visible_motion": round(target_motion, 6),
        "input_high_motion_shot_count": input_moving_shots,
        "target_visible_motion_shot_count": target_moving_shots,
        "shot_values": shot_values,
        "cut_values": cut_values,
    }


def select_target_cameras(
    *,
    candidate: Candidate,
    scene_videos: Path,
    extrinsics: dict[str, dict[str, str]],
    detector: YoloXPersonDetector,
    visual_analyzer: VideoVisualAnalyzer | None = None,
) -> tuple[
    Candidate,
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    dict[str, Any],
]:
    """Choose a distinct, readable, motion-valid, editorially justified plan."""

    if visual_analyzer is None:
        visual_analyzer = VideoVisualAnalyzer()

    anchor_frames = tuple(
        sorted(
            {
                frame
                for segment in candidate.segments
                for frame in _anchor_frames(segment)
            }
        )
    )
    detections = {
        camera: detector.detect_video(scene_videos / f"{camera}.mp4", anchor_frames)
        for camera in CAMERAS
    }
    analyses: list[dict[str, dict[str, Any]]] = []
    for segment in candidate.segments:
        elevations = _elevation_percentiles(extrinsics, segment)
        segment_analyses: dict[str, dict[str, Any]] = {}
        for camera in CAMERAS:
            camera_segment = ShotSegment(camera, segment.start_frame, segment.end_frame)
            trajectory = describe_segment(extrinsics, camera_segment)
            visual = visual_analyzer.analyze_segment(
                scene_videos / f"{camera}.mp4",
                camera_segment,
                detections[camera],
            )
            segment_analyses[camera] = _segment_composition(
                camera=camera,
                segment=camera_segment,
                detections=detections[camera],
                elevation_percentile=elevations[camera],
                visual=visual,
                trajectory=trajectory,
            )
        analyses.append(segment_analyses)

    input_compositions = tuple(
        analysis[candidate.source_camera] for analysis in analyses
    )
    if any(not composition["accepted"] for composition in input_compositions):
        rejections = sorted(
            {
                rejection
                for composition in input_compositions
                for rejection in composition["rejections"]
            }
        )
        raise IneligibleCandidateError(
            f"candidate {candidate.index} input camera is unacceptable: {rejections}"
        )

    choices = [
        tuple(
            camera
            for camera in CAMERAS
            if camera != candidate.source_camera and analysis[camera]["accepted"]
        )
        for analysis in analyses
    ]
    if any(not cameras for cameras in choices):
        counts = [len(cameras) for cameras in choices]
        raise IneligibleCandidateError(
            f"candidate {candidate.index} has no acceptable camera plan: {counts}"
        )

    accepted_plans: list[dict[str, Any]] = []
    rejected_plans: list[dict[str, Any]] = []
    for cameras in itertools.product(*choices):
        if len(set(cameras)) != len(cameras):
            continue
        target_compositions = tuple(
            analysis[camera] for analysis, camera in zip(analyses, cameras)
        )
        plan = _evaluate_plan(
            cameras=tuple(cameras),
            input_compositions=input_compositions,
            target_compositions=target_compositions,
            cut_before_frames=candidate.cut_before_frames,
        )
        (accepted_plans if plan["accepted"] else rejected_plans).append(plan)
    if not accepted_plans:
        reason_counts: dict[str, int] = {}
        for plan in rejected_plans:
            for reason in plan["rejections"]:
                reason_counts[str(reason)] = reason_counts.get(str(reason), 0) + 1
        raise IneligibleCandidateError(
            f"candidate {candidate.index} lacks an editorially acceptable target "
            f"plan: {dict(sorted(reason_counts.items()))}"
        )

    accepted_plans.sort(
        key=lambda plan: (float(plan["objective_score"]), tuple(plan["cameras"]))
    )
    rejected_plans.sort(
        key=lambda plan: (float(plan["objective_score"]), tuple(plan["cameras"]))
    )
    selected_plan = accepted_plans[0]
    selected_cameras = tuple(str(camera) for camera in selected_plan["cameras"])
    resolved = replace(
        candidate,
        segments=tuple(
            ShotSegment(camera, segment.start_frame, segment.end_frame)
            for camera, segment in zip(selected_cameras, candidate.segments)
        ),
    )
    validate_candidate(resolved)
    selected = tuple(
        analysis[camera] for analysis, camera in zip(analyses, selected_cameras)
    )
    rejection_counts: dict[str, int] = {}
    for plan in rejected_plans:
        for reason in plan["rejections"]:
            rejection_counts[str(reason)] = rejection_counts.get(str(reason), 0) + 1
    selection_audit = {
        "policy": (
            "select the lowest-objective distinct-camera plan only after every "
            "shot is readable, its declared motion is pixel-visible, the target "
            "does not materially degrade synchronized Input quality or motion, "
            "and every shot and hard cut has a recorded measurable value"
        ),
        "accepted_plan_count": len(accepted_plans),
        "rejected_plan_count": len(rejected_plans),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "selected_plan": selected_plan,
        "runner_up_plans": accepted_plans[1:4],
        "representative_rejected_plans": rejected_plans[:4],
    }
    return resolved, input_compositions, selected, selection_audit
