"""Frozen COCO-17 availability and deterministic rasterization rules."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config

JOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# OpenCV consumes BGR values. These are the exact requested opaque RGB colors converted to BGR.
BLUE_BGR = (255, 0, 0)
GREEN_BGR = (0, 255, 0)
YELLOW_BGR = (0, 255, 255)

JOINT_COLORS_BGR = (
    YELLOW_BGR,
    YELLOW_BGR,
    YELLOW_BGR,
    YELLOW_BGR,
    YELLOW_BGR,
    BLUE_BGR,
    GREEN_BGR,
    BLUE_BGR,
    GREEN_BGR,
    BLUE_BGR,
    GREEN_BGR,
    BLUE_BGR,
    GREEN_BGR,
    BLUE_BGR,
    GREEN_BGR,
    BLUE_BGR,
    GREEN_BGR,
)

LEFT_BONES = ((5, 7), (7, 9), (11, 13), (13, 15))
RIGHT_BONES = ((6, 8), (8, 10), (12, 14), (14, 16))
TORSO_HEAD_BONES = (
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
)
BONES = tuple(
    [(a, b, BLUE_BGR) for a, b in LEFT_BONES]
    + [(a, b, GREEN_BGR) for a, b in RIGHT_BONES]
    + [(a, b, YELLOW_BGR) for a, b in TORSO_HEAD_BONES]
)

if len(JOINT_NAMES) != 17 or len(BONES) != 19:
    raise RuntimeError("Task_171 COCO topology constants are inconsistent")


@dataclass(frozen=True)
class FrameRenderStats:
    drawable_joints: int
    omitted_joints: int
    confidence_below_0_5: int
    nonfinite_joints: int
    out_of_frame_conf_ge_0_5: int
    drawn_bones: int
    overlay_support_pixels: int


@dataclass(frozen=True)
class WindowRenderStats:
    drawable_joints: int = 0
    omitted_joints: int = 0
    confidence_below_0_5: int = 0
    nonfinite_joints: int = 0
    out_of_frame_conf_ge_0_5: int = 0
    drawn_bones: int = 0
    frames_with_no_drawable_joints: int = 0

    def add(self, frame: FrameRenderStats) -> "WindowRenderStats":
        return WindowRenderStats(
            drawable_joints=self.drawable_joints + frame.drawable_joints,
            omitted_joints=self.omitted_joints + frame.omitted_joints,
            confidence_below_0_5=(
                self.confidence_below_0_5 + frame.confidence_below_0_5
            ),
            nonfinite_joints=self.nonfinite_joints + frame.nonfinite_joints,
            out_of_frame_conf_ge_0_5=(
                self.out_of_frame_conf_ge_0_5 + frame.out_of_frame_conf_ge_0_5
            ),
            drawn_bones=self.drawn_bones + frame.drawn_bones,
            frames_with_no_drawable_joints=(
                self.frames_with_no_drawable_joints
                + int(frame.drawable_joints == 0)
            ),
        )

    def as_metadata(self) -> dict[str, int]:
        return {
            "drawable_joint_slots": self.drawable_joints,
            "omitted_joint_slots": self.omitted_joints,
            "confidence_below_0_5_slots": self.confidence_below_0_5,
            "nonfinite_annotation_slots": self.nonfinite_joints,
            "out_of_frame_conf_ge_0_5_slots": self.out_of_frame_conf_ge_0_5,
            "drawn_bones": self.drawn_bones,
            "frames_with_no_drawable_joints": self.frames_with_no_drawable_joints,
        }


def classify_availability(keypoints: np.ndarray) -> dict[str, np.ndarray]:
    points = np.asarray(keypoints)
    if points.shape != (17, 3):
        raise ValueError("one Task_171 frame must contain exactly 17 (x, y, confidence) rows")
    finite = np.isfinite(points).all(axis=1)
    low_confidence = finite & (points[:, 2] < config.CONFIDENCE_THRESHOLD)
    confidence_ok = finite & ~low_confidence
    in_frame = (
        confidence_ok
        & (points[:, 0] >= 0)
        & (points[:, 0] < config.WIDTH)
        & (points[:, 1] >= 0)
        & (points[:, 1] < config.HEIGHT)
    )
    outside = confidence_ok & ~in_frame
    invalid = ~finite
    if np.any(in_frame & (low_confidence | outside | invalid)):
        raise RuntimeError("availability categories are not disjoint")
    return {
        "drawable": in_frame,
        "low_confidence": low_confidence,
        "invalid": invalid,
        "outside": outside,
    }


def render_frame(
    source_bgr: np.ndarray,
    keypoints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, FrameRenderStats]:
    """Return target, independent overlay support, and frozen-rule counts for one frame."""
    if source_bgr.shape != (config.HEIGHT, config.WIDTH, 3):
        raise ValueError("Task_171 source frame must be native 1920x1080 BGR")
    if source_bgr.dtype != np.uint8:
        raise ValueError("Task_171 source frame must use uint8 pixels")
    state = classify_availability(keypoints)
    drawable = state["drawable"]
    coordinates = np.zeros((17, 2), dtype=np.int64)
    coordinates[drawable] = np.rint(np.asarray(keypoints)[drawable, :2]).astype(np.int64)
    target = source_bgr.copy()
    support = np.zeros((config.HEIGHT, config.WIDTH), dtype=np.uint8)
    drawn_bones = 0
    for first, second, color in BONES:
        if not (drawable[first] and drawable[second]):
            continue
        start = tuple(int(value) for value in coordinates[first])
        end = tuple(int(value) for value in coordinates[second])
        cv2.line(target, start, end, color, config.BONE_WIDTH, cv2.LINE_8)
        cv2.line(support, start, end, 255, config.BONE_WIDTH, cv2.LINE_8)
        drawn_bones += 1
    for joint_index, point in enumerate(coordinates):
        if not drawable[joint_index]:
            continue
        center = tuple(int(value) for value in point)
        cv2.circle(
            target,
            center,
            config.DOT_RADIUS,
            JOINT_COLORS_BGR[joint_index],
            thickness=-1,
            lineType=cv2.LINE_8,
        )
        cv2.circle(
            support,
            center,
            config.DOT_RADIUS,
            255,
            thickness=-1,
            lineType=cv2.LINE_8,
        )
    outside_support = support == 0
    if not np.array_equal(source_bgr[outside_support], target[outside_support]):
        raise RuntimeError("renderer changed source pixels outside overlay support")
    drawable_count = int(np.count_nonzero(drawable))
    stats = FrameRenderStats(
        drawable_joints=drawable_count,
        omitted_joints=17 - drawable_count,
        confidence_below_0_5=int(np.count_nonzero(state["low_confidence"])),
        nonfinite_joints=int(np.count_nonzero(state["invalid"])),
        out_of_frame_conf_ge_0_5=int(np.count_nonzero(state["outside"])),
        drawn_bones=drawn_bones,
        overlay_support_pixels=int(np.count_nonzero(support)),
    )
    if (
        stats.confidence_below_0_5
        + stats.nonfinite_joints
        + stats.out_of_frame_conf_ge_0_5
        != stats.omitted_joints
    ):
        raise RuntimeError("render omission categories are not complete and disjoint")
    return target, support, stats
