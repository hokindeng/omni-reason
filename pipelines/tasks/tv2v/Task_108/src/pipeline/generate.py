"""Deterministic loading, validation, and rendering helpers for Task 108."""

from __future__ import annotations

import json
import hashlib
import math
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .corridor import (
    CORRIDOR_CONSTRAINT_METHOD,
    assess_subject_trajectory,
    constrain_transforms_to_local_corridor,
)

RVM_MODEL_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_mobilenetv3_fp32.torchscript"
)
RVM_MODEL_SHA256 = "f01e0c9338b9a6a31b881ea6d4360d70c1e549701b3792e14c9ed88d6196c5a1"
RVM_MODEL_PATH = Path(
    "/tmp/task108-rvm-cache/models/rvm_mobilenetv3_fp32.torchscript"
)
CAMERA_REGISTRATION_METHOD = (
    "approved-affine-baseline-with-conditional-homography-corridor/8"
)
CAMERA_BASELINE_METHOD = "selected-pedestrian-masked-adjacent-partial-affine/1"
CAMERA_BASELINE_MASK_POLICY = (
    "selected pedestrian box expanded by one box width and height"
)
CAMERA_REFINEMENT_METHOD = (
    "all-pedestrian-masked-adjacent-homography-local-corridor/1"
)
CAMERA_MOVING_MASK_POLICY = (
    "all class-1/confidence-1 pedestrian boxes expanded by one box width and height"
)
CAMERA_REGISTRATION_WIDTH = 960
HUMAN_MATTING_METHOD = "tracked-bbox-conditioned-rvm/1"
HUMAN_MATTING_SIZE = (256, 512)
HUMAN_MATTING_CONTEXT_X = 0.25
HUMAN_MATTING_CONTEXT_TOP = 0.12
HUMAN_MATTING_CONTEXT_BOTTOM = 0.12
MINIMUM_FOREGROUND_FRACTION = 0.08
MAXIMUM_FOREGROUND_FRACTION = 0.85
MINIMUM_FOREGROUND_HEIGHT_FRACTION = 0.58
MINIMUM_RELATIVE_FOREGROUND_FRACTION = 0.70
MINIMUM_RELATIVE_FOREGROUND_HEIGHT = 0.75
MINIMUM_CAMERA_COMPENSATED_FOREGROUND_VISIBLE_FRACTION = 0.95


@dataclass(frozen=True)
class BBox:
    x: float
    y: float
    w: float
    h: float

    def scaled(self, sx: float, sy: float) -> "BBox":
        return BBox(self.x * sx, self.y * sy, self.w * sx, self.h * sy)

    @property
    def foot(self) -> tuple[float, float]:
        return (self.x + self.w * 0.5, self.y + self.h)


@dataclass(frozen=True)
class TrackAnnotation:
    bbox: BBox
    visibility: float
    confidence: float
    class_id: int


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def candidate_config_paths(path: Path) -> list[Path]:
    path = Path(path)
    candidates = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not candidates:
        raise ValueError(f"No candidate configs found at {path}")
    configs = [load_config(candidate) for candidate in candidates]
    numbers = [int(config["sample_number"]) for config in configs]
    candidate_ids = [str(config["candidate_id"]) for config in configs]
    if len(numbers) != len(set(numbers)) or len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Candidate sample_number and candidate_id values must be unique")
    if numbers != sorted(numbers):
        raise ValueError("Lexicographic config order must match ascending sample_number order")
    return candidates


def resolve_frame_dir(raw_root: Path, split: str, sequence: str) -> Path:
    candidates = [
        raw_root / split / sequence / "img1",
        raw_root / "images" / split / sequence / "img1",
        raw_root / sequence / "img1",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {sequence}/img1 under {raw_root}")


def resolve_gt_path(raw_root: Path, split: str) -> Path:
    candidates = [
        raw_root / split / "gt_train.parquet",
        raw_root / "train" / "gt_train.parquet",
        raw_root / "data" / "gt" / f"{split}-00000-of-00001.parquet",
        raw_root / "gt_train.parquet",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find MOT17 groundtruth parquet under {raw_root}")


def frame_path(frame_dir: Path, frame_no: int) -> Path:
    path = frame_dir / f"{frame_no:06d}.jpg"
    if path.exists():
        return path
    raise FileNotFoundError(f"Missing frame {frame_no:06d}.jpg in {frame_dir}")


def load_track_annotations(
    gt_path: Path, sequence: str, track_id: int
) -> dict[int, TrackAnnotation]:
    import pyarrow.parquet as pq

    columns = pq.read_table(gt_path).to_pydict()
    annotations: dict[int, TrackAnnotation] = {}
    for index, source_sequence in enumerate(columns["sequence"]):
        if source_sequence != sequence or int(columns["track_id"][index]) != track_id:
            continue
        frame = int(columns["frame"][index])
        if frame in annotations:
            raise ValueError(f"Duplicate annotation for {sequence} track {track_id} frame {frame}")
        bbox = BBox(
            float(columns["bbox_left"][index]),
            float(columns["bbox_top"][index]),
            float(columns["bbox_width"][index]),
            float(columns["bbox_height"][index]),
        )
        if bbox.w <= 0 or bbox.h <= 0:
            raise ValueError(f"Non-positive bbox for frame {frame}")
        annotations[frame] = TrackAnnotation(
            bbox=bbox,
            visibility=float(columns["visibility"][index]),
            confidence=float(columns["conf"][index]),
            class_id=int(columns["class_id"][index]),
        )
    if not annotations:
        raise ValueError(f"No boxes found for {sequence} track_id={track_id}")
    return annotations


@lru_cache(maxsize=8)
def _load_sequence_pedestrian_boxes(
    gt_path: str,
    sequence: str,
) -> dict[int, tuple[BBox, ...]]:
    """Load every accepted pedestrian box once per sequence for camera masking."""
    import pyarrow.parquet as pq

    columns = pq.read_table(gt_path).to_pydict()
    boxes: dict[int, list[BBox]] = {}
    for index, source_sequence in enumerate(columns["sequence"]):
        if (
            source_sequence != sequence
            or int(columns["class_id"][index]) != 1
            or float(columns["conf"][index]) != 1.0
        ):
            continue
        frame = int(columns["frame"][index])
        box = BBox(
            float(columns["bbox_left"][index]),
            float(columns["bbox_top"][index]),
            float(columns["bbox_width"][index]),
            float(columns["bbox_height"][index]),
        )
        if box.w <= 0 or box.h <= 0:
            raise ValueError(
                f"Non-positive pedestrian bbox for {sequence} frame {frame}"
            )
        boxes.setdefault(frame, []).append(box)
    return {
        frame: tuple(frame_boxes)
        for frame, frame_boxes in boxes.items()
    }


def load_pedestrian_boxes(
    gt_path: Path,
    sequence: str,
    required_frames: range,
) -> dict[int, tuple[BBox, ...]]:
    """Return all known moving pedestrian boxes for the requested source window."""
    sequence_boxes = _load_sequence_pedestrian_boxes(
        str(Path(gt_path).resolve()),
        sequence,
    )
    result = {
        frame: sequence_boxes.get(frame, ())
        for frame in required_frames
    }
    if any(not result[frame] for frame in required_frames):
        missing = next(frame for frame in required_frames if not result[frame])
        raise ValueError(
            f"Missing camera-mask pedestrian boxes for {sequence} frame {missing}"
        )
    return result


def maximum_other_pedestrian_iou(
    gt_path: Path,
    sequence: str,
    track_id: int,
    selected: dict[int, TrackAnnotation],
    required_frames: range,
) -> float:
    """Measure annotation-box contamination from every other pedestrian."""
    import pyarrow.parquet as pq

    columns = pq.read_table(gt_path).to_pydict()
    required = set(required_frames)
    maximum = 0.0
    for index, source_sequence in enumerate(columns["sequence"]):
        frame = int(columns["frame"][index])
        if (
            source_sequence != sequence
            or frame not in required
            or int(columns["track_id"][index]) == track_id
            or int(columns["class_id"][index]) != 1
        ):
            continue
        other = BBox(
            float(columns["bbox_left"][index]),
            float(columns["bbox_top"][index]),
            float(columns["bbox_width"][index]),
            float(columns["bbox_height"][index]),
        )
        maximum = max(maximum, box_iou(selected[frame].bbox, other))
    return maximum


def run_ffmpeg(frames_dir: Path, output_path: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("ffmpeg or imageio-ffmpeg is required to encode MP4 outputs") from exc
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "%08d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        check=True,
    )


def draw_pedestrian_outline(draw, box: BBox, color: tuple[int, int, int, int], width: int) -> None:
    x0, y0, x1, y1 = box.x, box.y, box.x + box.w, box.y + box.h
    radius = max(4, int(box.w * 0.08))
    draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, outline=color, width=width)


def visible_fraction(box: BBox, width: int, height: int) -> float:
    clipped_width = max(0.0, min(float(width), box.x + box.w) - max(0.0, box.x))
    clipped_height = max(0.0, min(float(height), box.y + box.h) - max(0.0, box.y))
    return (clipped_width * clipped_height) / (box.w * box.h)


def box_iou(first: BBox, second: BBox) -> float:
    intersection_width = max(
        0.0, min(first.x + first.w, second.x + second.w) - max(first.x, second.x)
    )
    intersection_height = max(
        0.0, min(first.y + first.h, second.y + second.h) - max(first.y, second.y)
    )
    intersection = intersection_width * intersection_height
    union = first.w * first.h + second.w * second.h - intersection
    return intersection / union if union > 0 else 0.0


def affine_metrics(matrix) -> tuple[float, float]:
    """Return uniform scale and rotation from a partial-affine matrix."""
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float64)
    a, b = matrix[0, 0], matrix[0, 1]
    return float(np.hypot(a, b)), float(np.degrees(np.arctan2(matrix[1, 0], a)))


def transform_point(
    point: tuple[float, float],
    matrix,
) -> tuple[float, float]:
    """Map one future-view point into the corresponding current-camera view."""
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float64)
    source = np.asarray([point[0], point[1], 1.0], dtype=np.float64)
    mapped = matrix @ source
    if abs(float(mapped[2])) < 1e-9:
        raise ValueError("Camera registration maps a point to infinity")
    return float(mapped[0] / mapped[2]), float(mapped[1] / mapped[2])


def transform_box(box: BBox, matrix) -> BBox:
    """Map all four bbox corners and return their current-view axis-aligned bounds."""
    import cv2
    import numpy as np

    corners = np.asarray(
        [
            [box.x, box.y],
            [box.x + box.w, box.y],
            [box.x + box.w, box.y + box.h],
            [box.x, box.y + box.h],
        ],
        dtype=np.float64,
    )
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("Camera registration matrix must be 3x3")
    mapped = cv2.perspectiveTransform(corners.reshape(1, -1, 2), matrix)[0]
    minimum = mapped.min(axis=0)
    maximum = mapped.max(axis=0)
    return BBox(
        float(minimum[0]),
        float(minimum[1]),
        float(maximum[0] - minimum[0]),
        float(maximum[1] - minimum[1]),
    )


def _camera_background_features(
    frame,
    moving_boxes: list[BBox] | tuple[BBox, ...],
    sift,
):
    """Extract fixed-width SIFT features while excluding all known pedestrians."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2GRAY)
    scale = CAMERA_REGISTRATION_WIDTH / gray.shape[1]
    resized = cv2.resize(
        gray,
        (CAMERA_REGISTRATION_WIDTH, round(gray.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    mask = np.zeros(enhanced.shape, dtype=np.uint8)
    mask[: round(enhanced.shape[0] * 0.80), :] = 255
    for moving_box in moving_boxes:
        x, y, width, height = (
            moving_box.x * scale,
            moving_box.y * scale,
            moving_box.w * scale,
            moving_box.h * scale,
        )
        margin_x = max(28.0, width)
        margin_y = max(28.0, height)
        x0 = max(0, round(x - margin_x))
        y0 = max(0, round(y - margin_y))
        x1 = min(enhanced.shape[1], round(x + width + margin_x))
        y1 = min(enhanced.shape[0], round(y + height + margin_y))
        mask[y0:y1, x0:x1] = 0
    keypoints, descriptors = sift.detectAndCompute(enhanced, mask)
    if descriptors is None:
        raise ValueError("missing background descriptors")
    return keypoints, descriptors, scale


def _camera_baseline_background_features(frame, selected_box: BBox, sift):
    """Reproduce the approved v0.20.3 selected-person affine feature mask."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2GRAY)
    scale = CAMERA_REGISTRATION_WIDTH / gray.shape[1]
    resized = cv2.resize(
        gray,
        (CAMERA_REGISTRATION_WIDTH, round(gray.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    mask = np.zeros(enhanced.shape, dtype=np.uint8)
    mask[: round(enhanced.shape[0] * 0.80), :] = 255
    x, y, width, height = (
        selected_box.x * scale,
        selected_box.y * scale,
        selected_box.w * scale,
        selected_box.h * scale,
    )
    margin_x = max(28.0, width)
    margin_y = max(28.0, height)
    x0 = max(0, round(x - margin_x))
    y0 = max(0, round(y - margin_y))
    x1 = min(enhanced.shape[1], round(x + width + margin_x))
    y1 = min(enhanced.shape[0], round(y + height + margin_y))
    mask[y0:y1, x0:x1] = 0
    keypoints, descriptors = sift.detectAndCompute(enhanced, mask)
    if descriptors is None:
        raise ValueError("missing background descriptors")
    return keypoints, descriptors, scale


def _matched_background_points(previous_features, next_features):
    """Return deterministic Lowe-filtered next-view to previous-view SIFT points."""
    import cv2
    import numpy as np

    previous_keypoints, previous_descriptors = previous_features
    next_keypoints, next_descriptors = next_features
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        next_descriptors,
        previous_descriptors,
        k=2,
    )
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance
    ]
    if len(good) < 24:
        raise ValueError(f"insufficient background matches: {len(good)}")
    next_points = np.float32(
        [next_keypoints[match.queryIdx].pt for match in good]
    )
    previous_points = np.float32(
        [previous_keypoints[match.trainIdx].pt for match in good]
    )
    return next_points, previous_points


def _estimate_adjacent_baseline_transform(
    previous_features,
    next_features,
    full_scale: float,
):
    """Reproduce one approved v0.20.3 next-to-previous partial affine."""
    import cv2
    import numpy as np

    next_points, previous_points = _matched_background_points(
        previous_features,
        next_features,
    )
    matrix_small, inlier_mask = cv2.estimateAffinePartial2D(
        next_points,
        previous_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if matrix_small is None or inlier_mask is None:
        raise ValueError("background affine estimation failed")
    inliers = inlier_mask.ravel().astype(bool)
    projected = cv2.transform(
        next_points.reshape(1, -1, 2),
        matrix_small,
    )[0]
    errors = np.linalg.norm(projected - previous_points, axis=1)
    inlier_count = int(inliers.sum())
    inlier_ratio = float(inliers.mean())
    median_error = float(np.median(errors[inliers]))
    camera_scale, rotation_degrees = affine_metrics(matrix_small)
    translation = float(np.linalg.norm(matrix_small[:, 2]))
    failures = []
    if inlier_count < 18:
        failures.append(f"inliers {inlier_count} < 18")
    if inlier_ratio < 0.40:
        failures.append(f"inlier ratio {inlier_ratio:.3f} < 0.40")
    if median_error > 2.5:
        failures.append(f"median error {median_error:.3f} > 2.5")
    if not 0.65 <= camera_scale <= 1.50:
        failures.append(f"scale {camera_scale:.4f} outside [0.65, 1.50]")
    if abs(rotation_degrees) > 3.0:
        failures.append(
            f"rotation {rotation_degrees:.3f} outside ±3 degrees"
        )
    if translation > 300:
        failures.append(f"translation {translation:.2f} > 300 px at 960")
    if failures:
        raise ValueError("; ".join(failures))

    matrix_full = np.eye(3, dtype=np.float64)
    matrix_full[:2] = matrix_small
    matrix_full[:2, 2] /= full_scale
    return matrix_full, {
        "matches": len(next_points),
        "inliers": inlier_count,
        "inlier_ratio": inlier_ratio,
        "median_error_at_960px": median_error,
        "camera_scale": camera_scale,
        "camera_rotation_degrees": rotation_degrees,
        "translation_at_960px": translation,
    }


def _estimate_adjacent_camera_transform(
    previous_features,
    next_features,
    full_scale: float,
    canvas_size: tuple[int, int],
    selected_next_foot: tuple[float, float],
):
    """Estimate one fail-closed next-frame to previous-frame homography."""
    import cv2
    import numpy as np

    next_points, previous_points = _matched_background_points(
        previous_features,
        next_features,
    )
    matrix_small, inlier_mask = cv2.findHomography(
        next_points,
        previous_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=10000,
        confidence=0.999,
    )
    if matrix_small is None or inlier_mask is None:
        raise ValueError("background homography estimation failed")
    inliers = inlier_mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(
        next_points.reshape(1, -1, 2),
        matrix_small,
    )[0]
    errors = np.linalg.norm(projected - previous_points, axis=1)
    inlier_count = int(inliers.sum())
    inlier_ratio = float(inliers.mean())
    median_error = float(np.median(errors[inliers]))

    source_to_registration = np.asarray(
        [
            [full_scale, 0.0, 0.0],
            [0.0, full_scale, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    matrix_full = (
        np.linalg.inv(source_to_registration)
        @ matrix_small
        @ source_to_registration
    )
    if abs(float(matrix_full[2, 2])) < 1e-9:
        raise ValueError("background homography cannot be normalized")
    matrix_full /= matrix_full[2, 2]

    width, height = canvas_size
    corners = np.asarray(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )
    mapped_corners = np.asarray(
        [transform_point(tuple(point), matrix_full) for point in corners],
        dtype=np.float64,
    )
    mapped_area = float(abs(cv2.contourArea(mapped_corners.astype(np.float32))))
    area_ratio = mapped_area / float(width * height)
    center = (width * 0.5, height * 0.5)
    mapped_center = transform_point(center, matrix_full)
    center_translation = math.dist(center, mapped_center) * full_scale
    local_scale_minimum, local_scale_maximum, local_anisotropy = (
        _homography_local_metrics(matrix_full, selected_next_foot)
    )
    failures = []
    if inlier_count < 18:
        failures.append(f"inliers {inlier_count} < 18")
    if inlier_ratio < 0.40:
        failures.append(f"inlier ratio {inlier_ratio:.3f} < 0.40")
    if median_error > 2.5:
        failures.append(f"median error {median_error:.3f} > 2.5")
    if not cv2.isContourConvex(mapped_corners.astype(np.float32)):
        failures.append("mapped image quadrilateral is not convex")
    if not 0.75 <= area_ratio <= 1.33:
        failures.append(
            f"mapped image area ratio {area_ratio:.3f} outside [0.75, 1.33]"
        )
    if center_translation > 60:
        failures.append(
            f"center translation {center_translation:.2f} > 60 px at 960"
        )
    if not 0.75 <= local_scale_minimum <= 1.33:
        failures.append(
            f"local minimum scale {local_scale_minimum:.4f} outside [0.75, 1.33]"
        )
    if not 0.75 <= local_scale_maximum <= 1.33:
        failures.append(
            f"local maximum scale {local_scale_maximum:.4f} outside [0.75, 1.33]"
        )
    if local_anisotropy > 1.33:
        failures.append(f"local anisotropy {local_anisotropy:.3f} > 1.33")
    if failures:
        raise ValueError("; ".join(failures))

    return matrix_full, {
        "matches": len(next_points),
        "inliers": inlier_count,
        "inlier_ratio": inlier_ratio,
        "median_error_at_960px": median_error,
        "mapped_image_area_ratio": area_ratio,
        "center_translation_at_960px": center_translation,
        "selected_foot_local_scale_minimum": local_scale_minimum,
        "selected_foot_local_scale_maximum": local_scale_maximum,
        "selected_foot_local_anisotropy": local_anisotropy,
    }


def _homography_local_metrics(matrix, point: tuple[float, float]) -> tuple[float, float, float]:
    """Return the two local projective scales and anisotropy at one source point."""
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float64)
    x, y = point
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    if abs(float(denominator)) < 1e-9:
        raise ValueError("background homography is singular at the selected pedestrian")
    mapped_x = (
        matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]
    ) / denominator
    mapped_y = (
        matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]
    ) / denominator
    jacobian = np.asarray(
        [
            [
                (matrix[0, 0] - mapped_x * matrix[2, 0]) / denominator,
                (matrix[0, 1] - mapped_x * matrix[2, 1]) / denominator,
            ],
            [
                (matrix[1, 0] - mapped_y * matrix[2, 0]) / denominator,
                (matrix[1, 1] - mapped_y * matrix[2, 1]) / denominator,
            ],
        ],
        dtype=np.float64,
    )
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    maximum = float(max(singular_values))
    minimum = float(min(singular_values))
    anisotropy = maximum / minimum if minimum > 0 else math.inf
    return minimum, maximum, anisotropy


def camera_compensated_future_transforms(
    frames,
    selected_boxes: list[BBox],
    moving_boxes: list[list[BBox] | tuple[BBox, ...]],
    horizon: int,
    target_count: int,
):
    """Preserve approved affine outputs unless a scoped corridor repair applies."""
    import cv2
    import numpy as np

    if (
        len(frames) != len(selected_boxes)
        or len(frames) != len(moving_boxes)
        or len(frames) != target_count + horizon
    ):
        raise ValueError(
            "Camera registration requires selected and moving boxes for every input frame"
        )
    if any(frame.size != frames[0].size for frame in frames[1:]):
        raise ValueError("Camera registration frames must have identical dimensions")
    sift = cv2.SIFT_create(
        nfeatures=5000,
        contrastThreshold=0.018,
        edgeThreshold=12,
    )
    baseline_features = []
    baseline_full_scale = None
    for frame, selected_box in zip(frames, selected_boxes):
        keypoints, descriptors, frame_scale = (
            _camera_baseline_background_features(
                frame,
                selected_box,
                sift,
            )
        )
        if baseline_full_scale is None:
            baseline_full_scale = frame_scale
        elif abs(baseline_full_scale - frame_scale) > 1e-9:
            raise ValueError("Camera registration source dimensions changed")
        baseline_features.append((keypoints, descriptors))

    baseline_adjacent = []
    baseline_adjacent_metrics = []
    for index in range(len(frames) - 1):
        try:
            matrix, metrics = _estimate_adjacent_baseline_transform(
                baseline_features[index],
                baseline_features[index + 1],
                baseline_full_scale,
            )
        except ValueError as exc:
            raise ValueError(
                "Camera registration approved-baseline adjacent pair "
                f"{index + 2}→{index + 1} failed: {exc}"
            ) from exc
        canvas_width, canvas_height = frames[0].size
        canvas_corners = np.asarray(
            [
                [0.0, 0.0],
                [canvas_width, 0.0],
                [canvas_width, canvas_height],
                [0.0, canvas_height],
            ],
            dtype=np.float64,
        )
        mapped_corners = np.asarray(
            [
                transform_point(tuple(point), matrix)
                for point in canvas_corners
            ],
            dtype=np.float64,
        )
        mapped_area_ratio = float(
            abs(cv2.contourArea(mapped_corners.astype(np.float32)))
        ) / float(canvas_width * canvas_height)
        canvas_center = (canvas_width * 0.5, canvas_height * 0.5)
        center_translation = (
            math.dist(
                canvas_center,
                transform_point(canvas_center, matrix),
            )
            * baseline_full_scale
        )
        local_minimum, local_maximum, local_anisotropy = (
            _homography_local_metrics(
                matrix,
                selected_boxes[index + 1].foot,
            )
        )
        baseline_adjacent.append(matrix)
        baseline_adjacent_metrics.append(
            {
                "from_input_index": index + 2,
                "to_input_index": index + 1,
                "selected_next_foot": list(
                    selected_boxes[index + 1].foot
                ),
                **metrics,
                "mapped_image_area_ratio": mapped_area_ratio,
                "center_translation_at_960px": center_translation,
                "selected_foot_local_scale_minimum": local_minimum,
                "selected_foot_local_scale_maximum": local_maximum,
                "selected_foot_local_anisotropy": local_anisotropy,
                "next_to_previous_affine": matrix[:2].tolist(),
                "next_to_previous_homography": matrix.tolist(),
            }
        )

    baseline_horizon_transforms = []
    for index in range(target_count):
        composed = np.eye(3, dtype=np.float64)
        for transform in baseline_adjacent[index : index + horizon]:
            composed = composed @ transform
        baseline_horizon_transforms.append(composed)

    subject_assessment = assess_subject_trajectory(
        selected_boxes,
        horizon,
    )
    refinement_evaluated = bool(
        subject_assessment["subject_approximately_straight"]
    )
    refinement_adjacent = []
    refinement_adjacent_metrics = []
    if refinement_evaluated:
        refinement_features = []
        refinement_full_scale = None
        for frame, frame_moving_boxes in zip(frames, moving_boxes):
            keypoints, descriptors, frame_scale = _camera_background_features(
                frame,
                frame_moving_boxes,
                sift,
            )
            if refinement_full_scale is None:
                refinement_full_scale = frame_scale
            elif abs(refinement_full_scale - frame_scale) > 1e-9:
                raise ValueError("Camera registration source dimensions changed")
            refinement_features.append((keypoints, descriptors))
        for index in range(len(frames) - 1):
            try:
                matrix, metrics = _estimate_adjacent_camera_transform(
                    refinement_features[index],
                    refinement_features[index + 1],
                    refinement_full_scale,
                    frames[0].size,
                    selected_boxes[index + 1].foot,
                )
            except ValueError as exc:
                raise ValueError(
                    "Camera registration conditional-refinement adjacent pair "
                    f"{index + 2}→{index + 1} failed: {exc}"
                ) from exc
            refinement_adjacent.append(matrix)
            refinement_adjacent_metrics.append(
                {
                    "from_input_index": index + 2,
                    "to_input_index": index + 1,
                    "selected_next_foot": list(
                        selected_boxes[index + 1].foot
                    ),
                    **metrics,
                    "next_to_previous_homography": matrix.tolist(),
                }
            )

        refinement_horizon_transforms = []
        for index in range(target_count):
            composed = np.eye(3, dtype=np.float64)
            for transform in refinement_adjacent[index : index + horizon]:
                composed = composed @ transform
                if abs(float(composed[2, 2])) < 1e-9:
                    raise ValueError(
                        "Composed conditional-refinement homography "
                        "cannot be normalized"
                    )
                composed /= composed[2, 2]
            refinement_horizon_transforms.append(composed)
        refined_transforms, corridor_quality = (
            constrain_transforms_to_local_corridor(
                frames,
                selected_boxes,
                refinement_horizon_transforms,
                horizon,
            )
        )
        if corridor_quality["applied"]:
            horizon_transforms = refined_transforms
            final_transform_source = (
                "conditional_homography_depth_progress_local_corridor"
                if corridor_quality["constraint_mode"] == "depth_progress"
                else "conditional_homography_corridor"
            )
        else:
            horizon_transforms = baseline_horizon_transforms
            final_transform_source = "approved_affine_baseline"
    else:
        horizon_transforms, corridor_quality = (
            constrain_transforms_to_local_corridor(
                frames,
                selected_boxes,
                baseline_horizon_transforms,
                horizon,
            )
        )
        final_transform_source = (
            "approved_affine_baseline_depth_progress_nearest_local_corridor_constraint"
            if (
                corridor_quality["applied"]
                and corridor_quality["constraint_mode"] == "depth_progress"
            )
            else "approved_affine_baseline"
        )

    corridor_quality["candidate_transform_source"] = (
        CAMERA_REFINEMENT_METHOD
        if refinement_evaluated
        else CAMERA_BASELINE_METHOD
    )
    corridor_quality["final_transform_source"] = final_transform_source

    horizon_metrics = []
    compensated_displacements = []
    compensated_ious = []
    camera_compensation_x = []
    camera_compensation_y = []
    trajectories = []
    width, height = frames[0].size
    full_scale = CAMERA_REGISTRATION_WIDTH / width
    corners = np.asarray(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )
    for index, horizon_transform in enumerate(horizon_transforms):
        current = selected_boxes[index]
        future = selected_boxes[index + horizon]
        mapped_future = transform_box(future, horizon_transform)
        mapped_foot = transform_point(future.foot, horizon_transform)
        mapped_corners = np.asarray(
            [
                transform_point(tuple(point), horizon_transform)
                for point in corners
            ],
            dtype=np.float64,
        )
        if not cv2.isContourConvex(mapped_corners.astype(np.float32)):
            raise ValueError(
                f"Composed camera transform for target {index + 1} is not convex"
            )
        mapped_area = float(
            abs(cv2.contourArea(mapped_corners.astype(np.float32)))
        )
        area_ratio = mapped_area / float(width * height)
        center = (width * 0.5, height * 0.5)
        center_translation = (
            math.dist(center, transform_point(center, horizon_transform))
            * full_scale
        )
        local_scale_minimum, local_scale_maximum, local_anisotropy = (
            _homography_local_metrics(horizon_transform, future.foot)
        )
        if not 0.25 <= area_ratio <= 4.0:
            raise ValueError(
                "Composed camera mapped-image area ratio "
                f"{area_ratio:.3f} outside [0.25, 4.0]"
            )
        if center_translation > 300:
            raise ValueError(
                "Composed camera center translation "
                f"{center_translation:.2f} > 300 px at 960"
            )
        if not 0.40 <= local_scale_minimum <= 2.50:
            raise ValueError(
                "Composed camera local minimum scale "
                f"{local_scale_minimum:.4f} outside [0.40, 2.50]"
            )
        if not 0.40 <= local_scale_maximum <= 2.50:
            raise ValueError(
                "Composed camera local maximum scale "
                f"{local_scale_maximum:.4f} outside [0.40, 2.50]"
            )
        if local_anisotropy > 2.0:
            raise ValueError(
                "Composed camera local anisotropy "
                f"{local_anisotropy:.3f} > 2.0"
            )
        normalized_displacement = math.dist(current.foot, mapped_foot) / current.h
        overlap = box_iou(current, mapped_future)
        compensation_x = mapped_foot[0] - future.foot[0]
        compensation_y = mapped_foot[1] - future.foot[1]
        compensated_displacements.append(normalized_displacement)
        compensated_ious.append(overlap)
        camera_compensation_x.append(compensation_x)
        camera_compensation_y.append(compensation_y)
        horizon_metrics.append(
            {
                "from_input_index": index + horizon + 1,
                "to_input_index": index + 1,
                "selected_future_foot": list(future.foot),
                "mapped_image_area_ratio": area_ratio,
                "center_translation_at_960px": center_translation,
                "selected_foot_local_scale_minimum": local_scale_minimum,
                "selected_foot_local_scale_maximum": local_scale_maximum,
                "selected_foot_local_anisotropy": local_anisotropy,
                "future_to_current_homography": horizon_transform.tolist(),
            }
        )
        trajectories.append(
            {
                "target_index": index + 1,
                "current_input_index": index + 1,
                "future_input_index": index + horizon + 1,
                "transform_source": final_transform_source,
                "future_to_current_homography": horizon_transform.tolist(),
                "current_foot": list(current.foot),
                "future_raw_foot": list(future.foot),
                "mapped_future_foot": list(mapped_foot),
                "camera_compensation_x_px": compensation_x,
                "camera_compensation_y_px": compensation_y,
                "normalized_compensated_displacement": normalized_displacement,
                "compensated_current_future_iou": overlap,
            }
        )

    baseline_fields = (
        "matches",
        "inliers",
        "inlier_ratio",
        "median_error_at_960px",
        "camera_scale",
        "camera_rotation_degrees",
        "translation_at_960px",
    )
    refinement_fields = (
        "matches",
        "inliers",
        "inlier_ratio",
        "median_error_at_960px",
        "mapped_image_area_ratio",
        "center_translation_at_960px",
        "selected_foot_local_scale_minimum",
        "selected_foot_local_scale_maximum",
        "selected_foot_local_anisotropy",
    )
    horizon_fields = (
        "mapped_image_area_ratio",
        "center_translation_at_960px",
        "selected_foot_local_scale_minimum",
        "selected_foot_local_scale_maximum",
        "selected_foot_local_anisotropy",
    )
    active_adjacent_metrics = (
        refinement_adjacent_metrics
        if final_transform_source == "conditional_homography_corridor"
        else baseline_adjacent_metrics
    )
    quality = {
        "method": CAMERA_REGISTRATION_METHOD,
        "baseline_method": CAMERA_BASELINE_METHOD,
        "baseline_mask_policy": CAMERA_BASELINE_MASK_POLICY,
        "refinement_method": CAMERA_REFINEMENT_METHOD,
        "moving_mask_policy": CAMERA_MOVING_MASK_POLICY,
        "corridor_constraint_method": CORRIDOR_CONSTRAINT_METHOD,
        "refinement_evaluated": refinement_evaluated,
        "final_transform_source": final_transform_source,
        "adjacent_pairs_checked": len(active_adjacent_metrics),
        "baseline_adjacent_pairs_checked": len(baseline_adjacent),
        "refinement_adjacent_pairs_checked": len(refinement_adjacent),
        "composed_horizons_checked": len(horizon_transforms),
        "transforms_per_horizon": horizon,
        **{
            f"adjacent_{field}": {
                "minimum": min(
                    float(item[field])
                    for item in active_adjacent_metrics
                ),
                "maximum": max(
                    float(item[field])
                    for item in active_adjacent_metrics
                ),
            }
            for field in refinement_fields
        },
        **{
            f"baseline_adjacent_{field}": {
                "minimum": min(
                    float(item[field])
                    for item in baseline_adjacent_metrics
                ),
                "maximum": max(
                    float(item[field])
                    for item in baseline_adjacent_metrics
                ),
            }
            for field in baseline_fields
        },
        **(
            {
                f"refinement_adjacent_{field}": {
                    "minimum": min(
                        float(item[field])
                        for item in refinement_adjacent_metrics
                    ),
                    "maximum": max(
                        float(item[field])
                        for item in refinement_adjacent_metrics
                    ),
                }
                for field in refinement_fields
            }
            if refinement_adjacent_metrics
            else {}
        ),
        **{
            f"horizon_{field}": {
                "minimum": min(float(item[field]) for item in horizon_metrics),
                "maximum": max(float(item[field]) for item in horizon_metrics),
            }
            for field in horizon_fields
        },
        "camera_compensation_x_px": {
            "minimum": min(camera_compensation_x),
            "maximum": max(camera_compensation_x),
        },
        "camera_compensation_y_px": {
            "minimum": min(camera_compensation_y),
            "maximum": max(camera_compensation_y),
        },
        "normalized_compensated_displacement": {
            "minimum": min(compensated_displacements),
            "maximum": max(compensated_displacements),
        },
        "compensated_current_future_iou": {
            "minimum": min(compensated_ious),
            "maximum": max(compensated_ious),
        },
        "baseline_adjacent_metrics": baseline_adjacent_metrics,
        "refinement_adjacent_metrics": refinement_adjacent_metrics,
        "adjacent_metrics": active_adjacent_metrics,
        "horizon_metrics": horizon_metrics,
        "trajectories": trajectories,
        "corridor_constraint": corridor_quality,
    }
    return horizon_transforms, quality


def draw_input_frame(frame, current: BBox):
    from PIL import Image, ImageDraw

    canvas = frame.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw_pedestrian_outline(
        ImageDraw.Draw(overlay), current, (58, 178, 255, 255), 4
    )
    return Image.alpha_composite(canvas, overlay).convert("RGB")


def draw_footprints(
    draw, start: tuple[float, float], end: tuple[float, float], progress: float
) -> None:
    steps = 5
    visible = max(1, int(math.ceil(steps * progress)))
    for index in range(1, visible + 1):
        fraction = index / (steps + 1)
        x = start[0] + (end[0] - start[0]) * fraction
        y = start[1] + (end[1] - start[1]) * fraction
        offset = -5 if index % 2 else 5
        draw.ellipse(
            (x + offset - 4, y - 8, x + offset + 4, y + 2),
            fill=(255, 221, 77, 190),
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_rvm_model(model_path: Path = RVM_MODEL_PATH) -> Path:
    """Download the fixed official RVM TorchScript release and verify its exact bytes."""
    model_path = Path(model_path)
    if model_path.exists():
        observed = file_sha256(model_path)
        if observed != RVM_MODEL_SHA256:
            raise ValueError(
                "Cached RVM model SHA-256 mismatch "
                f"({observed} != {RVM_MODEL_SHA256})"
            )
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{model_path.name}.",
        dir=model_path.parent,
        delete=False,
    ) as handle:
        staged = Path(handle.name)
    try:
        with urllib.request.urlopen(RVM_MODEL_URL, timeout=120) as response:
            with staged.open("wb") as output:
                shutil.copyfileobj(response, output)
        observed = file_sha256(staged)
        if observed != RVM_MODEL_SHA256:
            raise ValueError(
                "Downloaded RVM model SHA-256 mismatch "
                f"({observed} != {RVM_MODEL_SHA256})"
            )
        staged.replace(model_path)
    finally:
        staged.unlink(missing_ok=True)
    return model_path


@lru_cache(maxsize=1)
def load_rvm_model():
    """Load the fixed CPU renderer once per process without changing its outputs."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for Task 108 human video matting") from exc

    return torch.jit.load(str(ensure_rvm_model()), map_location="cpu").eval()


def _conditioning_crop(box: BBox, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, int(round(box.x - box.w * HUMAN_MATTING_CONTEXT_X)))
    y0 = max(0, int(round(box.y - box.h * HUMAN_MATTING_CONTEXT_TOP)))
    x1 = min(
        width,
        int(round(box.x + box.w * (1.0 + HUMAN_MATTING_CONTEXT_X))),
    )
    y1 = min(
        height,
        int(round(box.y + box.h * (1.0 + HUMAN_MATTING_CONTEXT_BOTTOM))),
    )
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Selected pedestrian conditioning crop does not intersect the frame")
    return x0, y0, x1, y1


def human_video_mattes(frames, selected_boxes):
    """Magnify the tracked person for RVM, then restore alpha to source coordinates."""
    import numpy as np
    from PIL import Image

    if not frames:
        raise ValueError("Cannot infer human mattes from an empty frame list")
    if len(frames) != len(selected_boxes):
        raise ValueError("Human-matting frames and selected boxes must align")
    if any(frame.size != frames[0].size for frame in frames[1:]):
        raise ValueError("Human-matting frames must have identical dimensions")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for Task 108 human video matting") from exc

    model = load_rvm_model()
    recurrent = [None, None, None, None]
    mattes = []
    with torch.no_grad():
        for frame, selected_box in zip(frames, selected_boxes):
            x0, y0, x1, y1 = _conditioning_crop(
                selected_box,
                frame.width,
                frame.height,
            )
            conditioned = frame.crop((x0, y0, x1, y1)).resize(
                HUMAN_MATTING_SIZE,
                Image.Resampling.LANCZOS,
            )
            source = torch.from_numpy(
                np.asarray(conditioned.convert("RGB"), dtype=np.float32) / 255.0
            )
            source = source.permute(2, 0, 1).unsqueeze(0)
            _, alpha, *recurrent = model(
                source,
                *recurrent,
                1.0,
            )
            alpha_array = (
                alpha[0, 0]
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            restored = Image.fromarray(alpha_array).resize(
                (x1 - x0, y1 - y0),
                Image.Resampling.BILINEAR,
            )
            matte = Image.new("L", frame.size, 0)
            matte.paste(restored, (x0, y0))
            mattes.append(matte)
    return mattes


def selected_foreground_metrics(human_matte, future_box: BBox) -> dict:
    """Measure the largest confident component inside one selected annotation box."""
    import cv2
    import numpy as np

    x0 = max(0, int(round(future_box.x)))
    y0 = max(0, int(round(future_box.y)))
    x1 = min(human_matte.width, int(round(future_box.x + future_box.w)))
    y1 = min(human_matte.height, int(round(future_box.y + future_box.h)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Future pedestrian bbox does not intersect the frame")
    alpha = np.asarray(
        human_matte.crop((x0, y0, x1, y1)).convert("L"),
        dtype=np.uint8,
    )
    foreground = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    component_count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8,
    )
    if component_count <= 1:
        return {
            "component": False,
            "alpha": alpha,
            "selected_binary": np.zeros_like(alpha, dtype=np.uint8),
            "bounds": (0, 0, 0, 0),
            "fraction": 0.0,
            "height_fraction": 0.0,
        }
    largest_label = 1 + int(np.argmax(statistics[1:, cv2.CC_STAT_AREA]))
    selected_binary = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    bounds = cv2.boundingRect(selected_binary)
    return {
        "component": True,
        "alpha": alpha,
        "selected_binary": selected_binary,
        "bounds": bounds,
        "fraction": float(np.count_nonzero(selected_binary)) / float(alpha.size),
        "height_fraction": bounds[3] / float(alpha.shape[0]),
    }


def validate_future_person_mattes(future_mattes, future_boxes) -> dict:
    """Reject missing or temporally unstable selected-person mattes across a clip."""
    import numpy as np

    if not future_mattes or len(future_mattes) != len(future_boxes):
        raise ValueError("Future mattes and selected boxes must be non-empty and aligned")
    metrics = [
        selected_foreground_metrics(matte, box)
        for matte, box in zip(future_mattes, future_boxes)
    ]
    if any(not metric["component"] for metric in metrics):
        first = next(
            index for index, metric in enumerate(metrics) if not metric["component"]
        )
        raise ValueError(
            "Could not isolate the selected pedestrian foreground "
            f"(future_offset={first})"
        )
    median_fraction = float(np.median([metric["fraction"] for metric in metrics]))
    median_height = float(
        np.median([metric["height_fraction"] for metric in metrics])
    )
    for index, metric in enumerate(metrics):
        fraction = metric["fraction"]
        height = metric["height_fraction"]
        if (
            fraction < MINIMUM_FOREGROUND_FRACTION
            or fraction > MAXIMUM_FOREGROUND_FRACTION
        ):
            raise ValueError(
                "Selected future pedestrian foreground occupies an implausible bbox fraction "
                f"(future_offset={index}, fraction={fraction:.3f})"
            )
        if height < MINIMUM_FOREGROUND_HEIGHT_FRACTION:
            raise ValueError(
                "Selected pedestrian foreground does not span enough of the future body "
                f"(future_offset={index}, height_fraction={height:.3f})"
            )
        if (
            fraction < median_fraction * MINIMUM_RELATIVE_FOREGROUND_FRACTION
            or height < median_height * MINIMUM_RELATIVE_FOREGROUND_HEIGHT
        ):
            raise ValueError(
                "Selected pedestrian foreground changes implausibly across the clip "
                f"(future_offset={index}, fraction={fraction:.3f}, "
                f"median_fraction={median_fraction:.3f}, "
                f"height_fraction={height:.3f}, median_height={median_height:.3f})"
            )
    return {
        "frames_checked": len(metrics),
        "minimum_fraction": min(metric["fraction"] for metric in metrics),
        "maximum_fraction": max(metric["fraction"] for metric in metrics),
        "median_fraction": median_fraction,
        "minimum_height_fraction": min(
            metric["height_fraction"] for metric in metrics
        ),
        "maximum_height_fraction": max(
            metric["height_fraction"] for metric in metrics
        ),
        "median_height_fraction": median_height,
    }


def extract_future_person(future_frame, human_matte, future_box: BBox):
    """Extract the selected person's true future silhouette before camera registration."""
    import numpy as np
    from PIL import Image

    if future_frame.size != human_matte.size:
        raise ValueError("Future frame and human matte dimensions must match")
    x0 = max(0, int(round(future_box.x)))
    y0 = max(0, int(round(future_box.y)))
    x1 = min(future_frame.width, int(round(future_box.x + future_box.w)))
    y1 = min(future_frame.height, int(round(future_box.y + future_box.h)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Future pedestrian bbox does not intersect the frame")
    crop = future_frame.crop((x0, y0, x1, y1)).convert("RGBA")
    metrics = selected_foreground_metrics(human_matte, future_box)
    alpha = metrics["alpha"]
    # Use only the model's confident body pixels. The earlier low threshold and
    # morphology retained a faint halo that made the yellow future person look
    # larger than the real future-frame person even though the crop was not resized.
    if not metrics["component"]:
        raise ValueError("Could not isolate the selected pedestrian foreground")
    selected_binary = metrics["selected_binary"]
    foreground_fraction = metrics["fraction"]
    bounds = metrics["bounds"]
    foreground_height_fraction = metrics["height_fraction"]
    if (
        foreground_fraction < MINIMUM_FOREGROUND_FRACTION
        or foreground_fraction > MAXIMUM_FOREGROUND_FRACTION
    ):
        raise ValueError(
            "Selected future pedestrian foreground occupies an implausible bbox fraction "
            f"(fraction={foreground_fraction:.3f})"
        )
    if foreground_height_fraction < MINIMUM_FOREGROUND_HEIGHT_FRACTION:
        raise ValueError(
            "Selected pedestrian foreground does not span enough of the future body "
            f"(height_fraction={foreground_height_fraction:.3f})"
        )
    # Preserve a ghost-like appearance without changing the future frame's
    # geometry. Opacity is uniform inside the confident future-person boundary,
    # so it cannot add a larger low-alpha fringe.
    mask_image = Image.fromarray(
        np.where(selected_binary > 0, 210, 0).astype(np.uint8),
        mode="L",
    )
    pixels = list(crop.getdata())
    crop.putdata(
        [
            (
                min(255, int(red * 1.15 + 65)),
                min(255, int(green * 1.08 + 45)),
                int(blue * 0.55),
                alpha,
            )
            for red, green, blue, alpha in pixels
        ]
    )
    crop.putalpha(mask_image)
    foot_anchor = (future_box.foot[0] - x0, future_box.foot[1] - y0)
    return crop, foot_anchor, bounds


def validate_future_appearance_transfer(
    future_frame,
    future: BBox,
    transferred,
    foot_anchor: tuple[float, float],
    foreground_bounds: tuple[int, int, int, int],
    paste_origin: tuple[int, int],
    displayed_box: BBox,
    future_to_current_affine,
) -> None:
    """Fail closed unless one global camera transform maps person, box, and foot."""
    x0 = max(0, int(round(future.x)))
    y0 = max(0, int(round(future.y)))
    x1 = min(future_frame.width, int(round(future.x + future.w)))
    y1 = min(future_frame.height, int(round(future.y + future.h)))
    expected_crop_size = (x1 - x0, y1 - y0)
    if transferred.size != expected_crop_size:
        raise ValueError(
            "Transferred pedestrian dimensions changed from the future-frame source crop "
            f"({transferred.size} != {expected_crop_size})"
        )
    foreground_x, foreground_y, foreground_width, foreground_height = foreground_bounds
    source_foreground = BBox(
        paste_origin[0] + foreground_x,
        paste_origin[1] + foreground_y,
        foreground_width,
        foreground_height,
    )
    mapped_foreground = transform_box(
        source_foreground,
        future_to_current_affine,
    )
    mapped_visible_fraction = visible_fraction(
        mapped_foreground,
        future_frame.width,
        future_frame.height,
    )
    if (
        mapped_visible_fraction
        < MINIMUM_CAMERA_COMPENSATED_FOREGROUND_VISIBLE_FRACTION
    ):
        raise ValueError(
            "The camera-compensated future pedestrian would be clipped by the output frame "
            f"(visible_fraction={mapped_visible_fraction:.3f})"
        )
    expected_foot = transform_point(future.foot, future_to_current_affine)
    source_foot = (
        paste_origin[0] + foot_anchor[0],
        paste_origin[1] + foot_anchor[1],
    )
    mapped_source_foot = transform_point(source_foot, future_to_current_affine)
    if math.dist(mapped_source_foot, expected_foot) > 1.0:
        raise ValueError(
            "Camera-compensated future pedestrian foot anchor changed"
        )
    tolerance = 2.0
    if not (
        displayed_box.x <= mapped_foreground.x + tolerance
        and displayed_box.y <= mapped_foreground.y + tolerance
        and displayed_box.x + displayed_box.w + tolerance
        >= mapped_foreground.x + mapped_foreground.w
        and displayed_box.y + displayed_box.h + tolerance
        >= mapped_foreground.y + mapped_foreground.h
    ):
        raise ValueError(
            "Camera-compensated future annotation box does not contain the complete "
            "future foreground"
        )


def warp_future_person_to_current_view(
    transferred,
    paste_origin: tuple[int, int],
    future_to_current_affine,
    canvas_size: tuple[int, int],
):
    """Apply the same global camera transform used for the future bbox and foot."""
    import cv2
    import numpy as np
    from PIL import Image

    layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    layer.paste(transferred, paste_origin)
    warped = cv2.warpPerspective(
        np.asarray(layer),
        np.asarray(future_to_current_affine, dtype=np.float64),
        canvas_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return Image.fromarray(warped, mode="RGBA")


def draw_target_frame(
    marked_current_frame,
    future_source_frame,
    future_human_matte,
    current: BBox,
    future: BBox,
    progress: float,
    future_to_current_affine,
):
    from PIL import Image, ImageDraw

    canvas = marked_current_frame.convert("RGBA")
    transferred, foot_anchor, foreground_bounds = extract_future_person(
        future_source_frame,
        future_human_matte,
        future,
    )
    paste_origin = (
        int(round(future.foot[0] - foot_anchor[0])),
        int(round(future.foot[1] - foot_anchor[1])),
    )
    displayed_box = transform_box(future, future_to_current_affine)
    displayed_foot = transform_point(future.foot, future_to_current_affine)
    validate_future_appearance_transfer(
        future_source_frame,
        future,
        transferred,
        foot_anchor,
        foreground_bounds,
        paste_origin,
        displayed_box,
        future_to_current_affine,
    )
    overlay = warp_future_person_to_current_view(
        transferred,
        paste_origin,
        future_to_current_affine,
        canvas.size,
    )
    draw = ImageDraw.Draw(overlay)
    draw_footprints(draw, current.foot, displayed_foot, progress)
    draw_pedestrian_outline(draw, displayed_box, (255, 221, 77, 230), 3)
    result = Image.alpha_composite(canvas, overlay)
    draw_pedestrian_outline(
        ImageDraw.Draw(result), current, (58, 178, 255, 255), 4
    )
    return result.convert("RGB")


def validate_target_frame(marked_current_frame, target, current: BBox, future: BBox) -> None:
    """Prove that the unencoded target preserves the marked source outside edit regions."""
    from PIL import Image, ImageChops, ImageDraw

    difference = ImageChops.difference(
        marked_current_frame.convert("RGB"), target.convert("RGB")
    )
    if difference.getbbox() is None:
        raise ValueError("Task 108 target frame unexpectedly equals its marked input frame")
    allowed = Image.new("L", marked_current_frame.size, 0)
    draw = ImageDraw.Draw(allowed)
    pad_x = future.w * 0.10 + 8
    pad_y = future.h * 0.08 + 8
    draw.rectangle(
        (
            future.x - pad_x,
            future.y - pad_y,
            future.x + future.w + pad_x,
            future.y + future.h + pad_y,
        ),
        fill=255,
    )
    draw.rectangle(
        (
            current.x - 8,
            current.y - 8,
            current.x + current.w + 8,
            current.y + current.h + 8,
        ),
        fill=255,
    )
    draw.line((current.foot, future.foot), fill=255, width=32)
    outside_mask = Image.eval(allowed, lambda value: 255 - value)
    outside = ImageChops.multiply(
        difference,
        Image.merge("RGB", (outside_mask, outside_mask, outside_mask)),
    )
    if outside.getbbox() is not None:
        raise ValueError("Task 108 target changed pixels outside declared edit regions")


def validate_inputs(config: dict, raw_root: Path) -> dict:
    split = config["split"]
    if split != "train":
        raise ValueError("Task 108 candidates require the MOT17 train split with ground truth")
    sequence = config["sequence"]
    track_id = int(config["track_id"])
    start = int(config["raw_frame_start"])
    input_count = int(config["raw_frame_count"])
    output_count = int(config["rendered_frame_count"])
    horizon = int(config["future_horizon_raw_frames"])
    minimum_visibility = float(config["minimum_visibility"])
    if input_count != output_count + horizon:
        raise ValueError("raw_frame_count must equal rendered_frame_count + future horizon")
    if input_count != 51 or output_count != 31:
        raise ValueError("Task 108 requires a 51-frame input and 31-frame target")
    if horizon != 20:
        raise ValueError("Task 108 future horizon must be 20 Raw frames")
    if float(config["source_fps"]) != 30.0:
        raise ValueError("Task 108 Raw source FPS must be 30")
    if float(config["presentation_fps"]) != 10.0:
        raise ValueError("Task 108 presentation FPS must be 10")
    if minimum_visibility != 0.9:
        raise ValueError("Task 108 minimum visibility must be 0.9")
    minimum_visible_fraction = float(config["minimum_bbox_visible_fraction"])
    maximum_other_iou = float(config["maximum_other_pedestrian_iou"])
    minimum_displacement = float(config["minimum_normalized_future_displacement"])
    maximum_iou = float(config["maximum_current_future_iou"])
    if minimum_visible_fraction != 0.8:
        raise ValueError("Task 108 minimum bbox visible fraction must be 0.8")
    if maximum_other_iou != 0.05:
        raise ValueError("Task 108 maximum other-pedestrian IoU must be 0.05")
    if minimum_displacement != 0.25:
        raise ValueError("Task 108 minimum normalized future displacement must be 0.25")
    if maximum_iou != 0.5:
        raise ValueError("Task 108 maximum current/future IoU must be 0.5")
    if int(config["output_width"]) != 640 or int(config["output_height"]) != 360:
        raise ValueError("Task 108 output size must be 640x360")
    if min(start, input_count, output_count, horizon) < 1:
        raise ValueError("Frame parameters must be positive")
    if float(config["source_fps"]) <= 0 or float(config["presentation_fps"]) <= 0:
        raise ValueError("Source and presentation FPS must be positive")

    frame_dir = resolve_frame_dir(raw_root, split, sequence)
    gt_path = resolve_gt_path(raw_root, split)
    annotations = load_track_annotations(gt_path, sequence, track_id)
    from PIL import Image

    first_image = Image.open(frame_path(frame_dir, start))
    source_width, source_height = first_image.size
    required_frames = range(start, start + input_count)
    for frame_no in required_frames:
        frame_path(frame_dir, frame_no)
        if frame_no not in annotations:
            raise ValueError(f"Missing track annotation for frame {frame_no}")
        annotation = annotations[frame_no]
        if annotation.class_id != 1 or annotation.confidence != 1:
            raise ValueError(f"Unexpected class/confidence for frame {frame_no}")
        if annotation.visibility < minimum_visibility:
            raise ValueError(
                f"Visibility {annotation.visibility:.6f} below {minimum_visibility:.6f} at frame {frame_no}"
            )
        if visible_fraction(annotation.bbox, source_width, source_height) < minimum_visible_fraction:
            raise ValueError(f"Track bbox is insufficiently visible at frame {frame_no}")
    observed_other_iou = maximum_other_pedestrian_iou(
        gt_path,
        sequence,
        track_id,
        annotations,
        required_frames,
    )
    if observed_other_iou > maximum_other_iou:
        raise ValueError(
            f"Other-pedestrian IoU {observed_other_iou:.6f} exceeds the task threshold"
        )
    normalized_displacements: list[float] = []
    pair_ious: list[float] = []
    for frame_no in range(start, start + output_count):
        current = annotations[frame_no].bbox
        future = annotations[frame_no + horizon].bbox
        displacement = math.dist(current.foot, future.foot) / current.h
        overlap = box_iou(current, future)
        if displacement < minimum_displacement:
            raise ValueError(
                f"Future displacement {displacement:.6f} is below the task threshold at frame {frame_no}"
            )
        if overlap > maximum_iou:
            raise ValueError(
                f"Current/future IoU {overlap:.6f} exceeds the task threshold at frame {frame_no}"
            )
        normalized_displacements.append(displacement)
        pair_ious.append(overlap)
    observed_visibility = [annotations[frame].visibility for frame in required_frames]
    return {
        "candidate_id": config["candidate_id"],
        "frame_dir": str(frame_dir),
        "groundtruth": str(gt_path),
        "track_boxes": len(annotations),
        "input_frames": input_count,
        "target_frames": output_count,
        "future_horizon_raw_frames": horizon,
        "source_horizon_seconds": horizon / float(config["source_fps"]),
        "presentation_gap_seconds": horizon / float(config["presentation_fps"]),
        "minimum_observed_visibility": min(observed_visibility),
        "maximum_observed_visibility": max(observed_visibility),
        "maximum_other_pedestrian_iou": observed_other_iou,
        "minimum_normalized_future_displacement": min(normalized_displacements),
        "maximum_current_future_iou": max(pair_ious),
        "status": "valid",
    }
