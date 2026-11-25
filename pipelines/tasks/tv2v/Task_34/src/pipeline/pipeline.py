"""Penn Action RGB-to-13-joint point-light-motion pipeline."""
from __future__ import annotations

import io
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

# Keep the sealed CPU pose graph and numerical libraries single-threaded.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("GLOG_minloglevel", "2")

import boto3
import cv2
import numpy as np
from rtmlib import RTMPose
from scipy.io import loadmat
from scipy.signal import medfilt, savgol_filter

from core import (TaskSample, compute_sample_fingerprint, publish_sample, resolve_clean_commit,
                  sample_exists, validate_sample, video_metadata, write_sample)
from . import config as defaults

@dataclass(frozen=True)
class Candidate:
    sequence_id: str
    frame_names: tuple[str, ...]
    action: str
    split: int
    x: np.ndarray
    y: np.ndarray
    visibility: np.ndarray
    bbox: np.ndarray
    dimensions: tuple[int, int]
    source_sequence_frame_count: int
    source_frame_start_zero_based: int
    source_frame_end_zero_based: int
    window_ordinal: int
    tail_aligned: bool
    selection_sha256: str
    bbox_tail_repaired: bool

    @property
    def source_id(self) -> str:
        return (
            f"{self.sequence_id}:frames="
            f"{self.source_frame_start_zero_based + 1:06d}-"
            f"{self.source_frame_end_zero_based + 1:06d}"
        )

    @property
    def window_id(self) -> str:
        return self.source_id

    @property
    def frame_count(self) -> int: return len(self.frame_names)

    @property
    def visible_joint_count(self) -> int:
        return int(np.count_nonzero(self.visibility))

    @property
    def occluded_joint_count(self) -> int:
        return int(self.visibility.size - self.visible_joint_count)

    @property
    def all_invisible_frame_count(self) -> int:
        return int(np.count_nonzero(~np.any(self.visibility.astype(bool), axis=1)))

def _window_starts(frame_count: int) -> tuple[int, ...]:
    if frame_count <= defaults.WINDOW_SIZE:
        return (0,)
    starts = list(range(0, frame_count - defaults.WINDOW_SIZE + 1, defaults.STRIDE))
    tail_start = frame_count - defaults.WINDOW_SIZE
    if starts[-1] != tail_start:
        starts.append(tail_start)
    return tuple(starts)


def enumerate_candidates(archive: tarfile.TarFile) -> list[Candidate]:
    names={m.name for m in archive.getmembers() if m.isfile()}
    frames: dict[str, list[str]]={}
    for name in names:
        hit=re.fullmatch(r"Penn_Action/frames/(\d{4})/(\d+)\.jpg",name)
        if hit: frames.setdefault(hit.group(1),[]).append(name)
    primary_windows: list[Candidate] = []
    extra_windows: list[Candidate] = []
    sequence_count = 0
    bbox_tail_repairs: set[str] = set()
    for seq in sorted(frames):
        label=f"Penn_Action/labels/{seq}.mat"
        if label not in names: continue
        frame_names=tuple(sorted(frames[seq],key=lambda n:int(Path(n).stem)))
        data=loadmat(io.BytesIO(archive.extractfile(label).read()),squeeze_me=True,struct_as_record=False)
        x,y,v=(np.asarray(data[k]) for k in ('x','y','visibility'))
        bbox=np.asarray(data['bbox'], dtype=float)
        dimensions=np.asarray(data['dimensions']).astype(int).reshape(-1)
        n=int(data['nframes'])
        bbox_tail_repaired = False
        if (seq in defaults.BBOX_TAIL_REPAIR_SEQUENCE_IDS
                and bbox.shape == (n - 1, 4) and np.isfinite(bbox).all()):
            bbox = np.vstack((bbox, bbox[-1]))
            bbox_tail_repaired = True
            bbox_tail_repairs.add(seq)
        expected=list(range(1,n+1))
        if (x.shape!=(n,13) or y.shape!=x.shape or v.shape!=x.shape or
                bbox.shape != (n, 4) or not np.isfinite(bbox).all() or
                dimensions.size < 2 or dimensions[0] < 2 or dimensions[1] < 2 or
                not np.isfinite(x).all() or not np.isfinite(y).all() or
                not np.isin(v,(0,1)).all() or
                [int(Path(nm).stem) for nm in frame_names]!=expected):
            continue
        sequence_count += 1
        starts = _window_starts(n)
        for ordinal, start in enumerate(starts):
            stop = min(start + defaults.WINDOW_SIZE, n)
            selection_sha256 = hashlib.sha256(
                (
                    f"{defaults.WINDOW_SELECTION_SALT}:{seq}:"
                    f"{start}:{stop}"
                ).encode("utf-8")
            ).hexdigest()
            candidate = Candidate(
                seq, frame_names[start:stop], str(data['action']), int(data['train']),
                x[start:stop], y[start:stop], v[start:stop], bbox[start:stop],
                (int(dimensions[0]), int(dimensions[1])), n, start, stop - 1,
                ordinal, bool(start == n - defaults.WINDOW_SIZE and start % defaults.STRIDE),
                selection_sha256, bbox_tail_repaired,
            )
            (primary_windows if ordinal == 0 else extra_windows).append(candidate)
    if sequence_count != defaults.EXPECTED_SOURCE_SEQUENCE_COUNT:
        raise ValueError(
            f"expected {defaults.EXPECTED_SOURCE_SEQUENCE_COUNT} Penn sequences, got {sequence_count}"
        )
    if bbox_tail_repairs != set(defaults.BBOX_TAIL_REPAIR_SEQUENCE_IDS):
        raise ValueError(
            "Penn bbox tail repairs disagree with the sealed two-sequence exception: "
            f"{sorted(bbox_tail_repairs)}"
        )
    raw_windows = primary_windows + extra_windows
    if len(raw_windows) != defaults.RAW_WINDOW_CANDIDATE_COUNT:
        raise ValueError(
            f"expected {defaults.RAW_WINDOW_CANDIDATE_COUNT} raw Penn windows, got {len(raw_windows)}"
        )
    selected_extras = sorted(
        extra_windows,
        key=lambda item: (item.selection_sha256, item.sequence_id, item.source_frame_start_zero_based),
    )[:defaults.EXTRA_WINDOW_COUNT]
    selected = sorted(
        primary_windows + selected_extras,
        key=lambda item: (
            item.sequence_id,
            item.source_frame_start_zero_based,
            item.source_frame_end_zero_based,
        ),
    )
    if len(selected) != defaults.EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"expected {defaults.EXPECTED_SAMPLE_COUNT} selected Penn windows, got {len(selected)}"
        )
    if len({candidate.source_id for candidate in selected}) != len(selected):
        raise ValueError("Penn window selection contains duplicate source identities")
    return selected

def _letterbox(image: np.ndarray) -> tuple[np.ndarray,float,int,int]:
    h,w=image.shape[:2]; scale=min(defaults.WIDTH/w,defaults.HEIGHT/h); nw,nh=round(w*scale),round(h*scale); ox,oy=(defaults.WIDTH-nw)//2,(defaults.HEIGHT-nh)//2
    canvas=np.zeros((defaults.HEIGHT,defaults.WIDTH,3),np.uint8); canvas[oy:oy+nh,ox:ox+nw]=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA)
    return canvas,scale,ox,oy

def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_pose_runtime(estimator: RTMPose) -> dict[str, str]:
    model_path = Path(estimator.onnx_model)
    observed = {
        "rtmlib_version": importlib.metadata.version("rtmlib"),
        "onnxruntime_version": importlib.metadata.version("onnxruntime"),
        "rtmpose_model_sha256": _sha256_path(model_path),
    }
    expected = {
        "rtmlib_version": defaults.RTMLIB_VERSION,
        "onnxruntime_version": defaults.ONNXRUNTIME_VERSION,
        "rtmpose_model_sha256": defaults.RTMPOSE_MODEL_SHA256,
    }
    if observed != expected:
        raise RuntimeError(f"unsealed pose runtime: expected={expected}, observed={observed}")
    return observed


def _official_pose(
        candidate: Candidate, width: int, height: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Map the declared one-based annotation canvas independently onto the paired RGB canvas."""
    annotation_height, annotation_width = candidate.dimensions
    source_x = (candidate.x - 1.0) * (width - 1) / (annotation_width - 1) + 1.0
    source_y = (candidate.y - 1.0) * (height - 1) / (annotation_height - 1) + 1.0
    visible = candidate.visibility.astype(bool)
    declared_in_frame = (
        (candidate.x >= 1) & (candidate.x <= annotation_width) &
        (candidate.y >= 1) & (candidate.y <= annotation_height)
    )
    mapped_in_frame = (
        (source_x >= 1) & (source_x <= width) &
        (source_y >= 1) & (source_y <= height)
    )
    visible_in_frame = visible & declared_in_frame & mapped_in_frame
    reliable_in_frame = (
        declared_in_frame & mapped_in_frame &
        (candidate.x > defaults.OFFICIAL_SENTINEL_MAX_COORDINATE) &
        (candidate.y > defaults.OFFICIAL_SENTINEL_MAX_COORDINATE)
    )
    visible_out_of_bounds = int(np.count_nonzero(visible & ~declared_in_frame))
    return (
        np.stack((source_x, source_y), axis=2), visible_in_frame,
        reliable_in_frame, visible_out_of_bounds,
    )


MEDIAPIPE_TO_PENN = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
LIMB_EDGES = ((1, 3), (3, 5), (2, 4), (4, 6), (7, 9), (9, 11), (8, 10), (10, 12))
CONNECTIVITY_EDGES = LIMB_EDGES + (
    (0, 1), (0, 2), (1, 2), (7, 8),
    (1, 7), (1, 8), (2, 7), (2, 8),
)


def _largest_connected_joint_set(available: np.ndarray) -> np.ndarray:
    """Keep one deterministic anatomical component; never render detached point groups."""
    available = np.asarray(available, dtype=bool)
    if available.shape != (13,):
        raise ValueError("Penn availability must contain exactly 13 joints")
    seen: set[int] = set()
    components: list[list[int]] = []
    for start in np.flatnonzero(available):
        start = int(start)
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for first, second in CONNECTIVITY_EDGES:
                neighbor = second if first == current else first if second == current else None
                if neighbor is not None and available[neighbor] and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    selected = np.zeros(13, dtype=bool)
    if not components:
        return selected
    best = max(components, key=lambda item: (len(item), int(0 in item), -min(item)))
    selected[best] = True
    return selected


RTMPOSE_COCO_TO_PENN = (None, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


def _rtm_mapped_bbox(candidate: Candidate, width: int, height: int) -> np.ndarray:
    annotation_height, annotation_width = candidate.dimensions
    bbox = np.asarray(candidate.bbox, dtype=float).copy()
    bbox[:, (0, 2)] = (
        (bbox[:, (0, 2)] - 1.0) * (width - 1) / max(annotation_width - 1, 1)
    )
    bbox[:, (1, 3)] = (
        (bbox[:, (1, 3)] - 1.0) * (height - 1) / max(annotation_height - 1, 1)
    )
    return bbox


def _rtm_expanded_crop(
        image: np.ndarray, bbox: np.ndarray,
        ) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox]
    if x2 <= x1 or y2 <= y1:
        return image.copy(), (0, 0)
    box_width, box_height = x2 - x1, y2 - y1
    expansion = defaults.RTMPOSE_BBOX_EXPANSION
    x1 -= box_width * expansion
    x2 += box_width * expansion
    y1 -= box_height * expansion
    y2 += box_height * expansion
    left = max(0, int(math.floor(x1)))
    top = max(0, int(math.floor(y1)))
    right = min(width, int(math.ceil(x2)) + 1)
    bottom = min(height, int(math.ceil(y2)) + 1)
    if right - left < 32 or bottom - top < 32:
        return image.copy(), (0, 0)
    return image[top:bottom, left:right].copy(), (left, top)


def _rtm_rotate(image: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 0:
        return image
    if rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"unsupported RTMPose rotation: {rotation}")


def _rtm_inverse_rotate(
        points: np.ndarray, rotation: int, original_shape: tuple[int, int],
        ) -> np.ndarray:
    height, width = original_shape
    output = np.asarray(points, dtype=float).copy()
    x = points[:, 0]
    y = points[:, 1]
    if rotation == 0:
        return output
    if rotation == 90:
        output[:, 0] = y
        output[:, 1] = height - 1 - x
    elif rotation == 180:
        output[:, 0] = width - 1 - x
        output[:, 1] = height - 1 - y
    elif rotation == 270:
        output[:, 0] = width - 1 - y
        output[:, 1] = x
    else:
        raise ValueError(f"unsupported RTMPose rotation: {rotation}")
    return output


def _rtm_coco_to_penn(
        keypoints: np.ndarray, scores: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
    points = np.full((13, 2), np.nan, dtype=float)
    confidence = np.zeros(13, dtype=float)
    face = np.asarray(keypoints[:5], dtype=float)
    face_scores = np.asarray(scores[:5], dtype=float)
    usable_face = np.isfinite(face).all(axis=1) & (face_scores >= 0.05)
    if np.any(usable_face):
        weights = np.maximum(face_scores[usable_face], 0.05)
        points[0] = np.average(face[usable_face], axis=0, weights=weights)
        confidence[0] = float(np.max(face_scores[usable_face]))
    for penn_index, coco_index in enumerate(RTMPOSE_COCO_TO_PENN[1:], start=1):
        assert coco_index is not None
        points[penn_index] = keypoints[coco_index]
        confidence[penn_index] = scores[coco_index]
    return points, confidence


def _rtm_infer_candidates(
        estimator: RTMPose, image: np.ndarray, bbox: np.ndarray, rotation: int,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
    crop, (left, top) = _rtm_expanded_crop(image, bbox)
    rotated = _rtm_rotate(crop, rotation)
    keypoints, scores = estimator(rotated)
    if keypoints is None or len(keypoints) == 0:
        return []
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for person_points, person_scores in zip(np.asarray(keypoints), np.asarray(scores)):
        points, confidence = _rtm_coco_to_penn(person_points, person_scores)
        points = _rtm_inverse_rotate(points, rotation, crop.shape[:2])
        points += np.asarray([left, top], dtype=float)
        candidates.append((points, confidence))
    return candidates


def _rtm_anchor_metrics(
        points: np.ndarray, confidence: np.ndarray,
        official_points: np.ndarray, official_visible: np.ndarray,
        diagonal: float,
        ) -> tuple[float, int]:
    common = (
        official_visible
        & np.isfinite(official_points).all(axis=1)
        & np.isfinite(points).all(axis=1)
        & (confidence >= 0.05)
    )
    count = int(np.count_nonzero(common))
    if count == 0:
        return float("inf"), 0
    errors = np.linalg.norm(points[common] - official_points[common], axis=1) / diagonal
    return float(np.median(errors)), count


def _rtm_choose_candidate(
        candidates: list[tuple[np.ndarray, np.ndarray]],
        official_points: np.ndarray, official_visible: np.ndarray,
        diagonal: float, previous: np.ndarray | None,
        ) -> tuple[np.ndarray, np.ndarray, float, int] | None:
    ranked = []
    for points, confidence in candidates:
        error, anchors = _rtm_anchor_metrics(
            points, confidence, official_points, official_visible, diagonal
        )
        temporal = 0.0
        if previous is not None:
            common = np.isfinite(previous).all(axis=1) & np.isfinite(points).all(axis=1)
            if np.any(common):
                temporal = float(np.median(
                    np.linalg.norm(points[common] - previous[common], axis=1)
                ) / diagonal)
        anchor_rank = error if anchors >= 3 else 0.20 + temporal
        ranked.append((
            (anchor_rank, temporal, -float(np.mean(confidence))),
            (points, confidence, error, anchors),
        ))
    return min(ranked, key=lambda item: item[0])[1] if ranked else None


def _rtm_choose_orientation(
        estimator: RTMPose, frames: list[np.ndarray], candidate: Candidate,
        mapped_bbox: np.ndarray, official_points: np.ndarray,
        official_visible: np.ndarray, active_frames: np.ndarray,
        ) -> tuple[int, dict[str, float | None], tuple[int, ...], float | None]:
    diagonal = float(np.hypot(frames[0].shape[1], frames[0].shape[0]))
    bbox_width = mapped_bbox[:, 2] - mapped_bbox[:, 0]
    bbox_height = mapped_bbox[:, 3] - mapped_bbox[:, 1]
    valid_bbox = (bbox_width > 0) & (bbox_height > 0)
    bbox_ratio = (
        float(np.median(bbox_width[valid_bbox] / bbox_height[valid_bbox]))
        if np.any(valid_bbox) else None
    )
    orientation_order = (
        tuple(
            value for value in defaults.RTMPOSE_ORIENTATION_ORDER
            if value in (90, 270)
        )
        if bbox_ratio is not None
        and bbox_ratio >= defaults.RTMPOSE_LANDSCAPE_ROTATION_RATIO
        else defaults.RTMPOSE_ORIENTATION_ORDER
    )
    active_indices = np.flatnonzero(active_frames)
    if active_indices.size == 0:
        raise ValueError(f"{candidate.source_id}: no active RTMPose shot")
    probes = sorted(set(int(active_indices[index]) for index in np.linspace(
        0, active_indices.size - 1, min(7, active_indices.size), dtype=int
    )))
    statistics: dict[int, tuple[float, int]] = {}
    for rotation in orientation_order:
        errors: list[float] = []
        anchor_total = 0
        previous = None
        for frame_index in probes:
            selected = _rtm_choose_candidate(
                _rtm_infer_candidates(
                    estimator, frames[frame_index], mapped_bbox[frame_index], rotation
                ),
                official_points[frame_index], official_visible[frame_index],
                diagonal, previous,
            )
            if selected is None:
                continue
            points, _, error, anchors = selected
            previous = points
            if math.isfinite(error) and anchors >= 3:
                errors.append(error)
                anchor_total += anchors
        statistics[rotation] = (
            float(np.median(errors)) if errors else float("inf"), anchor_total
        )
    selected_rotation = min(
        orientation_order,
        key=lambda rotation: (
            statistics[rotation][0],
            -statistics[rotation][1],
            orientation_order.index(rotation),
        ),
    )
    return selected_rotation, {
        str(rotation): (
            statistics[rotation][0] if math.isfinite(statistics[rotation][0]) else None
        )
        for rotation in orientation_order
    }, orientation_order, bbox_ratio


def _rtm_detect_cuts(frames: list[np.ndarray]) -> list[int]:
    cuts: list[int] = []
    previous = cv2.resize(
        cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY),
        defaults.RTMPOSE_CUT_ANALYSIS_SIZE,
    )
    for index, frame in enumerate(frames[1:], start=1):
        current = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            defaults.RTMPOSE_CUT_ANALYSIS_SIZE,
        )
        difference = float(np.mean(cv2.absdiff(previous, current))) / 255.0
        if difference > defaults.RTMPOSE_CUT_MEAN_ABSDIFF_THRESHOLD:
            cuts.append(index)
        previous = current
    return cuts


def _rtm_render_topology(
        candidate: Candidate, mapped_bbox: np.ndarray,
        width: int, height: int,
        ) -> tuple[np.ndarray, dict]:
    touches_edge = (
        (mapped_bbox[:, 0] <= 2) | (mapped_bbox[:, 1] <= 2)
        | (mapped_bbox[:, 2] >= width - 3) | (mapped_bbox[:, 3] >= height - 3)
    )
    median_bbox = np.median(mapped_bbox, axis=0)
    median_width = float(median_bbox[2] - median_bbox[0])
    median_height = float(median_bbox[3] - median_bbox[1])
    partial_body = bool(
        np.mean(touches_edge) >= 0.50
        or (median_height < 0.35 * height and median_width > 0.60 * width)
    )
    visible_coverage = np.mean(candidate.visibility.astype(bool), axis=0)
    topology = np.ones(13, dtype=bool)
    policy = "full-body Penn bbox; complete RTMPose topology"
    if partial_body:
        supported = visible_coverage >= 0.40
        for arm in ((1, 3, 5), (2, 4, 6)):
            if np.count_nonzero(supported[list(arm)]) >= 2:
                supported[list(arm)] = True
        connected = _largest_connected_joint_set(supported)
        if np.count_nonzero(connected) < 4:
            connected = _largest_connected_joint_set(visible_coverage >= 0.20)
        if np.count_nonzero(connected) >= 4:
            topology = connected
            policy = "partial-body Penn bbox; connected visibility-supported RTMPose topology"
        else:
            policy = "partial-body Penn bbox without four official supports; complete RTMPose topology"
    return topology, {
        "render_topology_policy": policy,
        "partial_body_source": partial_body,
        "bbox_edge_touch_frame_fraction": float(np.mean(touches_edge)),
        "median_bbox_width_fraction": median_width / width,
        "median_bbox_height_fraction": median_height / height,
        "official_visible_coverage_by_joint": [float(value) for value in visible_coverage],
        "sequence_stable_joint_indices": [int(index) for index in np.flatnonzero(topology)],
        "sequence_stable_joint_count": int(np.count_nonzero(topology)),
    }


def _rtm_temporal_refine(
        points: np.ndarray, confidence: np.ndarray, diagonal: float,
        cuts: list[int], active_joints: np.ndarray,
        active_frames: np.ndarray, width: int, height: int,
        ) -> tuple[np.ndarray, dict]:
    refined = np.asarray(points, dtype=float).copy()
    in_frame = (
        (refined[:, :, 0] >= 0) & (refined[:, :, 0] < width)
        & (refined[:, :, 1] >= 0) & (refined[:, :, 1] < height)
    )
    reliable = (
        np.isfinite(refined).all(axis=2)
        & in_frame
        & (confidence >= defaults.RTMPOSE_MIN_JOINT_CONFIDENCE)
        & np.broadcast_to(active_joints, confidence.shape)
    )
    rejected_outliers = 0
    for joint in np.flatnonzero(active_joints):
        for axis in range(2):
            values = refined[:, joint, axis]
            finite_values = np.where(np.isfinite(values), values, 0.0)
            median_values = medfilt(finite_values, kernel_size=3)
            reject = (
                np.abs(values - median_values) > 0.10 * diagonal
            ) & (confidence[:, joint] < 0.45)
            reliable[reject, joint] = False
            rejected_outliers += int(np.count_nonzero(reject))

    boundaries = [0, *cuts, len(refined)]
    interpolated = 0
    edge_held = 0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if not np.any(active_frames[start:stop]):
            continue
        if not np.all(active_frames[start:stop]):
            raise ValueError("RTMPose shot activity must change only at a camera cut")
        frame_axis = np.arange(start, stop, dtype=float)
        for joint in np.flatnonzero(active_joints):
            valid_indices = np.flatnonzero(reliable[start:stop, joint]) + start
            if valid_indices.size == 0:
                finite = np.isfinite(refined[start:stop, joint]).all(axis=1)
                valid_indices = np.flatnonzero(finite) + start
            if valid_indices.size == 0:
                raise ValueError(
                    f"RTMPose joint {joint} has no estimate inside segment {start}:{stop}"
                )
            missing = ~reliable[start:stop, joint]
            for axis in range(2):
                refined[start:stop, joint, axis] = np.interp(
                    frame_axis, valid_indices, refined[valid_indices, joint, axis]
                )
            local_valid = valid_indices - start
            inside = (
                (np.arange(stop - start) >= local_valid[0])
                & (np.arange(stop - start) <= local_valid[-1])
            )
            interpolated += int(np.count_nonzero(missing & inside))
            edge_held += int(np.count_nonzero(missing & ~inside))
        segment_length = stop - start
        window = min(7, segment_length if segment_length % 2 == 1 else segment_length - 1)
        if window >= 5:
            refined[start:stop] = savgol_filter(
                refined[start:stop], window, 2, axis=0, mode="interp"
            )
    before_clip = refined.copy()
    refined[:, :, 0] = np.clip(refined[:, :, 0], 0, width - 1)
    refined[:, :, 1] = np.clip(refined[:, :, 1], 0, height - 1)
    clipped = int(np.count_nonzero(
        np.any(before_clip != refined, axis=2)[active_frames][:, active_joints]
    ))
    return refined, {
        "rtmpose_low_confidence_or_missing_slot_count": int(
            np.count_nonzero(~reliable[active_frames][:, active_joints])
        ),
        "rtmpose_rejected_temporal_outlier_slot_count": rejected_outliers,
        "rtmpose_same_track_interpolated_slot_count": interpolated,
        "rtmpose_same_track_edge_held_slot_count": edge_held,
        "rtmpose_canvas_boundary_clip_slot_count": clipped,
    }


def _complete_stable_track(
        points: np.ndarray, reliable: np.ndarray, stable_joints: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Fill retained same-joint coordinates without changing the sequence-wide joint set."""
    points = np.asarray(points, dtype=float).copy()
    reliable = np.asarray(reliable, dtype=bool)
    stable_joints = np.asarray(stable_joints, dtype=bool)
    if points.ndim != 3 or points.shape[1:] != (13, 2):
        raise ValueError("Penn track must have shape frames x 13 x 2")
    if reliable.shape != points.shape[:2] or stable_joints.shape != (13,):
        raise ValueError("stable-track masks disagree with Penn points")
    frame_indices = np.arange(points.shape[0], dtype=float)
    interpolated = 0
    edge_held = 0
    for joint in np.flatnonzero(stable_joints):
        valid_indices = np.flatnonzero(reliable[:, joint])
        if valid_indices.size == 0:
            raise ValueError(f"stable Penn joint {joint} has no reliable coordinate")
        missing = ~reliable[:, joint]
        if not np.any(missing):
            continue
        points[:, joint, 0] = np.interp(
            frame_indices, valid_indices, points[valid_indices, joint, 0]
        )
        points[:, joint, 1] = np.interp(
            frame_indices, valid_indices, points[valid_indices, joint, 1]
        )
        interpolated += int(np.count_nonzero(
            missing & (frame_indices >= valid_indices[0]) & (frame_indices <= valid_indices[-1])
        ))
        edge_held += int(np.count_nonzero(
            missing & ((frame_indices < valid_indices[0]) | (frame_indices > valid_indices[-1]))
        ))
    valid_track = np.broadcast_to(stable_joints, points.shape[:2]).copy()
    return points, valid_track, interpolated, edge_held


def _resample_official_track(points: np.ndarray, frame_count: int) -> np.ndarray:
    """Linearly resample one complete official track on normalized source time."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (13, 2) or frame_count <= 0:
        raise ValueError("official donor track or requested frame count is invalid")
    source_position = np.linspace(0.0, 1.0, points.shape[0])
    target_position = np.linspace(0.0, 1.0, frame_count)
    output = np.empty((frame_count, 13, 2), dtype=float)
    for joint in range(13):
        for axis in range(2):
            output[:, joint, axis] = np.interp(
                target_position, source_position, points[:, joint, axis]
            )
    return output


def _fit_no_reflection_similarity(
        source: np.ndarray, target: np.ndarray,
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit target = scale * source @ rotation + translation without reflection."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if (source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or
            source.shape[0] < defaults.OFFICIAL_DONOR_MIN_ANCHORS):
        raise ValueError("official donor similarity anchors are insufficient")
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    centered_source = source - source_mean
    centered_target = target - target_mean
    left, singular, right = np.linalg.svd(centered_source.T @ centered_target)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        singular[-1] *= -1
        rotation = left @ right
    denominator = float(np.sum(centered_source ** 2))
    if denominator <= 1e-9:
        raise ValueError("official donor anchors are degenerate")
    scale = float(np.sum(singular) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("official donor similarity scale is invalid")
    translation = target_mean - scale * source_mean @ rotation
    transformed = scale * source @ rotation + translation
    errors = np.linalg.norm(transformed - target, axis=1)
    return scale, rotation, translation, errors


class OfficialDonorLibrary:
    """Lazily cache complete same-action official tracks for deterministic completion."""

    def __init__(self, candidates: list[Candidate]):
        self._candidates = tuple(candidates)
        self._cache: dict[tuple[str, int, int], tuple[tuple[Candidate, np.ndarray], ...]] = {}

    def tracks(self, action: str, width: int, height: int) -> tuple[tuple[Candidate, np.ndarray], ...]:
        key = (action, width, height)
        if key not in self._cache:
            donors: list[tuple[Candidate, np.ndarray]] = []
            for candidate in self._candidates:
                if candidate.action != action:
                    continue
                points, _, reliable, visible_out_of_bounds = _official_pose(
                    candidate, width, height
                )
                if visible_out_of_bounds:
                    continue
                activity = ~_long_invisible_interval_mask(candidate.visibility)
                if not np.any(activity):
                    activity = np.ones(candidate.frame_count, dtype=bool)
                stable = (
                    np.count_nonzero(reliable[activity], axis=0) / np.count_nonzero(activity)
                    >= defaults.OFFICIAL_STABLE_MIN_COVERAGE
                )
                if not np.all(stable):
                    continue
                completed, _, _, _ = _complete_stable_track(points, reliable, stable)
                donors.append((candidate, completed))
            self._cache[key] = tuple(sorted(donors, key=lambda item: item[0].sequence_id))
        return self._cache[key]


def _prepare_official_donor_track(
        candidate: Candidate, width: int, height: int,
        official_points: np.ndarray, official_reliable: np.ndarray,
        official_anchors: np.ndarray, donor_library: OfficialDonorLibrary,
        stats: dict,
        ) -> tuple[np.ndarray, np.ndarray] | None:
    """Complete one partial source from one whole same-action official donor."""
    anchor_count = int(np.count_nonzero(official_anchors))
    if anchor_count < defaults.OFFICIAL_DONOR_MIN_ANCHORS:
        return None
    anchor_points, _, _, _ = _complete_stable_track(
        official_points, official_reliable, official_anchors
    )
    diagonal = float(np.hypot(width, height))
    qualified: list[dict] = []
    donor_candidate_count = 0
    for donor_candidate, donor_points in donor_library.tracks(candidate.action, width, height):
        if donor_candidate.sequence_id == candidate.sequence_id:
            continue
        donor_candidate_count += 1
        resampled = _resample_official_track(donor_points, candidate.frame_count)
        completed = np.empty_like(resampled)
        frame_medians: list[float] = []
        frame_maxima: list[float] = []
        all_errors: list[float] = []
        try:
            for frame_index in range(candidate.frame_count):
                scale, rotation, translation, errors = _fit_no_reflection_similarity(
                    resampled[frame_index, official_anchors],
                    anchor_points[frame_index, official_anchors],
                )
                completed[frame_index] = (
                    scale * resampled[frame_index] @ rotation + translation
                )
                completed[frame_index, official_anchors] = anchor_points[
                    frame_index, official_anchors
                ]
                normalized_errors = errors / diagonal
                frame_medians.append(float(np.median(normalized_errors)))
                frame_maxima.append(float(np.max(normalized_errors)))
                all_errors.extend(float(item) for item in normalized_errors)
        except (ValueError, np.linalg.LinAlgError):
            continue
        in_frame = (
            np.isfinite(completed).all(axis=2) &
            (completed[:, :, 0] >= 1) & (completed[:, :, 0] <= width) &
            (completed[:, :, 1] >= 1) & (completed[:, :, 1] <= height)
        )
        stable_topology = _largest_connected_joint_set(np.all(in_frame, axis=0))
        stable_count = int(np.count_nonzero(stable_topology))
        topology_anchor_count = int(np.count_nonzero(stable_topology & official_anchors))
        median_error = float(np.median(frame_medians))
        maximum_frame_median = float(np.max(frame_medians))
        percentile_95_error = float(np.percentile(all_errors, 95))
        maximum_error = float(np.max(frame_maxima))
        if (
                stable_count < defaults.OFFICIAL_DONOR_STABLE_MIN_CONNECTED_JOINTS or
                topology_anchor_count < defaults.OFFICIAL_DONOR_MIN_TOPOLOGY_ANCHORS or
                median_error > defaults.OFFICIAL_DONOR_MAX_MEDIAN_DIAG or
                maximum_frame_median > defaults.OFFICIAL_DONOR_MAX_FRAME_MEDIAN_DIAG or
                percentile_95_error > defaults.OFFICIAL_DONOR_MAX_ANCHOR_P95_DIAG):
            continue
        qualified.append({
            "candidate": donor_candidate,
            "points": completed,
            "topology": stable_topology,
            "stable_count": stable_count,
            "topology_anchor_count": topology_anchor_count,
            "median_error": median_error,
            "maximum_frame_median": maximum_frame_median,
            "percentile_95_error": percentile_95_error,
            "maximum_error": maximum_error,
            "out_of_frame_slot_count": int(np.count_nonzero(~in_frame)),
        })
    stats["official_donor_candidate_count"] = donor_candidate_count
    stats["official_donor_qualified_candidate_count"] = len(qualified)
    if not qualified:
        return None
    selected = min(
        qualified,
        key=lambda item: (
            -item["stable_count"], item["median_error"],
            item["maximum_frame_median"], item["percentile_95_error"],
            item["maximum_error"],
            item["candidate"].sequence_id,
        ),
    )
    stable = selected["topology"]
    stable_count = selected["stable_count"]
    stable_indices = [int(index) for index in np.flatnonzero(stable)]
    stable_slots = np.broadcast_to(stable, official_reliable.shape)
    anchor_slots = stable_slots & np.broadcast_to(official_anchors, official_reliable.shape)
    track_valid = stable_slots.copy()
    stats.update({
        "pose_alignment_mode": "official-donor-sequence-completion",
        "sequence_coordinate_source": "official-donor-completed",
        "sequence_topology_policy": "sequence-stable",
        "sequence_stable_joint_indices": stable_indices,
        "sequence_stable_joint_count": stable_count,
        "official_visible_anchor_joint_count": int(np.count_nonzero(
            candidate.visibility.astype(bool) & anchor_slots
        )),
        "official_visibility_zero_rendered_joint_count": int(np.count_nonzero(
            ~candidate.visibility.astype(bool) & anchor_slots
        )),
        "official_sequence_rendered_joint_count": stable_count * candidate.frame_count,
        "official_visible_fallback_joint_count": int(np.count_nonzero(anchor_slots)),
        "official_donor_selected_source_id": selected["candidate"].sequence_id,
        "official_donor_source_frame_count": selected["candidate"].frame_count,
        "official_donor_anchor_joint_indices": [
            int(index) for index in np.flatnonzero(official_anchors)
        ],
        "official_donor_anchor_joint_count": anchor_count,
        "official_donor_topology_anchor_joint_count": selected["topology_anchor_count"],
        "official_donor_completed_joint_indices": [
            int(index) for index in np.flatnonzero(stable & ~official_anchors)
        ],
        "official_donor_completed_joint_count": int(np.count_nonzero(stable & ~official_anchors)),
        "official_donor_out_of_frame_slot_count": selected["out_of_frame_slot_count"],
        "official_donor_anchor_error_median_diagonal_fraction": selected["median_error"],
        "official_donor_anchor_error_maximum_frame_median_diagonal_fraction": (
            selected["maximum_frame_median"]
        ),
        "official_donor_anchor_error_percentile_95_diagonal_fraction": (
            selected["percentile_95_error"]
        ),
        "official_donor_anchor_error_maximum_diagonal_fraction": selected["maximum_error"],
        "pose_detector_pseudo_labels": False,
    })
    return selected["points"], track_valid


def _model_pose(result, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if result.pose_landmarks is None:
        return np.zeros((13, 2), dtype=float), np.zeros(13, dtype=bool)
    landmarks = result.pose_landmarks.landmark
    points = np.asarray([
        (landmarks[index].x * (width - 1) + 1, landmarks[index].y * (height - 1) + 1)
        for index in MEDIAPIPE_TO_PENN
    ], dtype=float)
    confidence = np.asarray([landmarks[index].visibility for index in MEDIAPIPE_TO_PENN])
    valid = (
        (confidence >= defaults.POSE_LANDMARK_CONFIDENCE) &
        (points[:, 0] >= 1) & (points[:, 0] <= width) &
        (points[:, 1] >= 1) & (points[:, 1] <= height)
    )
    return points, valid


def _inverse_rotate_pose(
        points: np.ndarray, valid: np.ndarray, rotation: int,
        original_width: int, original_height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return one-based rotated-image points to the paired RGB coordinate system."""
    zero = points - 1.0
    mapped = np.zeros_like(points)
    if rotation == 90:
        mapped[:, 0] = zero[:, 1]
        mapped[:, 1] = original_height - 1 - zero[:, 0]
    elif rotation == 180:
        mapped[:, 0] = original_width - 1 - zero[:, 0]
        mapped[:, 1] = original_height - 1 - zero[:, 1]
    elif rotation == 270:
        mapped[:, 0] = original_width - 1 - zero[:, 1]
        mapped[:, 1] = zero[:, 0]
    else:
        raise ValueError(f"unsupported pose retry rotation: {rotation}")
    mapped += 1.0
    mapped_valid = (
        valid &
        (mapped[:, 0] >= 1) & (mapped[:, 0] <= original_width) &
        (mapped[:, 1] >= 1) & (mapped[:, 1] <= original_height)
    )
    return mapped, mapped_valid


def _pose_anchor_metrics(
        official_points: np.ndarray, official_valid: np.ndarray,
        model_points: np.ndarray, model_valid: np.ndarray,
        width: int, height: int) -> dict[str, float | int] | None:
    common = official_valid & model_valid
    common[0] = False  # MediaPipe nose and Penn head-center are not equivalent anchors.
    common_count = int(np.count_nonzero(common))
    if common_count < defaults.POSE_MIN_COMMON_ANCHORS:
        return None
    errors = np.linalg.norm(
        official_points[common] - model_points[common], axis=1
    ) / np.hypot(width, height)
    return {
        "common_count": common_count,
        "median": float(np.median(errors)),
        "maximum": float(np.max(errors)),
    }


def _pose_alignment_accepted(metrics: dict[str, float | int] | None) -> bool:
    return bool(
        metrics is not None
        and metrics["median"] <= defaults.POSE_FRAME_ALIGNMENT_MAX_MEDIAN_DIAG
        and metrics["maximum"] <= defaults.POSE_FRAME_ALIGNMENT_MAX_ANCHOR_DIAG
    )


def _draw_articulated_pose(
        target: np.ndarray, points: np.ndarray, valid: np.ndarray
        ) -> tuple[int, int, int, int, int]:
    """Draw only joints incident to current-frame anatomical bones."""
    bone_count = 0
    midpoint_connector_count = 0
    segments: list[tuple[np.ndarray, np.ndarray, bool]] = []
    links: list[tuple[int, int]] = []

    def segment(a: np.ndarray, b: np.ndarray, *, midpoint: bool = False) -> None:
        segments.append((a, b, midpoint))

    def link(first: int, second: int) -> None:
        links.append((first, second))
        segment(points[first], points[second])

    for first, second in LIMB_EDGES:
        if valid[first] and valid[second]:
            link(first, second)

    shoulders = [index for index in (1, 2) if valid[index]]
    hips = [index for index in (7, 8) if valid[index]]
    neck = (points[1] + points[2]) / 2 if len(shoulders) == 2 else None
    pelvis = (points[7] + points[8]) / 2 if len(hips) == 2 else None

    if neck is not None:
        segment(neck, points[1], midpoint=True)
        segment(neck, points[2], midpoint=True)
        links.append((1, 2))
        if valid[0]:
            segment(points[0], neck, midpoint=True)
            links.extend(((0, 1), (0, 2)))
    elif valid[0] and len(shoulders) == 1:
        link(0, shoulders[0])

    if pelvis is not None:
        segment(pelvis, points[7], midpoint=True)
        segment(pelvis, points[8], midpoint=True)
        links.append((7, 8))

    if shoulders and hips:
        upper = neck if neck is not None else points[shoulders[0]]
        lower = pelvis if pelvis is not None else points[hips[0]]
        segment(upper, lower, midpoint=(neck is not None or pelvis is not None))
        links.extend((shoulder, hip) for shoulder in shoulders for hip in hips)

    active = np.zeros(len(valid), dtype=bool)
    for first, second in links:
        active[first] = True
        active[second] = True

    for a, b, midpoint in segments:
        cv2.line(
            target, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
            (105, 105, 105), 5, cv2.LINE_AA,
        )
        bone_count += 1
        midpoint_connector_count += int(midpoint)

    for index, point in enumerate(points):
        if active[index]:
            location = tuple(np.rint(point).astype(int))
            cv2.circle(target, location, 7, (30, 90, 230), -1, cv2.LINE_AA)
            cv2.circle(target, location, 9, (45, 45, 45), 1, cv2.LINE_AA)

    parent = list(range(len(valid)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in links:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[root_second] = root_first
    component_count = len({find(index) for index in np.flatnonzero(active)})
    rendered_count = int(np.count_nonzero(active))
    suppressed_count = int(np.count_nonzero(valid & ~active))
    return (
        bone_count, midpoint_connector_count, rendered_count,
        suppressed_count, component_count,
    )

def _h264_writer(path: Path) -> subprocess.Popen:
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{defaults.WIDTH}x{defaults.HEIGHT}",
            "-r", str(defaults.FPS), "-i", "-", "-an",
            "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-threads", "1",
            "-movflags", "+faststart", str(path),
        ],
        stdin=subprocess.PIPE,
    )
    if process.stdin is None:
        raise RuntimeError("cannot open deterministic H.264 encoder stdin")
    return process


def _render_policy(
        candidate: Candidate, width: int, height: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, dict]:
    """Prepare the sequence-wide official track and corruption disposition."""
    (official_points, visible_in_frame, reliable_in_frame,
     visible_out_of_bounds) = _official_pose(candidate, width, height)
    recovery_required = visible_out_of_bounds > 0
    stats = {
        "annotation_dimensions": [candidate.dimensions[1], candidate.dimensions[0]],
        "annotation_coordinate_transform": "declared-one-based-canvas-to-paired-rgb-canvas",
        "upstream_publisher_renderer_sha256": defaults.PUBLISHER_RENDERER_SHA256,
        "renderer_contract_sha256": defaults.RENDERER_CONTRACT_SHA256,
        "official_visible_anchor_joint_count": 0,
        "source_official_visible_joint_count": candidate.visible_joint_count,
        "source_visible_out_of_bounds_joint_count": visible_out_of_bounds,
        "official_occluded_coordinate_slot_count": candidate.occluded_joint_count,
        "official_reliable_coordinate_slot_count": int(np.count_nonzero(reliable_in_frame)),
        "official_sentinel_max_coordinate": defaults.OFFICIAL_SENTINEL_MAX_COORDINATE,
        "official_stable_min_coverage": defaults.OFFICIAL_STABLE_MIN_COVERAGE,
        "official_stable_min_connected_joints": defaults.OFFICIAL_STABLE_MIN_CONNECTED_JOINTS,
        "model_stable_min_connected_joints": defaults.MODEL_STABLE_MIN_CONNECTED_JOINTS,
        "model_recovery_min_joints_per_frame": defaults.MODEL_RECOVERY_MIN_JOINTS_PER_FRAME,
        "model_stable_min_accepted_frame_fraction": (
            defaults.MODEL_STABLE_MIN_ACCEPTED_FRAME_FRACTION
        ),
        "official_donor_min_anchors": defaults.OFFICIAL_DONOR_MIN_ANCHORS,
        "official_donor_stable_min_connected_joints": (
            defaults.OFFICIAL_DONOR_STABLE_MIN_CONNECTED_JOINTS
        ),
        "official_donor_min_topology_anchors": defaults.OFFICIAL_DONOR_MIN_TOPOLOGY_ANCHORS,
        "official_donor_max_median_diagonal_fraction": (
            defaults.OFFICIAL_DONOR_MAX_MEDIAN_DIAG
        ),
        "official_donor_maximum_frame_median_diagonal_fraction": (
            defaults.OFFICIAL_DONOR_MAX_FRAME_MEDIAN_DIAG
        ),
        "official_donor_anchor_error_percentile_95_maximum_diagonal_fraction": (
            defaults.OFFICIAL_DONOR_MAX_ANCHOR_P95_DIAG
        ),
        "sequence_empty_interval_min_frames": defaults.SEQUENCE_EMPTY_INTERVAL_MIN_FRAMES,
        "shot_aware_topology_enabled": candidate.sequence_id in defaults.SHOT_AWARE_SOURCE_IDS,
        "shot_expected_boundaries_zero_based": list(
            defaults.SHOT_AWARE_EXPECTED_BOUNDARIES.get(candidate.sequence_id, ())
        ),
        "shot_cut_mean_absdiff_threshold": defaults.SHOT_CUT_MEAN_ABSDIFF_THRESHOLD,
        "shot_cut_analysis_dimensions": [
            defaults.SHOT_CUT_ANALYSIS_WIDTH, defaults.SHOT_CUT_ANALYSIS_HEIGHT,
        ],
        "shot_stable_min_visible_coverage": defaults.SHOT_STABLE_MIN_VISIBLE_COVERAGE,
        "shot_relaxed_min_visible_coverage": defaults.SHOT_RELAXED_MIN_VISIBLE_COVERAGE,
        "shot_stable_min_connected_joints": defaults.SHOT_STABLE_MIN_CONNECTED_JOINTS,
        "shot_active_min_visible_fraction": defaults.SHOT_ACTIVE_MIN_VISIBLE_FRACTION,
        "shot_active_min_visible_joints": defaults.SHOT_ACTIVE_MIN_VISIBLE_JOINTS,
        "shot_active_min_run_frames": defaults.SHOT_ACTIVE_MIN_RUN_FRAMES,
        "shot_activity_bridge_max_frames": defaults.SHOT_ACTIVITY_BRIDGE_MAX_FRAMES,
        "omitted_out_of_frame_visible_joint_count": visible_out_of_bounds,
        "legacy_coordinate_corruption_detected": recovery_required,
        "pose_alignment_mode": None,
        "sequence_coordinate_source": None,
        "sequence_topology_policy": None,
        "unsupported_sequence_empty": False,
        "unsupported_sequence_empty_reason": None,
        "official_connected_stable_joint_count": 0,
        "sequence_stable_joint_indices": [],
        "sequence_stable_joint_count": 0,
        "sequence_stable_bone_count": 0,
        "sequence_topology_segment_count": 0,
        "sequence_topology_segments": [],
        "sequence_shot_boundary_count": 0,
        "sequence_shot_boundaries_zero_based": [],
        "sequence_fixed_model_orientation_degrees": None,
        "sequence_joint_count_change_count": 0,
        "sequence_joint_count_change_frames_zero_based": [],
        "sequence_bone_count_change_count": 0,
        "sequence_bone_count_change_frames_zero_based": [],
        "sequence_coordinate_source_change_count": 0,
        "sequence_activity_transition_count": 0,
        "sequence_active_frame_count": 0,
        "sequence_inactive_frame_count": 0,
        "sequence_active_segment_count": 0,
        "official_visibility_zero_rendered_joint_count": 0,
        "official_sequence_rendered_joint_count": 0,
        "official_sequence_interpolated_joint_count": 0,
        "official_sequence_edge_held_joint_count": 0,
        "official_donor_candidate_count": 0,
        "official_donor_qualified_candidate_count": 0,
        "official_donor_selected_source_id": None,
        "official_donor_source_frame_count": None,
        "official_donor_anchor_joint_indices": [],
        "official_donor_anchor_joint_count": 0,
        "official_donor_topology_anchor_joint_count": 0,
        "official_donor_completed_joint_indices": [],
        "official_donor_completed_joint_count": 0,
        "official_donor_out_of_frame_slot_count": 0,
        "official_donor_anchor_error_median_diagonal_fraction": None,
        "official_donor_anchor_error_maximum_frame_median_diagonal_fraction": None,
        "official_donor_anchor_error_percentile_95_diagonal_fraction": None,
        "official_donor_anchor_error_maximum_diagonal_fraction": None,
        "pose_model_name": "MediaPipe Pose full",
        "pose_model_version": defaults.MEDIAPIPE_VERSION,
        "pose_detection_model_sha256": defaults.POSE_DETECTION_MODEL_SHA256,
        "pose_landmark_model_sha256": defaults.POSE_LANDMARK_MODEL_SHA256,
        "pose_landmark_confidence_threshold": defaults.POSE_LANDMARK_CONFIDENCE,
        "pose_min_common_official_anchors": defaults.POSE_MIN_COMMON_ANCHORS,
        "pose_frame_alignment_max_median_diagonal_fraction": (
            defaults.POSE_FRAME_ALIGNMENT_MAX_MEDIAN_DIAG
        ),
        "pose_frame_alignment_max_anchor_diagonal_fraction": (
            defaults.POSE_FRAME_ALIGNMENT_MAX_ANCHOR_DIAG
        ),
        "pose_model_detected_frame_count": 0,
        "pose_model_aligned_pose_frame_count": 0,
        "pose_model_rejected_pose_frame_count": 0,
        "pose_model_insufficient_anchor_frame_count": 0,
        "pose_model_rotation_retry_frame_count": 0,
        "pose_model_rotated_pose_frame_count": 0,
        "pose_model_selected_orientation_frame_count": {"0": 0, "90": 0, "180": 0, "270": 0},
        "pose_model_selected_joint_coverage": [],
        "pose_model_rendered_joint_count": 0,
        "pose_model_fill_joint_count": 0,
        "pose_model_recovery_joint_count": 0,
        "official_visible_fallback_joint_count": 0,
        "pose_model_frame_alignment_median_diagonal_fraction": None,
        "pose_model_frame_alignment_maximum_diagonal_fraction": None,
        "pose_model_accepted_alignment_median_diagonal_fraction": None,
        "pose_model_accepted_alignment_maximum_frame_median_diagonal_fraction": None,
        "pose_model_accepted_alignment_maximum_diagonal_fraction": None,
        "rendered_joint_count": 0,
        "rendered_inter_joint_bone_count": 0,
        "rendered_render_only_midpoint_connector_count": 0,
        "rendered_isolated_joint_count": 0,
        "suppressed_isolated_joint_count": 0,
        "rendered_component_count_max": 0,
        "rendered_multi_component_frame_count": 0,
        "empty_target_frame_count": 0,
        "temporal_trail_segment_count": 0,
        "pose_detector_pseudo_labels": False,
        "interpolated_joint_count": 0,
        "edge_held_joint_count": 0,
    }
    return official_points, visible_in_frame, reliable_in_frame, recovery_required, stats


def _decode_frame(archive: tarfile.TarFile, member_name: str) -> np.ndarray:
    member = archive.extractfile(member_name)
    if member is None:
        raise ValueError(f"missing Penn RGB frame: {member_name}")
    image = cv2.imdecode(np.frombuffer(member.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable RGB frame: {member_name}")
    return image


def _boolean_runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """Return half-open runs for one boolean vector."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("run mask must be one-dimensional")
    if not mask.size:
        return []
    runs: list[tuple[int, int, bool]] = []
    start = 0
    for index in range(1, mask.size + 1):
        if index == mask.size or mask[index] != mask[start]:
            runs.append((start, index, bool(mask[start])))
            start = index
    return runs


def _stabilize_shot_activity(mask: np.ndarray) -> np.ndarray:
    """Bridge only short internal gaps and remove short activity flashes."""
    stable = np.asarray(mask, dtype=bool).copy()
    for start, end, active in _boolean_runs(stable):
        if (not active and start > 0 and end < stable.size and
                end - start <= defaults.SHOT_ACTIVITY_BRIDGE_MAX_FRAMES):
            stable[start:end] = True
    for start, end, active in _boolean_runs(stable):
        if active and end - start < defaults.SHOT_ACTIVE_MIN_RUN_FRAMES:
            stable[start:end] = False
    return stable


def _detect_source_shots(
        archive: tarfile.TarFile, candidate: Candidate,
        ) -> tuple[int, ...]:
    """Detect deterministic hard RGB cuts for declared shot-aware sources."""
    if candidate.sequence_id not in defaults.SHOT_AWARE_SOURCE_IDS:
        return (0, candidate.frame_count)
    boundaries = [0]
    previous: np.ndarray | None = None
    for frame_index, member_name in enumerate(candidate.frame_names):
        image = _decode_frame(archive, member_name)
        gray = cv2.resize(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            (defaults.SHOT_CUT_ANALYSIS_WIDTH, defaults.SHOT_CUT_ANALYSIS_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        if previous is not None:
            score = float(np.mean(cv2.absdiff(gray, previous))) / 255.0
            if score > defaults.SHOT_CUT_MEAN_ABSDIFF_THRESHOLD:
                boundaries.append(frame_index)
        previous = gray
    boundaries.append(candidate.frame_count)
    if len(boundaries) < 3:
        raise ValueError(
            f"{candidate.sequence_id}: declared shot-aware source has no detected RGB cut"
        )
    observed = tuple(boundaries[1:-1])
    expected = defaults.SHOT_AWARE_EXPECTED_BOUNDARIES.get(candidate.sequence_id)
    if expected is None or observed != tuple(expected):
        raise ValueError(
            f"{candidate.sequence_id}: RGB cut identity drift: "
            f"expected={expected}, observed={observed}"
        )
    return tuple(boundaries)


def _shot_stable_joint_set(visible: np.ndarray) -> tuple[np.ndarray, float]:
    """Choose one connected visibility-supported topology for a complete shot."""
    visible = np.asarray(visible, dtype=bool)
    if visible.ndim != 2 or visible.shape[1] != 13 or visible.shape[0] == 0:
        raise ValueError("shot visibility must have shape frames x 13")
    coverage = np.count_nonzero(visible, axis=0) / visible.shape[0]
    for threshold in (
            defaults.SHOT_STABLE_MIN_VISIBLE_COVERAGE,
            defaults.SHOT_RELAXED_MIN_VISIBLE_COVERAGE):
        stable = _largest_connected_joint_set(coverage >= threshold)
        if int(np.count_nonzero(stable)) >= defaults.SHOT_STABLE_MIN_CONNECTED_JOINTS:
            return stable, threshold
    return np.zeros(13, dtype=bool), defaults.SHOT_RELAXED_MIN_VISIBLE_COVERAGE


def _prepare_shot_stable_official_track(
        archive: tarfile.TarFile, candidate: Candidate,
        official_points: np.ndarray, visible_in_frame: np.ndarray,
        official_reliable: np.ndarray, stats: dict,
        ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Freeze one visible topology per source shot and blank only no-person frames."""
    boundaries = _detect_source_shots(archive, candidate)
    track_points = np.zeros_like(official_points, dtype=float)
    track_valid = np.zeros_like(official_reliable, dtype=bool)
    topology_segments: list[dict] = []
    interpolated = 0
    edge_held = 0
    for shot_index, (shot_start, shot_end) in enumerate(zip(boundaries, boundaries[1:])):
        stable, threshold = _shot_stable_joint_set(
            visible_in_frame[shot_start:shot_end]
        )
        stable_count = int(np.count_nonzero(stable))
        if stable_count < defaults.SHOT_STABLE_MIN_CONNECTED_JOINTS:
            continue
        minimum_visible = defaults.SHOT_ACTIVE_MIN_VISIBLE_JOINTS
        raw_activity = np.any(visible_in_frame[shot_start:shot_end], axis=1)
        activity = _stabilize_shot_activity(raw_activity)
        completed, valid, shot_interpolated, shot_edge_held = _complete_stable_track(
            official_points[shot_start:shot_end],
            official_reliable[shot_start:shot_end], stable,
        )
        interpolated += shot_interpolated
        edge_held += shot_edge_held
        for local_start, local_end, active in _boolean_runs(activity):
            if not active:
                continue
            segment_start = shot_start + local_start
            segment_end = shot_start + local_end
            track_points[segment_start:segment_end] = completed[local_start:local_end]
            track_valid[segment_start:segment_end] = valid[local_start:local_end]
            topology_segments.append({
                "shot_index": shot_index,
                "shot_start_frame_zero_based": shot_start,
                "shot_end_frame_zero_based": shot_end - 1,
                "active_start_frame_zero_based": segment_start,
                "active_end_frame_zero_based": segment_end - 1,
                "stable_joint_indices": [
                    int(index) for index in np.flatnonzero(stable)
                ],
                "stable_joint_count": stable_count,
                "stable_bone_count": None,
                "visible_coverage_threshold": threshold,
                "minimum_visible_joint_support": minimum_visible,
            })
    if not topology_segments:
        raise ValueError(f"{candidate.sequence_id}: no supported shot-stable topology")
    rendered_slots = int(np.count_nonzero(track_valid))
    max_segment = max(topology_segments, key=lambda item: item["stable_joint_count"])
    stats.update({
        "pose_alignment_mode": "official-shot-stable",
        "sequence_coordinate_source": "official",
        "sequence_topology_policy": "source-shot-stable",
        "sequence_stable_joint_indices": max_segment["stable_joint_indices"],
        "sequence_stable_joint_count": max_segment["stable_joint_count"],
        "sequence_topology_segment_count": len(topology_segments),
        "sequence_topology_segments": topology_segments,
        "sequence_shot_boundary_count": len(boundaries) - 2,
        "sequence_shot_boundaries_zero_based": list(boundaries[1:-1]),
        "official_visible_anchor_joint_count": int(np.count_nonzero(
            visible_in_frame & track_valid
        )),
        "official_visibility_zero_rendered_joint_count": int(np.count_nonzero(
            ~candidate.visibility.astype(bool) & track_valid
        )),
        "official_sequence_rendered_joint_count": rendered_slots,
        "official_sequence_interpolated_joint_count": interpolated,
        "official_sequence_edge_held_joint_count": edge_held,
        "official_visible_fallback_joint_count": rendered_slots,
        "interpolated_joint_count": interpolated,
        "edge_held_joint_count": edge_held,
    })
    return track_points, track_valid, stats


def _model_track(
        archive: tarfile.TarFile, candidate: Candidate, width: int, height: int,
        official_points: np.ndarray, official_reliable: np.ndarray,
        corruption_recovery: bool, stats: dict,
        ) -> tuple[np.ndarray, np.ndarray] | None:
    """Recover one sequence-level model track with one fixed source orientation."""
    frame_count = candidate.frame_count
    minimum_accepted = max(
        2, int(np.ceil(frame_count * defaults.MODEL_STABLE_MIN_ACCEPTED_FRAME_FRACTION))
    )

    def collect_orientation(rotation: int, operation: int | None) -> dict:
        model_points = np.zeros((frame_count, 13, 2), dtype=float)
        model_reliable = np.zeros((frame_count, 13), dtype=bool)
        accepted_frames = np.zeros(frame_count, dtype=bool)
        detected_frames = np.zeros(frame_count, dtype=bool)
        had_points = np.zeros(frame_count, dtype=bool)
        insufficient_anchors = np.zeros(frame_count, dtype=bool)
        alignment_medians: list[float] = []
        alignment_maxima: list[float] = []
        accepted_alignment_medians: list[float] = []
        accepted_alignment_maxima: list[float] = []
        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            for frame_index, member_name in enumerate(candidate.frame_names):
                image = _decode_frame(archive, member_name)
                frame_height, frame_width = image.shape[:2]
                if (frame_width, frame_height) != (width, height):
                    raise ValueError(
                        f"Penn RGB dimensions change within one sequence: {member_name}"
                    )
                pose_image = image if operation is None else cv2.rotate(image, operation)
                pose_height, pose_width = pose_image.shape[:2]
                result = pose.process(cv2.cvtColor(pose_image, cv2.COLOR_BGR2RGB))
                points, valid = _model_pose(result, pose_width, pose_height)
                detected_frames[frame_index] = result.pose_landmarks is not None
                if operation is not None:
                    points, valid = _inverse_rotate_pose(
                        points, valid, rotation, width, height
                    )
                whole_pose_valid = (
                    np.isfinite(points).all(axis=1) &
                    (points[:, 0] >= 1) & (points[:, 0] <= width) &
                    (points[:, 1] >= 1) & (points[:, 1] <= height)
                )
                had_points[frame_index] = np.any(valid)
                metrics = None if corruption_recovery else _pose_anchor_metrics(
                    official_points[frame_index], official_reliable[frame_index],
                    points, valid, width, height,
                )
                if metrics is not None:
                    alignment_medians.append(float(metrics["median"]))
                    alignment_maxima.append(float(metrics["maximum"]))
                accepted = (
                    int(np.count_nonzero(valid)) >= defaults.MODEL_RECOVERY_MIN_JOINTS_PER_FRAME
                    if corruption_recovery else _pose_alignment_accepted(metrics)
                )
                if accepted:
                    accepted_frames[frame_index] = True
                    model_points[frame_index] = points
                    # Once the whole pose passes the strict frame gate, retain every
                    # finite in-frame joint from that same pose. Per-joint confidence
                    # must not make the frozen sequence topology flicker.
                    model_reliable[frame_index] = whole_pose_valid
                    if metrics is not None:
                        accepted_alignment_medians.append(float(metrics["median"]))
                        accepted_alignment_maxima.append(float(metrics["maximum"]))
                elif metrics is None and np.any(valid) and not corruption_recovery:
                    insufficient_anchors[frame_index] = True

        accepted_count = int(np.count_nonzero(accepted_frames))
        stable_joints = np.zeros(13, dtype=bool)
        accepted_coverage = np.zeros(13, dtype=float)
        if accepted_count:
            accepted_coverage = (
                np.count_nonzero(model_reliable[accepted_frames], axis=0) / accepted_count
            )
            stable_joints = _largest_connected_joint_set(
                accepted_coverage >= defaults.OFFICIAL_STABLE_MIN_COVERAGE
            )
        stable_count = int(np.count_nonzero(stable_joints))
        return {
            "rotation": rotation,
            "points": model_points,
            "reliable": model_reliable,
            "accepted_frames": accepted_frames,
            "accepted_count": accepted_count,
            "detected_count": int(np.count_nonzero(detected_frames)),
            "had_points": had_points,
            "insufficient_anchors": insufficient_anchors,
            "stable_joints": stable_joints,
            "stable_count": stable_count,
            "accepted_coverage": accepted_coverage,
            "alignment_medians": alignment_medians,
            "alignment_maxima": alignment_maxima,
            "accepted_alignment_medians": accepted_alignment_medians,
            "accepted_alignment_maxima": accepted_alignment_maxima,
            "qualified": (
                accepted_count >= minimum_accepted and
                stable_count >= defaults.MODEL_STABLE_MIN_CONNECTED_JOINTS
            ),
        }

    selected = collect_orientation(0, None)
    if not selected["qualified"]:
        stats["pose_model_rotation_retry_frame_count"] = frame_count
        retries = [
            collect_orientation(90, cv2.ROTATE_90_CLOCKWISE),
            collect_orientation(180, cv2.ROTATE_180),
            collect_orientation(270, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]
        qualified = [candidate_track for candidate_track in retries if candidate_track["qualified"]]
        if not qualified:
            return None
        selected = max(
            qualified,
            key=lambda item: (
                item["stable_count"], item["accepted_count"],
                -float(np.median(item["alignment_medians"]))
                if item["alignment_medians"] else 0.0,
                -item["rotation"],
            ),
        )

    model_points = selected["points"]
    model_reliable = selected["reliable"]
    stable_joints = selected["stable_joints"]
    accepted_count = selected["accepted_count"]
    selected_rotation = selected["rotation"]
    stats["pose_model_detected_frame_count"] = selected["detected_count"]
    stats["pose_model_aligned_pose_frame_count"] = accepted_count
    stats["pose_model_rejected_pose_frame_count"] = int(np.count_nonzero(
        selected["had_points"] & ~selected["accepted_frames"] &
        ~selected["insufficient_anchors"]
    ))
    stats["pose_model_insufficient_anchor_frame_count"] = int(np.count_nonzero(
        selected["insufficient_anchors"]
    ))
    stats["pose_model_selected_orientation_frame_count"][str(selected_rotation)] = accepted_count
    stats["pose_model_selected_joint_coverage"] = [
        float(value) for value in selected["accepted_coverage"]
    ]
    stats["pose_model_rotated_pose_frame_count"] = (
        accepted_count if selected_rotation != 0 else 0
    )

    track_points, track_valid, interpolated, edge_held = _complete_stable_track(
        model_points, model_reliable, stable_joints
    )
    stable_count = int(np.count_nonzero(stable_joints))
    stable_indices = [int(index) for index in np.flatnonzero(stable_joints)]
    stats.update({
        "pose_alignment_mode": (
            "stable-mediapipe-coordinate-recovery" if corruption_recovery
            else "official-gated-stable-mediapipe-recovery"
        ),
        "sequence_coordinate_source": "mediapipe",
        "sequence_topology_policy": "sequence-stable",
        "sequence_fixed_model_orientation_degrees": selected_rotation,
        "sequence_stable_joint_indices": stable_indices,
        "sequence_stable_joint_count": stable_count,
        "pose_model_rendered_joint_count": stable_count * frame_count,
        "pose_model_fill_joint_count": interpolated + edge_held,
        "pose_model_recovery_joint_count": stable_count * frame_count,
        "interpolated_joint_count": interpolated,
        "edge_held_joint_count": edge_held,
        "pose_detector_pseudo_labels": True,
    })
    if selected["alignment_medians"]:
        stats["pose_model_frame_alignment_median_diagonal_fraction"] = float(
            np.median(selected["alignment_medians"])
        )
        stats["pose_model_frame_alignment_maximum_diagonal_fraction"] = float(
            np.max(selected["alignment_maxima"])
        )
    if selected["accepted_alignment_medians"]:
        stats["pose_model_accepted_alignment_median_diagonal_fraction"] = float(
            np.median(selected["accepted_alignment_medians"])
        )
        stats["pose_model_accepted_alignment_maximum_frame_median_diagonal_fraction"] = float(
            np.max(selected["accepted_alignment_medians"])
        )
        stats["pose_model_accepted_alignment_maximum_diagonal_fraction"] = float(
            np.max(selected["accepted_alignment_maxima"])
        )
    return track_points, track_valid


def _prepare_sequence_track(
        archive: tarfile.TarFile, candidate: Candidate, width: int, height: int,
        donor_library: OfficialDonorLibrary,
        ) -> tuple[np.ndarray, np.ndarray, dict]:
    (official_points, visible_in_frame, official_reliable,
     recovery_required, stats) = _render_policy(candidate, width, height)
    stats.update(_verify_pose_runtime())

    if candidate.visible_joint_count == 0:
        stats.update({
            "pose_alignment_mode": "visibility-zero-empty",
            "sequence_coordinate_source": "empty",
            "sequence_topology_policy": "empty",
            "sequence_stable_joint_indices": [],
            "sequence_stable_joint_count": 0,
        })
        return (
            np.zeros((candidate.frame_count, 13, 2), dtype=float),
            np.zeros((candidate.frame_count, 13), dtype=bool), stats,
        )

    if candidate.sequence_id in defaults.SHOT_AWARE_SOURCE_IDS and not recovery_required:
        return _prepare_shot_stable_official_track(
            archive, candidate, official_points, visible_in_frame,
            official_reliable, stats,
        )

    official_activity = ~_long_invisible_interval_mask(candidate.visibility)
    active_frame_count = int(np.count_nonzero(official_activity))
    if active_frame_count == 0:
        raise ValueError(f"{candidate.sequence_id}: no active frame outside empty intervals")
    coverage = (
        np.count_nonzero(official_reliable[official_activity], axis=0) / active_frame_count
    )
    official_stable = _largest_connected_joint_set(
        coverage >= defaults.OFFICIAL_STABLE_MIN_COVERAGE
    )
    official_stable_count = int(np.count_nonzero(official_stable))
    stats["official_connected_stable_joint_count"] = official_stable_count
    if not recovery_required and official_stable_count >= defaults.OFFICIAL_STABLE_MIN_CONNECTED_JOINTS:
        track_points, track_valid, interpolated, edge_held = _complete_stable_track(
            official_points, official_reliable, official_stable
        )
        stable_indices = [int(index) for index in np.flatnonzero(official_stable)]
        stable_slots = np.broadcast_to(official_stable, official_reliable.shape)
        stats.update({
            "pose_alignment_mode": "official-sequence-stable",
            "sequence_coordinate_source": "official",
            "sequence_topology_policy": "sequence-stable",
            "sequence_stable_joint_indices": stable_indices,
            "sequence_stable_joint_count": official_stable_count,
            "official_visible_anchor_joint_count": int(np.count_nonzero(
                visible_in_frame & stable_slots
            )),
            "official_visibility_zero_rendered_joint_count": int(np.count_nonzero(
                ~candidate.visibility.astype(bool) & stable_slots
            )),
            "official_sequence_rendered_joint_count": official_stable_count * candidate.frame_count,
            "official_sequence_interpolated_joint_count": interpolated,
            "official_sequence_edge_held_joint_count": edge_held,
            "official_visible_fallback_joint_count": official_stable_count * candidate.frame_count,
            "interpolated_joint_count": interpolated,
            "edge_held_joint_count": edge_held,
        })
        return track_points, track_valid, stats

    recovered = _model_track(
        archive, candidate, width, height, official_points, official_reliable,
        recovery_required, stats,
    )
    if recovered is not None:
        return recovered[0], recovered[1], stats

    official_anchor_mask = (
        np.count_nonzero(official_reliable[official_activity], axis=0) / active_frame_count
        >= defaults.OFFICIAL_STABLE_MIN_COVERAGE
    )
    if not recovery_required:
        donor_completed = _prepare_official_donor_track(
            candidate, width, height, official_points, official_reliable,
            official_anchor_mask, donor_library, stats,
        )
        if donor_completed is not None:
            return donor_completed[0], donor_completed[1], stats

    reason = "corrupted" if recovery_required else "insufficient connected"
    raise ValueError(
        f"{candidate.sequence_id}: {reason} official coordinates and no qualified "
        "official-donor or stable gated model track; blank Target is forbidden"
    )


def _long_invisible_interval_mask(visibility: np.ndarray) -> np.ndarray:
    """Return only long contiguous all-invisible source intervals."""
    all_invisible = ~np.any(np.asarray(visibility, dtype=bool), axis=1)
    selected = np.zeros(all_invisible.shape, dtype=bool)
    start: int | None = None
    for index, is_invisible in enumerate(all_invisible):
        if is_invisible and start is None:
            start = index
        at_end = index == len(all_invisible) - 1
        if start is not None and (not is_invisible or at_end):
            end = index + 1 if is_invisible and at_end else index
            if end - start >= defaults.SEQUENCE_EMPTY_INTERVAL_MIN_FRAMES:
                selected[start:end] = True
            start = None
    return selected


def _apply_sequence_activity_policy(
        candidate: Candidate, track_valid: np.ndarray, stats: dict,
        ) -> np.ndarray:
    """Empty only long no-person intervals; never expose partial topology."""
    track_valid = np.asarray(track_valid, dtype=bool).copy()
    inactive = _long_invisible_interval_mask(candidate.visibility)
    track_valid[inactive] = False
    active = np.any(track_valid, axis=1)
    transitions = int(np.count_nonzero(np.diff(active.astype(np.int8))))
    active_segments = int(np.count_nonzero(active & ~np.r_[False, active[:-1]]))
    active_frames = int(np.count_nonzero(active))
    stable_count = int(stats["sequence_stable_joint_count"])
    stats.update({
        "sequence_activity_transition_count": transitions,
        "sequence_active_frame_count": active_frames,
        "sequence_inactive_frame_count": candidate.frame_count - active_frames,
        "sequence_active_segment_count": active_segments,
    })
    if stats["sequence_coordinate_source"] == "official":
        stable_slots = track_valid
        rendered_slots = int(np.count_nonzero(stable_slots))
        stats["official_visibility_zero_rendered_joint_count"] = int(np.count_nonzero(
            ~candidate.visibility.astype(bool) & stable_slots
        ))
        stats["official_sequence_rendered_joint_count"] = rendered_slots
        stats["official_visible_fallback_joint_count"] = rendered_slots
    elif stats["sequence_coordinate_source"] == "mediapipe":
        stats["pose_model_rendered_joint_count"] = stable_count * active_frames
        stats["pose_model_recovery_joint_count"] = stable_count * active_frames
        stats["pose_detector_pseudo_labels"] = active_frames > 0
    elif stats["sequence_coordinate_source"] == "official-donor-completed":
        stats["official_sequence_rendered_joint_count"] = int(np.count_nonzero(track_valid))
    return track_valid


def _prepare_rtmpose_window_track(
        archive: tarfile.TarFile, candidate: Candidate,
        estimator: RTMPose, first_image: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, dict]:
    frames = [
        first_image if index == 0 else _decode_frame(archive, member_name)
        for index, member_name in enumerate(candidate.frame_names)
    ]
    source_height, source_width = first_image.shape[:2]
    if any(frame.shape[:2] != (source_height, source_width) for frame in frames):
        raise ValueError(f"{candidate.source_id}: RGB dimensions change inside one window")
    official_points, official_visible, _, _ = _official_pose(
        candidate, source_width, source_height
    )
    mapped_bbox = _rtm_mapped_bbox(candidate, source_width, source_height)
    topology, topology_stats = _rtm_render_topology(
        candidate, mapped_bbox, source_width, source_height
    )
    cuts = _rtm_detect_cuts(frames)
    cut_set = set(cuts)
    valid_bbox = (
        (mapped_bbox[:, 2] > mapped_bbox[:, 0])
        & (mapped_bbox[:, 3] > mapped_bbox[:, 1])
    )
    active_frames = np.ones(candidate.frame_count, dtype=bool)
    if cuts:
        active_frames[:] = False
        boundaries = [0, *cuts, candidate.frame_count]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            if np.any(valid_bbox[start:stop]):
                active_frames[start:stop] = True
    if not np.any(active_frames):
        raise ValueError(f"{candidate.source_id}: no supported person in any RGB shot")
    rotation, orientation_errors, orientation_candidates, bbox_ratio = _rtm_choose_orientation(
        estimator, frames, candidate, mapped_bbox, official_points, official_visible,
        active_frames,
    )
    diagonal = float(np.hypot(source_width, source_height))
    raw_points = np.full((candidate.frame_count, 13, 2), np.nan, dtype=float)
    raw_confidence = np.zeros((candidate.frame_count, 13), dtype=float)
    anchor_errors: list[float] = []
    anchor_counts: list[int] = []
    previous = None
    for frame_index, frame in enumerate(frames):
        if frame_index in cut_set:
            previous = None
        if not active_frames[frame_index]:
            continue
        selected = _rtm_choose_candidate(
            _rtm_infer_candidates(
                estimator, frame, mapped_bbox[frame_index], rotation
            ),
            official_points[frame_index], official_visible[frame_index],
            diagonal, previous,
        )
        if selected is None:
            continue
        points, confidence, error, anchors = selected
        raw_points[frame_index] = points
        raw_confidence[frame_index] = confidence
        previous = points
        if math.isfinite(error):
            anchor_errors.append(error)
            anchor_counts.append(anchors)
    if not np.any(np.isfinite(raw_points[active_frames][:, topology]).all(axis=2)):
        raise ValueError(f"{candidate.source_id}: RTMPose produced no usable primary-person track")
    refined, completion_stats = _rtm_temporal_refine(
        raw_points, raw_confidence, diagonal, cuts, topology,
        active_frames, source_width, source_height,
    )
    valid_transitions = active_frames[:-1] & active_frames[1:]
    for boundary in cuts:
        if boundary > 0:
            valid_transitions[boundary - 1] = False
    joint_steps = (
        np.linalg.norm(np.diff(refined[:, topology], axis=0), axis=2)[valid_transitions]
        / diagonal
    )
    track_valid = (
        np.broadcast_to(topology, (candidate.frame_count, 13))
        & active_frames[:, None]
    ).copy()
    activity_transitions = int(np.count_nonzero(np.diff(active_frames.astype(np.int8))))
    active_segments = int(np.count_nonzero(
        active_frames & ~np.r_[False, active_frames[:-1]]
    ))
    active_frame_count = int(np.count_nonzero(active_frames))
    statistics = {
        **_verify_pose_runtime(estimator),
        **topology_stats,
        **completion_stats,
        "pose_alignment_mode": "bbox-guided-rtmpose-window-track",
        "sequence_coordinate_source": "rtmpose",
        "sequence_topology_policy": (
            "cut-stable" if active_frame_count != candidate.frame_count
            else "sequence-stable"
        ),
        "sequence_coordinate_source_change_count": 0,
        "sequence_fixed_model_orientation_degrees": rotation,
        "rtmpose_orientation_candidate_degrees": list(orientation_candidates),
        "rtmpose_landscape_rotation_ratio_threshold": (
            defaults.RTMPOSE_LANDSCAPE_ROTATION_RATIO
        ),
        "rtmpose_cut_mean_absdiff_threshold": (
            defaults.RTMPOSE_CUT_MEAN_ABSDIFF_THRESHOLD
        ),
        "rtmpose_cut_analysis_size": list(defaults.RTMPOSE_CUT_ANALYSIS_SIZE),
        "rtmpose_median_valid_bbox_width_height_ratio": bbox_ratio,
        "rtmpose_orientation_probe_median_anchor_errors_by_degree": orientation_errors,
        "rtmpose_detection_frame_count": int(np.count_nonzero(
            np.isfinite(raw_points[:, topology]).all(axis=(1, 2))
        )),
        "rtmpose_full_frame_fallback_frame_count": int(np.count_nonzero(
            active_frames & ~valid_bbox
        )),
        "rtmpose_unsupported_cut_delimited_frame_count": int(np.count_nonzero(
            ~active_frames
        )),
        "rtmpose_anchor_checked_frame_count": len(anchor_errors),
        "rtmpose_median_official_visible_anchor_error_diagonal_fraction": (
            float(np.median(anchor_errors)) if anchor_errors else None
        ),
        "rtmpose_median_anchor_count_when_checked": (
            float(np.median(anchor_counts)) if anchor_counts else 0.0
        ),
        "rtmpose_joint_step_percentile_95_diagonal_fraction": (
            float(np.percentile(joint_steps, 95)) if joint_steps.size else 0.0
        ),
        "rtmpose_joint_step_maximum_diagonal_fraction": (
            float(np.max(joint_steps)) if joint_steps.size else 0.0
        ),
        "official_coordinates_drawn": False,
        "cross_video_donor_used": False,
        "sequence_shot_boundaries_zero_based": cuts,
        "sequence_shot_boundary_count": len(cuts),
        "sequence_topology_segments": [],
        "sequence_topology_segment_count": 0,
        "sequence_active_frame_count": active_frame_count,
        "sequence_inactive_frame_count": candidate.frame_count - active_frame_count,
        "sequence_activity_transition_count": activity_transitions,
        "sequence_active_segment_count": active_segments,
        "pose_detector_pseudo_labels": True,
        "rendered_joint_count": 0,
        "rendered_inter_joint_bone_count": 0,
        "rendered_render_only_midpoint_connector_count": 0,
        "rendered_isolated_joint_count": 0,
        "suppressed_isolated_joint_count": 0,
        "rendered_component_count_max": 0,
        "rendered_multi_component_frame_count": 0,
        "empty_target_frame_count": 0,
        "temporal_trail_segment_count": 0,
    }
    return refined, track_valid, statistics


def render_videos(
        archive: tarfile.TarFile, candidate: Candidate,
        input_path: Path, target_path: Path, estimator: RTMPose,
        ) -> tuple[dict, dict, dict]:
    first_image = _decode_frame(archive, candidate.frame_names[0])
    source_height, source_width = first_image.shape[:2]
    track_points, track_valid, render_stats = _prepare_rtmpose_window_track(
        archive, candidate, estimator, first_image
    )
    input_writer, target_writer = _h264_writer(input_path), _h264_writer(target_path)
    rendered_joint_counts: list[int] = []
    rendered_bone_counts: list[int] = []
    try:
        for frame_index, member_name in enumerate(candidate.frame_names):
            image = first_image if frame_index == 0 else _decode_frame(archive, member_name)
            height, width = image.shape[:2]
            if (width, height) != (source_width, source_height):
                raise ValueError(f"Penn RGB dimensions change within one sequence: {member_name}")
            rgb, scale, offset_x, offset_y = _letterbox(image)
            output_points = track_points[frame_index] * scale + np.asarray(
                [offset_x, offset_y], dtype=float
            )
            target = np.full((defaults.HEIGHT, defaults.WIDTH, 3), 245, np.uint8)
            (bones, midpoint_connectors, rendered_joints, suppressed_joints,
             component_count) = _draw_articulated_pose(
                target, output_points, track_valid[frame_index]
            )
            if component_count > 1:
                raise ValueError(f"{candidate.sequence_id}: detached target components")
            rendered_joint_counts.append(rendered_joints)
            rendered_bone_counts.append(bones)
            render_stats["rendered_joint_count"] += rendered_joints
            render_stats["rendered_inter_joint_bone_count"] += bones
            render_stats["rendered_render_only_midpoint_connector_count"] += midpoint_connectors
            render_stats["suppressed_isolated_joint_count"] += suppressed_joints
            render_stats["rendered_component_count_max"] = max(
                render_stats["rendered_component_count_max"], component_count
            )
            render_stats["rendered_multi_component_frame_count"] += int(component_count > 1)
            render_stats["empty_target_frame_count"] += int(rendered_joints == 0)
            input_writer.stdin.write(np.ascontiguousarray(rgb).tobytes())
            target_writer.stdin.write(np.ascontiguousarray(target).tobytes())
    finally:
        for process in (input_writer, target_writer):
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
        statuses = [process.wait() for process in (input_writer, target_writer)]
    if statuses != [0, 0]:
        raise RuntimeError(f"deterministic H.264 encoding failed: {statuses}")

    joint_counts = np.asarray(rendered_joint_counts, dtype=int)
    bone_counts = np.asarray(rendered_bone_counts, dtype=int)
    expected_active = np.any(track_valid, axis=1)
    if (not joint_counts.size
            or not np.array_equal(joint_counts > 0, expected_active)
            or not np.array_equal(bone_counts > 0, expected_active)
            or len(set(int(value) for value in joint_counts[expected_active])) != 1
            or len(set(int(value) for value in bone_counts[expected_active])) != 1):
        raise ValueError(
            f"{candidate.source_id}: RTMPose topology changes outside cut-delimited emptiness"
        )
    stable_joint_count = int(joint_counts[expected_active][0])
    stable_bone_count = int(bone_counts[expected_active][0])
    if stable_joint_count != render_stats["sequence_stable_joint_count"]:
        raise ValueError(f"{candidate.source_id}: requested and rendered topology disagree")
    joint_change_frames = [
        int(index) for index in np.flatnonzero(np.diff(joint_counts)) + 1
    ]
    bone_change_frames = [
        int(index) for index in np.flatnonzero(np.diff(bone_counts)) + 1
    ]
    allowed_boundaries = set(render_stats["sequence_shot_boundaries_zero_based"])
    if (not set(joint_change_frames).issubset(allowed_boundaries)
            or not set(bone_change_frames).issubset(allowed_boundaries)):
        raise ValueError(f"{candidate.source_id}: topology changes away from a camera cut")
    render_stats.update({
        "sequence_joint_count_change_count": len(joint_change_frames),
        "sequence_joint_count_change_frames_zero_based": joint_change_frames,
        "sequence_bone_count_change_count": len(bone_change_frames),
        "sequence_bone_count_change_frames_zero_based": bone_change_frames,
        "sequence_stable_bone_count": stable_bone_count,
        "pose_model_rendered_joint_count": int(np.sum(joint_counts)),
        "pose_model_recovery_joint_count": int(np.sum(joint_counts)),
    })
    return video_metadata(input_path), video_metadata(target_path), render_stats


def _validate_rtmpose_sample_contract(sample_dir: Path, metadata: dict) -> None:
    optional = metadata.get("optional", {})
    required_constants = {
        "window_size_max_frames": defaults.WINDOW_SIZE,
        "window_stride_frames": defaults.STRIDE,
        "window_selection_salt": defaults.WINDOW_SELECTION_SALT,
        "raw_window_candidate_count": defaults.RAW_WINDOW_CANDIDATE_COUNT,
        "selected_window_count": defaults.EXPECTED_SAMPLE_COUNT,
        "rtmlib_version": defaults.RTMLIB_VERSION,
        "onnxruntime_version": defaults.ONNXRUNTIME_VERSION,
        "rtmpose_model_url": defaults.RTMPOSE_MODEL_URL,
        "rtmpose_model_sha256": defaults.RTMPOSE_MODEL_SHA256,
        "rtmpose_input_size": list(defaults.RTMPOSE_INPUT_SIZE),
        "rtmpose_bbox_expansion_fraction": defaults.RTMPOSE_BBOX_EXPANSION,
        "rtmpose_min_joint_confidence": defaults.RTMPOSE_MIN_JOINT_CONFIDENCE,
        "rtmpose_landscape_rotation_ratio_threshold": (
            defaults.RTMPOSE_LANDSCAPE_ROTATION_RATIO
        ),
        "rtmpose_cut_mean_absdiff_threshold": (
            defaults.RTMPOSE_CUT_MEAN_ABSDIFF_THRESHOLD
        ),
        "rtmpose_cut_analysis_size": list(defaults.RTMPOSE_CUT_ANALYSIS_SIZE),
        "renderer_contract_sha256": defaults.RENDERER_CONTRACT_SHA256,
        "cross_video_donor_used": False,
        "official_coordinates_drawn": False,
        "sequence_coordinate_source": "rtmpose",
        "pose_alignment_mode": "bbox-guided-rtmpose-window-track",
        "sequence_coordinate_source_change_count": 0,
        "rendered_isolated_joint_count": 0,
        "suppressed_isolated_joint_count": 0,
        "rendered_multi_component_frame_count": 0,
        "temporal_trail_segment_count": 0,
    }
    if any(optional.get(key) != value for key, value in required_constants.items()):
        raise ValueError("sample does not seal the RTMPose-first window contract")
    if metadata.get("pipeline", {}).get("version") != defaults.PIPELINE_VERSION:
        raise ValueError("sample pipeline version is not the current RTMPose-first contract")
    if (Path(sample_dir, "prompt.txt").read_text(encoding="utf-8")
            != defaults.PROMPT.strip() + "\n"):
        raise ValueError("sample prompt bytes differ from the sealed RTMPose-first prompt")
    frame_count = optional.get("frame_count")
    start = optional.get("source_frame_start_one_based")
    end = optional.get("source_frame_end_one_based")
    source_frames = optional.get("source_sequence_frame_count")
    if (not isinstance(frame_count, int) or not 1 <= frame_count <= defaults.WINDOW_SIZE
            or not isinstance(start, int) or not isinstance(end, int)
            or end - start + 1 != frame_count
            or not isinstance(source_frames, int) or not 1 <= start <= end <= source_frames):
        raise ValueError("sample window boundaries are invalid")
    source_window_id = optional.get("source_window_id")
    expected_window_id = (
        f"{optional.get('source_sequence_id')}:frames={start:06d}-{end:06d}"
    )
    if (source_window_id != expected_window_id
            or metadata.get("source", {}).get("sample_id") != source_window_id):
        raise ValueError("sample source window identity is inconsistent")
    expected_selection_sha = hashlib.sha256(
        (
            f"{defaults.WINDOW_SELECTION_SALT}:{optional.get('source_sequence_id')}:"
            f"{start - 1}:{end}"
        ).encode("utf-8")
    ).hexdigest()
    if optional.get("window_selection_sha256") != expected_selection_sha:
        raise ValueError("sample window selection digest is inconsistent")
    stable_joints = optional.get("sequence_stable_joint_count")
    stable_bones = optional.get("sequence_stable_bone_count")
    active_frames = optional.get("sequence_active_frame_count")
    inactive_frames = optional.get("sequence_inactive_frame_count")
    activity_transitions = optional.get("sequence_activity_transition_count")
    active_segments = optional.get("sequence_active_segment_count")
    joint_changes = optional.get("sequence_joint_count_change_frames_zero_based")
    bone_changes = optional.get("sequence_bone_count_change_frames_zero_based")
    cut_boundaries = optional.get("sequence_shot_boundaries_zero_based")
    topology_policy = optional.get("sequence_topology_policy")
    if (not isinstance(stable_joints, int) or stable_joints < 4
            or not isinstance(stable_bones, int) or stable_bones <= 0
            or not isinstance(active_frames, int) or active_frames <= 0
            or not isinstance(inactive_frames, int)
            or active_frames + inactive_frames != frame_count
            or not isinstance(activity_transitions, int)
            or not isinstance(active_segments, int) or active_segments <= 0
            or not isinstance(joint_changes, list) or not isinstance(bone_changes, list)
            or not isinstance(cut_boundaries, list)
            or optional.get("sequence_joint_count_change_count") != len(joint_changes)
            or optional.get("sequence_bone_count_change_count") != len(bone_changes)
            or set(joint_changes) - set(cut_boundaries)
            or set(bone_changes) - set(cut_boundaries)
            or optional.get("rendered_joint_count") != stable_joints * active_frames
            or optional.get("rendered_inter_joint_bone_count") != stable_bones * active_frames
            or optional.get("pose_model_rendered_joint_count") != stable_joints * active_frames
            or optional.get("pose_detector_pseudo_labels") is not True
            or optional.get("rendered_component_count_max") != 1
            or optional.get("empty_target_frame_count") != inactive_frames
            or optional.get("rtmpose_unsupported_cut_delimited_frame_count") != inactive_frames
            or optional.get("rtmpose_detection_frame_count", 0) > active_frames):
        raise ValueError("RTMPose target violates its cut-stable connected topology")
    if inactive_frames == 0:
        if (topology_policy != "sequence-stable" or activity_transitions != 0
                or active_segments != 1 or joint_changes or bone_changes):
            raise ValueError("ordinary RTMPose window must retain one stable topology")
    elif (topology_policy != "cut-stable" or not cut_boundaries
            or activity_transitions != len(joint_changes)
            or joint_changes != bone_changes):
        raise ValueError("empty RTMPose shots are not bound to source camera cuts")
    bbox_ratio = optional.get("rtmpose_median_valid_bbox_width_height_ratio")
    expected_orientations = (
        [90, 270]
        if isinstance(bbox_ratio, (int, float))
        and bbox_ratio >= defaults.RTMPOSE_LANDSCAPE_ROTATION_RATIO
        else list(defaults.RTMPOSE_ORIENTATION_ORDER)
    )
    if (optional.get("rtmpose_orientation_candidate_degrees") != expected_orientations
            or optional.get("sequence_fixed_model_orientation_degrees")
            not in expected_orientations):
        raise ValueError("RTMPose fixed orientation disagrees with the bbox shape policy")
    a, b = (
        video_metadata(Path(sample_dir) / f"{role}_video.mp4")
        for role in ("input", "target")
    )
    if (a["num_frames"] != frame_count or b["num_frames"] != frame_count
            or a["fps"] != defaults.FPS or b["fps"] != defaults.FPS):
        raise ValueError("Penn RTMPose Input/Target timing disagrees with its window")


def validate_task_sample(sample_dir: Path, *, expected_pipeline_commit: str | None = None) -> None:
    validate_sample(sample_dir)
    metadata = json.loads((Path(sample_dir) / "metadata.json").read_text(encoding="utf-8"))
    if (expected_pipeline_commit is not None
            and metadata["pipeline"]["commit"] != expected_pipeline_commit):
        raise ValueError(
            "sample pipeline.commit does not match the current formal generation commit"
        )
    optional = metadata.get("optional", {})
    if optional.get("sequence_coordinate_source") == "rtmpose":
        _validate_rtmpose_sample_contract(Path(sample_dir), metadata)
        return
    sealed_values = {
        "upstream_publisher_renderer_sha256": defaults.PUBLISHER_RENDERER_SHA256,
        "renderer_contract_sha256": defaults.RENDERER_CONTRACT_SHA256,
        "pose_model_version": defaults.MEDIAPIPE_VERSION,
        "pose_detection_model_sha256": defaults.POSE_DETECTION_MODEL_SHA256,
        "pose_landmark_model_sha256": defaults.POSE_LANDMARK_MODEL_SHA256,
        "pose_min_common_official_anchors": defaults.POSE_MIN_COMMON_ANCHORS,
        "pose_frame_alignment_max_median_diagonal_fraction": (
            defaults.POSE_FRAME_ALIGNMENT_MAX_MEDIAN_DIAG
        ),
        "pose_frame_alignment_max_anchor_diagonal_fraction": (
            defaults.POSE_FRAME_ALIGNMENT_MAX_ANCHOR_DIAG
        ),
        "official_sentinel_max_coordinate": defaults.OFFICIAL_SENTINEL_MAX_COORDINATE,
        "official_stable_min_coverage": defaults.OFFICIAL_STABLE_MIN_COVERAGE,
        "official_stable_min_connected_joints": defaults.OFFICIAL_STABLE_MIN_CONNECTED_JOINTS,
        "model_stable_min_connected_joints": defaults.MODEL_STABLE_MIN_CONNECTED_JOINTS,
        "model_recovery_min_joints_per_frame": defaults.MODEL_RECOVERY_MIN_JOINTS_PER_FRAME,
        "model_stable_min_accepted_frame_fraction": (
            defaults.MODEL_STABLE_MIN_ACCEPTED_FRAME_FRACTION
        ),
        "official_donor_min_anchors": defaults.OFFICIAL_DONOR_MIN_ANCHORS,
        "official_donor_stable_min_connected_joints": (
            defaults.OFFICIAL_DONOR_STABLE_MIN_CONNECTED_JOINTS
        ),
        "official_donor_min_topology_anchors": defaults.OFFICIAL_DONOR_MIN_TOPOLOGY_ANCHORS,
        "official_donor_max_median_diagonal_fraction": (
            defaults.OFFICIAL_DONOR_MAX_MEDIAN_DIAG
        ),
        "official_donor_maximum_frame_median_diagonal_fraction": (
            defaults.OFFICIAL_DONOR_MAX_FRAME_MEDIAN_DIAG
        ),
        "official_donor_anchor_error_percentile_95_maximum_diagonal_fraction": (
            defaults.OFFICIAL_DONOR_MAX_ANCHOR_P95_DIAG
        ),
        "sequence_empty_interval_min_frames": defaults.SEQUENCE_EMPTY_INTERVAL_MIN_FRAMES,
        "shot_cut_mean_absdiff_threshold": defaults.SHOT_CUT_MEAN_ABSDIFF_THRESHOLD,
        "shot_cut_analysis_dimensions": [
            defaults.SHOT_CUT_ANALYSIS_WIDTH, defaults.SHOT_CUT_ANALYSIS_HEIGHT,
        ],
        "shot_stable_min_visible_coverage": defaults.SHOT_STABLE_MIN_VISIBLE_COVERAGE,
        "shot_relaxed_min_visible_coverage": defaults.SHOT_RELAXED_MIN_VISIBLE_COVERAGE,
        "shot_stable_min_connected_joints": defaults.SHOT_STABLE_MIN_CONNECTED_JOINTS,
        "shot_active_min_visible_fraction": defaults.SHOT_ACTIVE_MIN_VISIBLE_FRACTION,
        "shot_active_min_visible_joints": defaults.SHOT_ACTIVE_MIN_VISIBLE_JOINTS,
        "shot_active_min_run_frames": defaults.SHOT_ACTIVE_MIN_RUN_FRAMES,
        "shot_activity_bridge_max_frames": defaults.SHOT_ACTIVITY_BRIDGE_MAX_FRAMES,
    }
    if any(optional.get(key) != value for key, value in sealed_values.items()):
        raise ValueError("sample does not seal the sequence-stable articulated pose policy")
    source_id = metadata.get("source", {}).get("sample_id")
    expected_shot_boundaries = list(
        defaults.SHOT_AWARE_EXPECTED_BOUNDARIES.get(source_id, ())
    )
    if (optional.get("shot_aware_topology_enabled") !=
            (source_id in defaults.SHOT_AWARE_SOURCE_IDS) or
            optional.get("shot_expected_boundaries_zero_based") !=
            expected_shot_boundaries):
        raise ValueError("sample shot-aware disposition is inconsistent with its source")
    if any(optional.get(key) != 0 for key in (
            "rendered_isolated_joint_count", "suppressed_isolated_joint_count",
            "rendered_multi_component_frame_count", "temporal_trail_segment_count",
            "sequence_coordinate_source_change_count")):
        raise ValueError("sample target contains detached, temporal, or mixed-source geometry")

    frame_count = optional.get("frame_count")
    stable_joints = optional.get("sequence_stable_joint_count")
    stable_bones = optional.get("sequence_stable_bone_count")
    coordinate_source = optional.get("sequence_coordinate_source")
    if not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError("sample frame count is invalid")
    if not isinstance(stable_joints, int) or not isinstance(stable_bones, int):
        raise ValueError("sample does not declare its frozen topology")
    active_frames = optional.get("sequence_active_frame_count")
    inactive_frames = optional.get("sequence_inactive_frame_count")
    activity_transitions = optional.get("sequence_activity_transition_count")
    topology_policy = optional.get("sequence_topology_policy")
    if (not isinstance(active_frames, int) or not isinstance(inactive_frames, int) or
            active_frames + inactive_frames != frame_count or
            optional.get("empty_target_frame_count") != inactive_frames):
        raise ValueError("sample activity intervals disagree with rendered topology")
    all_invisible = optional.get("all_invisible_frame_count") == frame_count
    unsupported_empty = optional.get("unsupported_sequence_empty") is True
    if all_invisible:
        if (coordinate_source != "empty" or optional.get("pose_alignment_mode") !=
                "visibility-zero-empty" or stable_joints != 0 or stable_bones != 0 or
                topology_policy != "empty" or unsupported_empty or
                optional.get("unsupported_sequence_empty_reason") is not None or
                active_frames != 0 or inactive_frames != frame_count or
                activity_transitions != 0 or optional.get("sequence_active_segment_count") != 0 or
                optional.get("rendered_joint_count") != 0 or
                optional.get("rendered_inter_joint_bone_count") != 0):
            raise ValueError("all-invisible source must remain an empty stable target")
    elif (unsupported_empty or optional.get("unsupported_sequence_empty_reason") is not None):
        raise ValueError("ordinary blank Target fallback is forbidden")
    elif topology_policy == "sequence-stable":
        minimum_stable = (
            defaults.OFFICIAL_DONOR_STABLE_MIN_CONNECTED_JOINTS
            if coordinate_source == "official-donor-completed"
            else defaults.OFFICIAL_STABLE_MIN_CONNECTED_JOINTS
        )
        if (stable_joints < minimum_stable or
                stable_bones <= 0 or active_frames <= 0 or
                optional.get("sequence_active_segment_count", 0) <= 0 or
                optional.get("rendered_joint_count") != stable_joints * active_frames or
                optional.get("rendered_inter_joint_bone_count") != stable_bones * active_frames or
                optional.get("sequence_joint_count_change_count") != activity_transitions or
                optional.get("sequence_bone_count_change_count") != activity_transitions or
                optional.get("sequence_topology_segment_count") != 0 or
                optional.get("sequence_shot_boundary_count") != 0 or
                optional.get("rendered_component_count_max") != 1):
            raise ValueError("non-empty target does not retain one fixed connected topology")
    elif topology_policy == "source-shot-stable":
        expected_boundaries = list(
            defaults.SHOT_AWARE_EXPECTED_BOUNDARIES.get(source_id, ())
        )
        segments = optional.get("sequence_topology_segments")
        if (source_id not in defaults.SHOT_AWARE_SOURCE_IDS or
                optional.get("sequence_shot_boundaries_zero_based") != expected_boundaries or
                optional.get("sequence_shot_boundary_count") != len(expected_boundaries) or
                not isinstance(segments, list) or not segments or
                optional.get("sequence_topology_segment_count") != len(segments)):
            raise ValueError("shot-aware target does not bind the declared RGB cuts")
        joint_timeline = np.zeros(frame_count, dtype=int)
        bone_timeline = np.zeros(frame_count, dtype=int)
        previous_end = -1
        shot_bounds = [0, *expected_boundaries, frame_count]
        for segment in segments:
            shot_index = segment.get("shot_index")
            start = segment.get("active_start_frame_zero_based")
            end = segment.get("active_end_frame_zero_based")
            joint_count = segment.get("stable_joint_count")
            bone_count = segment.get("stable_bone_count")
            joint_indices = segment.get("stable_joint_indices")
            threshold = segment.get("visible_coverage_threshold")
            minimum_visible = segment.get("minimum_visible_joint_support")
            if (not isinstance(shot_index, int) or not 0 <= shot_index < len(shot_bounds) - 1 or
                    not isinstance(start, int) or not isinstance(end, int) or
                    start <= previous_end or end < start or end >= frame_count or
                    segment.get("shot_start_frame_zero_based") != shot_bounds[shot_index] or
                    segment.get("shot_end_frame_zero_based") != shot_bounds[shot_index + 1] - 1 or
                    not shot_bounds[shot_index] <= start <= end < shot_bounds[shot_index + 1] or
                    end - start + 1 < defaults.SHOT_ACTIVE_MIN_RUN_FRAMES or
                    not isinstance(joint_count, int) or
                    joint_count < defaults.SHOT_STABLE_MIN_CONNECTED_JOINTS or
                    not isinstance(bone_count, int) or bone_count <= 0 or
                    not isinstance(joint_indices, list) or len(joint_indices) != joint_count or
                    len(set(joint_indices)) != joint_count or
                    threshold not in (
                        defaults.SHOT_STABLE_MIN_VISIBLE_COVERAGE,
                        defaults.SHOT_RELAXED_MIN_VISIBLE_COVERAGE,
                    ) or not isinstance(minimum_visible, int) or
                    minimum_visible < defaults.SHOT_ACTIVE_MIN_VISIBLE_JOINTS):
                raise ValueError("shot-aware topology segment is malformed")
            previous_end = end
            joint_timeline[start:end + 1] = joint_count
            bone_timeline[start:end + 1] = bone_count
        active_timeline = joint_timeline > 0
        expected_joint_changes = [
            int(index) for index in np.flatnonzero(np.diff(joint_timeline)) + 1
        ]
        expected_bone_changes = [
            int(index) for index in np.flatnonzero(np.diff(bone_timeline)) + 1
        ]
        expected_activity_transitions = int(np.count_nonzero(
            np.diff(active_timeline.astype(np.int8))
        ))
        expected_active_segments = int(np.count_nonzero(
            active_timeline & ~np.r_[False, active_timeline[:-1]]
        ))
        if (active_frames != int(np.count_nonzero(active_timeline)) or
                inactive_frames != frame_count - active_frames or
                activity_transitions != expected_activity_transitions or
                optional.get("sequence_active_segment_count") != expected_active_segments or
                stable_joints != int(np.max(joint_timeline)) or
                stable_bones != int(np.max(bone_timeline)) or
                optional.get("rendered_joint_count") != int(np.sum(joint_timeline)) or
                optional.get("rendered_inter_joint_bone_count") != int(np.sum(bone_timeline)) or
                optional.get("sequence_joint_count_change_count") != len(expected_joint_changes) or
                optional.get("sequence_joint_count_change_frames_zero_based") !=
                expected_joint_changes or
                optional.get("sequence_bone_count_change_count") != len(expected_bone_changes) or
                optional.get("sequence_bone_count_change_frames_zero_based") !=
                expected_bone_changes or optional.get("rendered_component_count_max") != 1):
            raise ValueError("shot-aware target timeline disagrees with its sealed segments")
    elif not all_invisible:
        raise ValueError("non-empty target has an unknown topology policy")

    model_rendered = optional.get("pose_model_rendered_joint_count", 0)
    if optional.get("pose_detector_pseudo_labels") != bool(model_rendered):
        raise ValueError("pose-derived flag disagrees with rendered model joint counts")
    if coordinate_source == "official":
        expected_official_mode = (
            "official-shot-stable" if topology_policy == "source-shot-stable"
            else "official-sequence-stable"
        )
        if (optional.get("pose_alignment_mode") != expected_official_mode or
                model_rendered != 0 or optional.get("official_sequence_rendered_joint_count") !=
                optional.get("rendered_joint_count")):
            raise ValueError("official sequence track provenance is inconsistent")
    elif coordinate_source == "mediapipe":
        expected_mode = (
            "stable-mediapipe-coordinate-recovery"
            if optional.get("legacy_coordinate_corruption_detected")
            else "official-gated-stable-mediapipe-recovery"
        )
        if (optional.get("pose_alignment_mode") != expected_mode or
                model_rendered != optional.get("rendered_joint_count") or
                optional.get("sequence_fixed_model_orientation_degrees") not in
                (0, 90, 180, 270) or
                sum(bool(count) for count in
                    optional.get("pose_model_selected_orientation_frame_count", {}).values()) != 1):
            raise ValueError("model sequence track provenance is inconsistent")
        if not optional.get("legacy_coordinate_corruption_detected"):
            accepted_frame_median = optional.get(
                "pose_model_accepted_alignment_maximum_frame_median_diagonal_fraction"
            )
            accepted_anchor_maximum = optional.get(
                "pose_model_accepted_alignment_maximum_diagonal_fraction"
            )
            if (not isinstance(accepted_frame_median, (int, float)) or
                    not isinstance(accepted_anchor_maximum, (int, float)) or
                    accepted_frame_median > defaults.POSE_FRAME_ALIGNMENT_MAX_MEDIAN_DIAG or
                    accepted_anchor_maximum > defaults.POSE_FRAME_ALIGNMENT_MAX_ANCHOR_DIAG):
                raise ValueError("accepted model sequence frames exceed the sealed anchor gate")
    elif coordinate_source == "official-donor-completed":
        if (optional.get("pose_alignment_mode") != "official-donor-sequence-completion" or
                model_rendered != 0 or optional.get("pose_detector_pseudo_labels") is not False or
                not isinstance(optional.get("official_donor_selected_source_id"), str) or
                optional.get("official_donor_anchor_joint_count", 0) <
                defaults.OFFICIAL_DONOR_MIN_ANCHORS or
                optional.get("official_donor_topology_anchor_joint_count", 0) <
                defaults.OFFICIAL_DONOR_MIN_TOPOLOGY_ANCHORS or
                optional.get("official_donor_qualified_candidate_count", 0) <= 0 or
                optional.get("official_donor_anchor_error_median_diagonal_fraction", 1.0) >
                defaults.OFFICIAL_DONOR_MAX_MEDIAN_DIAG or
                optional.get(
                    "official_donor_anchor_error_maximum_frame_median_diagonal_fraction", 1.0
                ) > defaults.OFFICIAL_DONOR_MAX_FRAME_MEDIAN_DIAG or
                optional.get("official_donor_anchor_error_percentile_95_diagonal_fraction", 1.0) >
                defaults.OFFICIAL_DONOR_MAX_ANCHOR_P95_DIAG or
                optional.get("official_sequence_rendered_joint_count") !=
                optional.get("rendered_joint_count")):
            raise ValueError("official donor completion provenance is inconsistent")
    elif coordinate_source == "empty":
        if not all_invisible:
            raise ValueError("empty sequence is allowed only when no primary person is supported")
    else:
        raise ValueError("unknown sequence coordinate source")
    if (optional.get("legacy_coordinate_corruption_detected") is True and
            optional.get("pose_alignment_mode") != "stable-mediapipe-coordinate-recovery"):
        raise ValueError("legacy coordinate corruption has an invalid recovery disposition")
    if optional.get("empty_target_frame_count", -1) > optional.get("frame_count", -1):
        raise ValueError("empty target frame count exceeds source frame count")
    a,b=(video_metadata(Path(sample_dir)/f'{role}_video.mp4') for role in ('input','target'))
    if a['num_frames']!=b['num_frames'] or a['fps']!=b['fps']: raise ValueError('Penn input/target timing mismatch')


def _load_selection(selection_file: Path, candidates: list[Candidate], selected_source_ids: list[str] | None) -> list[tuple[int, Candidate]]:
    """Bind representative windows to the complete selected 3,386-window order."""
    payload = json.loads(selection_file.read_text(encoding="utf-8"))
    entries = payload.get("candidates")
    if (payload.get("schema_version") != "task34-penn-window-gate-b-selection/2.0"
            or not isinstance(entries, list)):
        raise ValueError("invalid Penn Gate B selection schema")
    by_source = {candidate.source_id: (index, candidate) for index, candidate in enumerate(candidates)}
    requested = set(selected_source_ids or [])
    if requested and not requested.issubset({entry.get("source_window_id") for entry in entries}):
        raise ValueError("--selection-source-id is not in the frozen selection")
    selected: list[tuple[int, Candidate]] = []
    seen: set[str] = set()
    for entry in entries:
        source_id = entry.get("source_window_id")
        if not isinstance(source_id, str) or source_id in seen:
            raise ValueError("selection source window IDs must be unique strings")
        seen.add(source_id)
        if requested and source_id not in requested:
            continue
        if source_id not in by_source:
            raise ValueError(f"selected Penn window is absent from full candidate order: {source_id}")
        index, candidate = by_source[source_id]
        if (entry.get("candidate_index") != index
                or entry.get("source_sequence_id") != candidate.sequence_id
                or entry.get("source_frame_start_one_based") !=
                    candidate.source_frame_start_zero_based + 1
                or entry.get("source_frame_end_one_based") !=
                    candidate.source_frame_end_zero_based + 1
                or entry.get("frame_count") != candidate.frame_count):
            raise ValueError(
                f"selection entry does not match full Penn window ordering: {source_id}"
            )
        selected.append((index, candidate))
    if requested and len(selected) != len(requested):
        raise ValueError("not every requested selection source was resolved")
    if not selected:
        raise ValueError("frozen Penn Gate B selection is empty")
    return selected

class TaskPipeline:
    def __init__(self, config: dict | None = None):
        values = config or {}
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.num_samples = values.get("num_samples")
        self.selection_file = (
            Path(values["selection_file"]) if values.get("selection_file") else None
        )
        self.selection_source_ids = values.get("selection_source_id")
        self.local_only = bool(values.get("local_only"))
        self.validation_s3_uri = values.get("validation_s3_uri")
        self.validation_run_id = values.get("validation_run_id")
        self.final_s3_uri = values.get("final_s3_uri")
        if sum(bool(value) for value in (
                self.local_only, self.validation_s3_uri, self.final_s3_uri)) != 1:
            raise RuntimeError(
                "use exactly one of local-only, exact Gate B validation URI, or canonical Final URI"
            )
        if self.num_samples and self.selection_file:
            raise RuntimeError("--num-samples and --selection-file are mutually exclusive")
        if self.selection_source_ids and not self.selection_file:
            raise RuntimeError("--selection-source-id requires --selection-file")
        if self.validation_s3_uri:
            if not isinstance(self.validation_run_id, str):
                raise ValueError("validation-run-id is required for formal validation")
            self._validate_validation_uri(
                str(self.validation_s3_uri), self.validation_run_id
            )
        if (self.final_s3_uri
                and str(self.final_s3_uri).rstrip("/") != defaults.FINAL_S3_URI):
            raise ValueError(f"Final URI must be exactly {defaults.FINAL_S3_URI}/")
        task_root = Path(__file__).resolve().parents[2]
        self.generation_commit = (
            resolve_clean_commit(task_root)
            if (self.validation_s3_uri or self.final_s3_uri)
            else self._head_sha()
        )
        self.s3 = boto3.client("s3", region_name="us-east-2")

    @staticmethod
    def _head_sha() -> str:
        return subprocess.run(
            [
                "git", "-C", str(Path(__file__).resolve().parents[2]),
                "rev-parse", "HEAD",
            ],
            check=True, text=True, capture_output=True,
        ).stdout.strip()

    @classmethod
    def _validate_validation_uri(cls, uri: str, generation_run_id: str) -> None:
        expected = defaults.validation_s3_uri(generation_run_id)
        if uri.rstrip("/") != expected:
            raise ValueError(f"validation URI must be exactly {expected}/")

    def run(self) -> list[str]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        outputs: list[str] = []
        with tempfile.TemporaryDirectory(prefix="task34-penn-") as temporary:
            local_archive = Path(temporary) / "Penn_Action.tar.gz"
            self.s3.download_file(
                "__OMNI_TV2V_BUCKET__", defaults.ARCHIVE_KEY, str(local_archive)
            )
            with tarfile.open(local_archive, "r:gz") as archive:
                candidates = enumerate_candidates(archive)
                if self.selection_file:
                    selected = _load_selection(
                        self.selection_file, candidates, self.selection_source_ids
                    )
                else:
                    selected = list(enumerate(candidates))
                    if self.num_samples:
                        selected = selected[:int(self.num_samples)]
                estimator = RTMPose(
                    defaults.RTMPOSE_MODEL_URL,
                    model_input_size=defaults.RTMPOSE_INPUT_SIZE,
                    backend="onnxruntime",
                    device="cpu",
                )
                _verify_pose_runtime(estimator)
                for index, candidate in selected:
                    sample_id = f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{index:09d}"
                    destination = self.output_root / sample_id
                    if destination.exists():
                        validate_task_sample(
                            destination,
                            expected_pipeline_commit=self.generation_commit,
                        )
                    else:
                        with tempfile.TemporaryDirectory() as sample_temporary:
                            input_path = Path(sample_temporary) / "input.mp4"
                            target_path = Path(sample_temporary) / "target.mp4"
                            input_media, target_media, render_stats = render_videos(
                                archive, candidate, input_path, target_path, estimator
                            )
                            start = candidate.source_frame_start_zero_based + 1
                            end = candidate.source_frame_end_zero_based + 1
                            metadata = {
                                "schema_version": "1.2",
                                "sample_id": sample_id,
                                "task": {
                                    "id": defaults.TASK_ID,
                                    "name": defaults.TASK_NAME,
                                    "modality": "v2v",
                                },
                                "source": {
                                    "dataset": defaults.DATASET_NAME,
                                    "split": str(candidate.split),
                                    "sample_id": candidate.source_id,
                                    "uri": defaults.RAW_S3_URI,
                                },
                                "media": {
                                    "input": {"file": "input_video.mp4", **input_media},
                                    "target": {"file": "target_video.mp4", **target_media},
                                },
                                "pipeline": {
                                    "name": defaults.TASK_NAME,
                                    "version": defaults.PIPELINE_VERSION,
                                    "commit": self.generation_commit,
                                },
                                "optional": {
                                    "action": candidate.action,
                                    "candidate_index": index,
                                    "source_sequence_id": candidate.sequence_id,
                                    "source_window_id": candidate.source_id,
                                    "source_sequence_frame_count": (
                                        candidate.source_sequence_frame_count
                                    ),
                                    "source_frame_start_one_based": start,
                                    "source_frame_end_one_based": end,
                                    "frame_count": candidate.frame_count,
                                    "window_ordinal": candidate.window_ordinal,
                                    "window_size_max_frames": defaults.WINDOW_SIZE,
                                    "window_stride_frames": defaults.STRIDE,
                                    "native_short_window": (
                                        candidate.source_sequence_frame_count < defaults.WINDOW_SIZE
                                    ),
                                    "tail_aligned_window": candidate.tail_aligned,
                                    "source_bbox_tail_repaired": (
                                        candidate.bbox_tail_repaired
                                    ),
                                    "window_selection_salt": defaults.WINDOW_SELECTION_SALT,
                                    "window_selection_sha256": candidate.selection_sha256,
                                    "raw_window_candidate_count": (
                                        defaults.RAW_WINDOW_CANDIDATE_COUNT
                                    ),
                                    "selected_window_count": defaults.EXPECTED_SAMPLE_COUNT,
                                    "visible_joint_count": candidate.visible_joint_count,
                                    "occluded_joint_count": candidate.occluded_joint_count,
                                    "all_invisible_frame_count": (
                                        candidate.all_invisible_frame_count
                                    ),
                                    "renderer_contract_sha256": (
                                        defaults.RENDERER_CONTRACT_SHA256
                                    ),
                                    "rtmlib_version": defaults.RTMLIB_VERSION,
                                    "onnxruntime_version": defaults.ONNXRUNTIME_VERSION,
                                    "rtmpose_model_url": defaults.RTMPOSE_MODEL_URL,
                                    "rtmpose_model_sha256": defaults.RTMPOSE_MODEL_SHA256,
                                    "rtmpose_input_size": list(defaults.RTMPOSE_INPUT_SIZE),
                                    "rtmpose_bbox_expansion_fraction": (
                                        defaults.RTMPOSE_BBOX_EXPANSION
                                    ),
                                    "rtmpose_min_joint_confidence": (
                                        defaults.RTMPOSE_MIN_JOINT_CONFIDENCE
                                    ),
                                    **render_stats,
                                },
                                "identity": {},
                            }
                            metadata["identity"] = {
                                "sample_fingerprint": compute_sample_fingerprint(metadata)
                            }
                            write_sample(
                                TaskSample(
                                    sample_id, defaults.PROMPT,
                                    input_path, target_path, metadata,
                                ),
                                self.output_root,
                            )
                    validate_task_sample(
                        destination,
                        expected_pipeline_commit=self.generation_commit,
                    )
                    publish_uri = self.validation_s3_uri or self.final_s3_uri
                    if (publish_uri and not sample_exists(
                            sample_id, str(publish_uri), s3_client=self.s3)):
                        publish_sample(
                            destination, str(publish_uri), s3_client=self.s3
                        )
                    outputs.append(str(destination))
        return outputs
