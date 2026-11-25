#!/usr/bin/env python3
"""Fully decode planned RGB and measure independent visual alignment/privacy cues."""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stream_extract_selected import digest, validate_plan  # noqa: E402
from src.pipeline.alignment import (  # noqa: E402
    choose_quantile_frames,
    match_projected_hands,
    read_keypoint_jsonl,
)
from src.pipeline.camera import (  # noqa: E402
    project_distorted_points,
    read_gigahands_calibrations,
)


SCHEMA = "task316-gigahands-full-visual-alignment-privacy-audit/2"
HAND_SAMPLE_COUNT = 9
MINIMUM_VISIBLE_JOINTS = 5
HAND_ANALYSIS_MIN_DIMENSION = 512
HAND_ANALYSIS_MAX_DIMENSION = 960
HAND_ROI_EXPANSION = 2.5
HAND_ROI_MINIMUM_SIZE_PX = 192
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.3
FACE_ANALYSIS_MAX_DIMENSION = 640


def strict_line_count(path):
    try:
        with Path(path).open(encoding="utf-8") as handle:
            count = 0
            for line in handle:
                if not line.strip():
                    raise ValueError(f"blank source text row: {path}")
                count += 1
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read source text: {path}") from exc
    if not count:
        raise ValueError(f"empty source text: {path}")
    return count


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resize_for_analysis(frame, maximum_dimension, *, minimum_dimension=0):
    height, width = frame.shape[:2]
    longest = max(width, height)
    if minimum_dimension and longest < minimum_dimension:
        scale = float(minimum_dimension) / longest
    else:
        scale = min(1.0, float(maximum_dimension) / longest)
    if scale == 1.0:
        return frame, scale
    return (
        cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
        scale,
    )


def project_hand_sequence(points, chosen_frame_indexes, frame_count, calibration):
    """Project the release's dense zero-based 3D prefix and mask to chosen frames.

    Unlike the MANO parameter arrays, the official ``keypoints_3d`` JSONL rows are
    dense source-frame rows from frame zero.  The per-side ``chosen_frames`` files
    are quality/presence masks into that dense axis, not row-to-frame maps.
    """

    if len(points) < 1 or len(points) > frame_count:
        raise ValueError("3D keypoint rows must be a non-empty RGB-frame prefix")
    if not isinstance(chosen_frame_indexes, list):
        raise ValueError("chosen frames must be a list")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in chosen_frame_indexes
    ):
        raise ValueError("chosen frames must be integer indexes")
    if chosen_frame_indexes != sorted(set(chosen_frame_indexes)):
        raise ValueError("chosen frames must be strictly increasing and unique")
    if (
        not chosen_frame_indexes
        or chosen_frame_indexes[0] < 0
        or chosen_frame_indexes[-1] >= len(points)
    ):
        raise ValueError("chosen frames must lie inside the dense 3D keypoint prefix")
    projected_rows, _, depth_valid = project_distorted_points(
        points[:, :, :3].reshape(-1, 3), calibration
    )
    projected_rows = projected_rows.reshape(len(points), 21, 2)
    valid_rows = depth_valid.reshape(len(points), 21) & (points[:, :, 3] > 0)
    in_frame = (
        (projected_rows[:, :, 0] >= 0)
        & (projected_rows[:, :, 0] < calibration.width)
        & (projected_rows[:, :, 1] >= 0)
        & (projected_rows[:, :, 1] < calibration.height)
    )
    chosen_mask = np.zeros(len(points), dtype=np.bool_)
    chosen_mask[chosen_frame_indexes] = True
    projected = np.full((frame_count, 21, 2), np.nan, dtype=np.float64)
    valid = np.zeros((frame_count, 21), dtype=np.bool_)
    projected[: len(points)] = projected_rows
    valid[: len(points)] = valid_rows & in_frame & chosen_mask[:, np.newaxis]
    return projected, valid


def mediapipe_detections(frame, detector, *, origin=(0, 0)):
    analysis, scale = resize_for_analysis(
        frame,
        HAND_ANALYSIS_MAX_DIMENSION,
        minimum_dimension=HAND_ANALYSIS_MIN_DIMENSION,
    )
    result = detector.process(cv2.cvtColor(analysis, cv2.COLOR_BGR2RGB))
    landmarks = result.multi_hand_landmarks or []
    height, width = analysis.shape[:2]
    detections = np.asarray(
        [
            [[point.x * width / scale, point.y * height / scale] for point in hand.landmark]
            for hand in landmarks
        ],
        dtype=np.float64,
    )
    if not len(detections):
        detections = np.empty((0, 21, 2), dtype=np.float64)
    if detections.shape not in {(0, 21, 2), (1, 21, 2), (2, 21, 2)}:
        raise ValueError(f"MediaPipe returned unexpected landmark shape {detections.shape}")
    if len(detections):
        detections += np.asarray(origin, dtype=np.float64)
    handedness = []
    for classification_list in result.multi_handedness or []:
        classification = classification_list.classification[0]
        handedness.append(
            {"label_untrusted": classification.label, "score": float(classification.score)}
        )
    return detections, handedness, scale


def projected_hand_roi(frame, projected, valid):
    points = np.asarray(projected)[np.asarray(valid)]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("projected hand ROI requires finite visible points")
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) / 2.0
    size = max(
        HAND_ROI_MINIMUM_SIZE_PX,
        float(np.max(maximum - minimum)) * HAND_ROI_EXPANSION,
    )
    height, width = frame.shape[:2]
    x0 = max(0, int(np.floor(center[0] - size / 2.0)))
    y0 = max(0, int(np.floor(center[1] - size / 2.0)))
    x1 = min(width, int(np.ceil(center[0] + size / 2.0)))
    y1 = min(height, int(np.ceil(center[1] + size / 2.0)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("projected hand ROI is empty after image clipping")
    return frame[y0:y1, x0:x1], [x0, y0, x1, y1]


def detect_projected_hand_rois(frame, projected_by_side, valid_by_side, detector):
    matches = {"left": None, "right": None}
    roi_records = {}
    for side in ("left", "right"):
        if not valid_by_side[side].any():
            roi_records[side] = None
            continue
        crop, bounds = projected_hand_roi(
            frame, projected_by_side[side], valid_by_side[side]
        )
        detections, handedness, scale = mediapipe_detections(
            crop, detector, origin=bounds[:2]
        )
        side_masks = {
            "left": (
                valid_by_side[side]
                if side == "left"
                else np.zeros(21, dtype=np.bool_)
            ),
            "right": (
                valid_by_side[side]
                if side == "right"
                else np.zeros(21, dtype=np.bool_)
            ),
        }
        matched = match_projected_hands(projected_by_side, side_masks, detections)
        matches[side] = matched[side]
        roi_records[side] = {
            "bounds_xyxy": bounds,
            "detected_hand_count": len(detections),
            "mediapipe_handedness_untrusted": handedness,
            "analysis_scale": scale,
        }
    return matches, roi_records


def aggregate_hand_matches(frame_records, side):
    expected = [record for record in frame_records if side in record["official_visible_sides"]]
    matched = [record["matches"][side] for record in expected if record["matches"][side]]
    point_errors = [value for match in matched for value in match["errors_px"]]
    frame_medians = [match["median_error_px"] for match in matched]
    return {
        "expected_visible_sample_frame_count": len(expected),
        "matched_sample_frame_count": len(matched),
        "matched_sample_frame_fraction": (
            float(len(matched) / len(expected)) if expected else None
        ),
        "matched_point_count": len(point_errors),
        "median_error_px": float(np.median(point_errors)) if point_errors else None,
        "p95_error_px": float(np.percentile(point_errors, 95)) if point_errors else None,
        "p95_frame_median_error_px": (
            float(np.percentile(frame_medians, 95)) if frame_medians else None
        ),
    }


def select_shard_units(source_units, shard_count, shard_index):
    if shard_count < 1:
        raise ValueError("shard count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard index must lie inside shard count")
    return [
        unit
        for global_index, unit in enumerate(source_units)
        if global_index % shard_count == shard_index
    ]


def audit_unit(unit, rgb_root, hand_root, hand_detector, face_cascade=None):
    session = unit["session"]
    sequence = int(unit["sequence"])
    sequence_key = f"{sequence:03d}"
    selected = unit["selected_rgb"]
    archive_index = int(selected["archive_index"])
    video_path = rgb_root / f"rgb_archive_{archive_index}" / selected["member"]
    sidecar_archive_index = int(selected["sidecar_archive_index"])
    timestamp_path = (
        rgb_root
        / f"rgb_archive_{sidecar_archive_index}"
        / selected["sidecar_member"]
    )
    sequence_hand_root = hand_root / session

    calibrations = read_gigahands_calibrations(sequence_hand_root / "optim_params.txt")
    matches = [item for item in calibrations if item.name == selected["camera"]]
    if len(matches) != 1:
        raise ValueError(f"expected one calibration for selected camera, got {len(matches)}")
    calibration = matches[0]
    timestamp_count = strict_line_count(timestamp_path)
    chosen_by_side = {}
    for side in ("left", "right"):
        chosen_path = (
            sequence_hand_root
            / "keypoints_3d"
            / sequence_key
            / f"chosen_frames_{side}.json"
        )
        try:
            chosen_frames = json.loads(chosen_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot parse chosen frame JSON: {chosen_path}") from exc
        if (
            not isinstance(chosen_frames, list)
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in chosen_frames
            )
            or chosen_frames != sorted(set(chosen_frames))
            or not chosen_frames
            or chosen_frames[0] < 0
        ):
            raise ValueError(f"invalid chosen frame indexes: {chosen_path}")
        chosen_by_side[side] = chosen_frames

    projected = {}
    visible = {}
    keypoint_row_counts = {}
    for side in ("left", "right"):
        points = read_keypoint_jsonl(
            sequence_hand_root / "keypoints_3d" / sequence_key / f"{side}.jsonl",
            coordinate_count=3,
        )
        keypoint_row_counts[side] = len(points)
        projected[side], visible[side] = project_hand_sequence(
            points, chosen_by_side[side], timestamp_count, calibration
        )
    if keypoint_row_counts["left"] != keypoint_row_counts["right"]:
        raise ValueError("left/right dense 3D keypoint prefix lengths differ")
    eligible_frames = (
        (visible["left"].sum(axis=1) >= MINIMUM_VISIBLE_JOINTS)
        | (visible["right"].sum(axis=1) >= MINIMUM_VISIBLE_JOINTS)
    )
    selected_frames = choose_quantile_frames(eligible_frames, HAND_SAMPLE_COUNT)
    selected_frame_set = set(selected_frames)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"cannot open exact source video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    decoded = 0
    visual_frames = []
    face_candidate_frame_count = 0
    face_candidate_detection_count = 0
    face_candidate_frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (calibration.height, calibration.width, 3):
                raise ValueError(f"decoded source frame geometry mismatch: {video_path}")
            if face_cascade is not None:
                face_frame, face_scale = resize_for_analysis(
                    frame, FACE_ANALYSIS_MAX_DIMENSION
                )
                gray = cv2.cvtColor(face_frame, cv2.COLOR_BGR2GRAY)
                face_boxes = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
                )
                if len(face_boxes):
                    face_candidate_frame_count += 1
                    face_candidate_detection_count += len(face_boxes)
                    if len(face_candidate_frames) < 100:
                        face_candidate_frames.append(
                            {
                                "frame": decoded,
                                "boxes_screening_pixels": [
                                    [int(value) for value in box] for box in face_boxes[:10]
                                ],
                                "screening_scale": face_scale,
                            }
                        )
            if decoded in selected_frame_set:
                valid_by_side = {
                    side: visible[side][decoded] for side in ("left", "right")
                }
                projected_by_side = {
                    side: projected[side][decoded] for side in ("left", "right")
                }
                matched, roi_records = detect_projected_hand_rois(
                    frame,
                    projected_by_side,
                    valid_by_side,
                    hand_detector,
                )
                visual_frames.append(
                    {
                        "frame": decoded,
                        "official_visible_sides": [
                            side for side in ("left", "right") if valid_by_side[side].any()
                        ],
                        "projected_roi_detections": roi_records,
                        "matches": {
                            side: (
                                None
                                if matched[side] is None
                                else asdict(matched[side])
                            )
                            for side in ("left", "right")
                        },
                    }
                )
            decoded += 1
    finally:
        capture.release()
    if decoded != timestamp_count:
        raise ValueError(
            f"full video decode count {decoded} != timestamp count {timestamp_count}"
        )
    if len(visual_frames) != len(selected_frames):
        raise ValueError("not every selected visual-evidence frame was decoded")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"source video has invalid FPS: {video_path}")

    return {
        "unit_id": unit["unit_id"],
        "session": session,
        "sequence": sequence,
        "selected_camera": selected["camera"],
        "selected_rgb_member": selected["member"],
        "selected_rgb_sha256": file_sha256(video_path),
        "selected_sidecar_member": selected["sidecar_member"],
        "selected_sidecar_sha256": file_sha256(timestamp_path),
        "object_tracks": unit["object_tracks"],
        "media": {
            "width": calibration.width,
            "height": calibration.height,
            "fps": fps,
            "decoded_frame_count": decoded,
        },
        "visual_alignment": {
            "temporal_axis": {
                "method": "dense-zero-based-keypoint-prefix-with-chosen-frame-mask",
                "rgb_frame_count": timestamp_count,
                "keypoint_row_count": keypoint_row_counts["left"],
                "chosen_frame_count": {
                    side: len(chosen_by_side[side]) for side in ("left", "right")
                },
            },
            "sampled_frames": list(selected_frames),
            "frame_records": visual_frames,
            "left": aggregate_hand_matches(visual_frames, "left"),
            "right": aggregate_hand_matches(visual_frames, "right"),
        },
        "privacy_face_screening": {
            "method": (
                "opencv-haar-frontalface-default-v1-all-frames"
                if face_cascade is not None
                else None
            ),
            "scope": "face-candidate-only-not-complete-privacy-disposition",
            "candidate_frame_count": face_candidate_frame_count,
            "candidate_detection_count": face_candidate_detection_count,
            "candidate_frames_first_100": face_candidate_frames,
            "disposition": (
                "not-run-alignment-only"
                if face_cascade is None
                else (
                    "candidate-requires-human-review"
                    if face_candidate_detection_count
                    else "no-automated-face-candidate"
                )
            ),
        },
        "status": "measured",
        "error": None,
    }


def run(args):
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("visual Gate requires the isolated MediaPipe builder venv") from exc

    plan = json.loads(args.materialization_plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite full visual audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    face_cascade = None
    if not args.skip_face_screening:
        face_cascade = cv2.CascadeClassifier(str(args.face_cascade))
        if face_cascade.empty():
            raise ValueError(f"cannot load OpenCV face cascade: {args.face_cascade}")
    started = time.time()
    records = []
    error_counts = {}
    shard_units = select_shard_units(
        plan["source_units"], args.shard_count, args.shard_index
    )
    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
    ) as hand_detector:
        for index, unit in enumerate(shard_units, 1):
            try:
                record = audit_unit(
                    unit,
                    args.rgb_root,
                    args.hand_root,
                    hand_detector,
                    face_cascade,
                )
            except Exception as exc:  # Every source receives a fail-closed ledger row.
                reason = f"{type(exc).__name__}: {exc}"
                error_counts[reason] = error_counts.get(reason, 0) + 1
                record = {
                    "unit_id": unit["unit_id"],
                    "session": unit["session"],
                    "sequence": unit["sequence"],
                    "selected_camera": unit["selected_rgb"]["camera"],
                    "selected_rgb_member": unit["selected_rgb"]["member"],
                    "status": "excluded",
                    "error": reason,
                }
            records.append(record)
            if index % args.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "units_processed": index,
                            "units_measured": sum(
                                item["status"] == "measured" for item in records
                            ),
                            "elapsed_seconds": round(time.time() - started, 3),
                        }
                    ),
                    flush=True,
                )

    report = {
        "schema": SCHEMA,
        "plan_digest": plan["plan_digest"],
        "materialization_plan": str(args.materialization_plan),
        "rgb_root": str(args.rgb_root),
        "hand_root": str(args.hand_root),
        "shard": {
            "count": args.shard_count,
            "index": args.shard_index,
            "selection": "zero-based-plan-source-unit-index-modulo-shard-count",
        },
        "runtime": {
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "mediapipe": mp.__version__,
        },
        "visual_alignment_sampling": {
            "method": "inclusive-quantiles-over-projected-visible-hand-frames",
            "frames_per_unit_maximum": HAND_SAMPLE_COUNT,
            "minimum_visible_projected_joints": MINIMUM_VISIBLE_JOINTS,
            "analysis_maximum_dimension": HAND_ANALYSIS_MAX_DIMENSION,
            "analysis_minimum_dimension": HAND_ANALYSIS_MIN_DIMENSION,
            "projected_roi_expansion": HAND_ROI_EXPANSION,
            "projected_roi_minimum_size_px": HAND_ROI_MINIMUM_SIZE_PX,
            "minimum_detection_confidence": MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
            "detector_handedness_used": False,
        },
        "face_screening": {
            "enabled": not args.skip_face_screening,
            "cascade_path": (
                str(args.face_cascade) if not args.skip_face_screening else None
            ),
            "cascade_sha256": (
                file_sha256(args.face_cascade)
                if not args.skip_face_screening
                else None
            ),
            "analysis_maximum_dimension": FACE_ANALYSIS_MAX_DIMENSION,
        },
        "thresholds_frozen": False,
        "privacy_human_disposition_complete": False,
        "text_screening_complete": False,
        "plan_source_unit_count": len(plan["source_units"]),
        "source_unit_count": len(records),
        "measured_unit_count": sum(item["status"] == "measured" for item in records),
        "excluded_unit_count": sum(item["status"] == "excluded" for item in records),
        "error_counts": dict(sorted(error_counts.items())),
        "records": records,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    report["report_digest"] = digest(report)
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(
        json.dumps({key: value for key, value in report.items() if key != "records"}),
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-plan", type=Path, required=True)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--hand-root", type=Path, required=True)
    parser.add_argument(
        "--face-cascade",
        type=Path,
        default=Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--skip-face-screening", action="store_true")
    args = parser.parse_args()
    if args.progress_every <= 0:
        parser.error("--progress-every must be positive")
    if args.shard_count <= 0:
        parser.error("--shard-count must be positive")
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        parser.error("--shard-index must lie inside --shard-count")
    return args


if __name__ == "__main__":
    run(parse_args())
