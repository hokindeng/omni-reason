"""Task 544 normalization, media validation, and motion diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import config as defaults


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({' '.join(command[:4])} ...): {completed.stderr[-1200:]}"
        )
    return completed


def assert_toolchain() -> str:
    first_line = _run(["ffmpeg", "-version"]).stdout.splitlines()[0]
    match = re.match(r"ffmpeg version ([^ ]+)", first_line)
    observed_version = match.group(1) if match else ""
    release_branch_build = re.fullmatch(
        r"n9\.0\.1-[0-9]+-g[0-9a-f]+-[0-9]{8}", observed_version
    )
    if not match or (
        observed_version != defaults.FFMPEG_VERSION and release_branch_build is None
    ):
        observed = observed_version or first_line
        raise RuntimeError(
            f"Task 544 requires FFmpeg {defaults.FFMPEG_VERSION}; found {observed}"
        )
    encoders = _run(["ffmpeg", "-hide_banner", "-encoders"]).stdout
    if "libx264" not in encoders:
        raise RuntimeError("Task 544 requires an FFmpeg build with libx264")
    return first_line


def _fraction(value: str) -> float:
    if not value or value == "0/0":
        return 0.0
    return float(Fraction(value))


def probe(path: Path, *, count_frames: bool = True) -> dict:
    command = ["ffprobe", "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    command.extend(
        [
            "-show_entries",
            (
                "stream=index,codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,"
                "nb_frames,nb_read_frames,duration,start_time:format=duration"
            ),
            "-of",
            "json",
        ]
    )
    command.append(str(path))
    payload = json.loads(_run(command).stdout)
    streams = payload.get("streams", [])
    video_streams = [
        stream for stream in streams if stream.get("codec_type") == "video"
    ]
    audio_streams = [
        stream for stream in streams if stream.get("codec_type") == "audio"
    ]
    if len(video_streams) != 1:
        raise ValueError(f"Expected exactly one video stream: {path}")
    stream = video_streams[0]
    duration_text = stream.get("duration") or payload.get("format", {}).get("duration")
    if not duration_text or Decimal(duration_text) <= 0:
        raise ValueError(f"Missing positive decoded duration: {path}")
    frame_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not frame_text or not str(frame_text).isdigit() or int(frame_text) <= 0:
        raise ValueError(f"Missing positive decoded frame count: {path}")
    return {
        "codec": stream.get("codec_name", ""),
        "pixel_format": stream.get("pix_fmt", ""),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": _fraction(stream.get("avg_frame_rate", "0/0")),
        "num_frames": int(frame_text),
        "duration_decimal": Decimal(duration_text),
        "duration": float(duration_text),
        "audio_streams": len(audio_streams),
        "stream_count": len(streams),
    }


def validate_native_pair(input_path: Path, target_path: Path) -> tuple[dict, dict]:
    input_media, target_media = probe(input_path), probe(target_path)
    for path, media in ((input_path, input_media), (target_path, target_media)):
        if media["width"] <= 0 or media["height"] <= 0:
            raise ValueError(f"Task 544 source geometry must be positive: {path}")
        if media["stream_count"] != 1 + media["audio_streams"]:
            raise ValueError(
                f"Task 544 source must contain one video plus optional audio only: {path}"
            )
        _decode_check(path)
    if (input_media["width"], input_media["height"]) != (
        target_media["width"],
        target_media["height"],
    ):
        raise ValueError("Task 544 source pair geometry does not match")
    return input_media, target_media


def extract_window(
    source: Path,
    output: Path,
    start_frame: int,
    *,
    normalize_before_windowing: bool,
) -> dict:
    """Encode one exact 81-frame window without crop, resize, warp, or audio."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    if normalize_before_windowing:
        filters.append(f"fps=fps={defaults.FPS}:round=near:start_time=0")
    filters.extend(
        (
            f"trim=start_frame={start_frame}:end_frame={start_frame + defaults.WINDOW_FRAMES}",
            f"setpts=N/({defaults.FPS}*TB)",
        )
    )
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        ",".join(filters),
        "-frames:v",
        str(defaults.WINDOW_FRAMES),
        "-r",
        str(defaults.FPS),
        "-fps_mode",
        "cfr",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-crf",
        str(defaults.CRF),
        "-preset",
        defaults.PRESET,
        "-pix_fmt",
        defaults.PIXEL_FORMAT,
        "-movflags",
        "+faststart",
        str(output),
    ]
    _run(command)
    return validate_normalized_video(output, defaults.WINDOW_FRAMES)


def _decode_check(path: Path) -> None:
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ]
    )


def _timestamps(path: Path) -> list[float]:
    output = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(path),
        ]
    ).stdout
    timestamps = []
    for line in output.splitlines():
        value = line.strip().split(",", 1)[0]
        if value:
            timestamps.append(float(value))
    return timestamps


def validate_normalized_video(
    path: Path, expected_frames: int
) -> dict[str, int | float]:
    media = probe(path)
    if (
        media["codec"] != defaults.CODEC
        or media["pixel_format"] != defaults.PIXEL_FORMAT
    ):
        raise ValueError(
            f"Normalized video must be {defaults.CODEC}/{defaults.PIXEL_FORMAT}: {path}"
        )
    if media["width"] <= 0 or media["height"] <= 0:
        raise ValueError(f"Normalized video geometry must be positive: {path}")
    if abs(media["fps"] - defaults.FPS) > 0.001:
        raise ValueError(f"Normalized video must be exactly {defaults.FPS} FPS: {path}")
    if media["num_frames"] != expected_frames:
        raise ValueError(
            f"Normalized video frame count {media['num_frames']} != {expected_frames}: {path}"
        )
    if media["audio_streams"] != 0 or media["stream_count"] != 1:
        raise ValueError(
            f"Normalized video must contain one video stream and no audio: {path}"
        )
    timestamps = _timestamps(path)
    if len(timestamps) != expected_frames:
        raise ValueError(f"Decoded timestamp count does not match frames: {path}")
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError(f"Video timestamps are not strictly increasing: {path}")
    expected_duration = expected_frames / defaults.FPS
    if abs(media["duration"] - expected_duration) > (1 / defaults.FPS + 0.001):
        raise ValueError(
            f"Normalized duration does not match the common timeline: {path}"
        )
    _decode_check(path)
    return {
        "width": media["width"],
        "height": media["height"],
        "fps": float(defaults.FPS),
        "num_frames": media["num_frames"],
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sampled_frames(path: Path, count: int = 12) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video for visual diagnostics: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total - 1, 0), min(count, total), dtype=int)
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            raise ValueError(f"Cannot decode sampled frame {index}: {path}")
        frames.append(frame)
    capture.release()
    return frames


def _sampled_window_frames(
    path: Path,
    start_frame: int,
    *,
    window_frames: int = defaults.WINDOW_FRAMES,
    count: int = defaults.BIT_FOV_SAMPLE_FRAMES,
) -> list[np.ndarray]:
    """Decode deterministic absolute frames from one native BIT window."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open BIT video for FOV diagnostics: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = start_frame + window_frames
    if start_frame < 0 or end_frame > total:
        capture.release()
        raise ValueError(
            f"BIT FOV window [{start_frame}, {end_frame}) exceeds {total} frames: {path}"
        )
    indices = np.linspace(start_frame, end_frame - 1, count).round().astype(int)
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            raise ValueError(f"Cannot decode BIT FOV frame {index}: {path}")
        frames.append(frame)
    capture.release()
    return frames


def _target_footprint_diagnostic(
    input_frame: np.ndarray, target_frame: np.ndarray
) -> dict:
    """Estimate Target area outside the homography-projected Input footprint."""
    if input_frame.shape[:2] != target_frame.shape[:2]:
        return {"status": "GEOMETRY_MISMATCH"}
    height, width = target_frame.shape[:2]
    detector = cv2.ORB_create(nfeatures=2400, fastThreshold=10)
    input_points, input_descriptors = detector.detectAndCompute(
        cv2.cvtColor(input_frame, cv2.COLOR_BGR2GRAY), None
    )
    target_points, target_descriptors = detector.detectAndCompute(
        cv2.cvtColor(target_frame, cv2.COLOR_BGR2GRAY), None
    )
    if input_descriptors is None or target_descriptors is None:
        return {"status": "NO_DESCRIPTORS"}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        input_descriptors, target_descriptors, k=2
    )
    matches = [
        first
        for pair in pairs
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.75 * second.distance
    ]
    if len(matches) < 8:
        return {"status": "INSUFFICIENT_MATCHES", "matches": len(matches)}
    source = np.float32([input_points[item.queryIdx].pt for item in matches])
    target = np.float32([target_points[item.trainIdx].pt for item in matches])
    transform, mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if transform is None or mask is None:
        return {"status": "NO_HOMOGRAPHY", "matches": len(matches)}
    corners = np.float32([[[0, 0], [width, 0], [width, height], [0, height]]])
    projected = cv2.perspectiveTransform(corners, transform)[0]
    hull = cv2.convexHull(projected.astype(np.float32))
    target_rectangle = np.float32(
        [[0, 0], [width, 0], [width, height], [0, height]]
    )
    intersection, _ = cv2.intersectConvexConvex(hull, target_rectangle)
    covered = min(1.0, max(0.0, float(intersection) / (width * height)))
    inliers = int(mask.sum())
    return {
        "status": "PASS",
        "target_covered_fraction": round(covered, 9),
        "target_uncovered_fraction": round(1.0 - covered, 9),
        "matches": len(matches),
        "inliers": inliers,
        "inlier_ratio": round(inliers / len(matches), 9),
    }


def bit_window_fov_diagnostics(
    input_path: Path, target_path: Path, start_frame: int
) -> dict:
    """Return the reproducible BIT window FOV decision used by the census."""
    input_frames = _sampled_window_frames(input_path, start_frame)
    target_frames = _sampled_window_frames(target_path, start_frame)
    frame_results = [
        _target_footprint_diagnostic(input_frame, target_frame)
        for input_frame, target_frame in zip(input_frames, target_frames)
    ]
    valid = [
        row["target_uncovered_fraction"]
        for row in frame_results
        if row["status"] == "PASS"
    ]
    if len(valid) < defaults.BIT_FOV_MIN_VALID_FRAMES:
        raise ValueError(
            "BIT FOV diagnostic is indeterminate: "
            f"{len(valid)}/{defaults.BIT_FOV_SAMPLE_FRAMES} valid sampled frames for "
            f"{input_path} [{start_frame}, {start_frame + defaults.WINDOW_FRAMES})"
        )
    median_uncovered = round(float(np.median(valid)), 9)
    maximum_uncovered = round(float(np.max(valid)), 9)
    return {
        "sampled_frames": defaults.BIT_FOV_SAMPLE_FRAMES,
        "valid_sampled_frames": len(valid),
        "median_target_uncovered_fraction": median_uncovered,
        "maximum_target_uncovered_fraction": maximum_uncovered,
        "threshold": defaults.BIT_TARGET_UNCOVERED_MEDIAN_MAX,
        "decision": (
            "EXCLUDE"
            if median_uncovered >= defaults.BIT_TARGET_UNCOVERED_MEDIAN_MAX
            else "PASS"
        ),
    }


def visual_diagnostics(path: Path) -> dict:
    frames = _sampled_frames(path)
    means = [float(frame.mean()) for frame in frames]
    deviations = [float(frame.std()) for frame in frames]
    hashes = {hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames}
    if max(means, default=0.0) < 2.0 and max(deviations, default=0.0) < 2.0:
        raise ValueError(f"Video appears all-black: {path}")
    if len(frames) > 1 and len(hashes) == 1:
        raise ValueError(f"Video appears frozen: {path}")
    return {
        "sampled_frames": len(frames),
        "luma_mean_min": round(min(means), 6),
        "luma_mean_max": round(max(means), 6),
        "unique_sampled_frames": len(hashes),
    }


def _feature_correspondence(
    input_frame: np.ndarray, target_frame: np.ndarray
) -> tuple[int, float]:
    size = (640, 360)
    input_gray = cv2.cvtColor(
        cv2.resize(input_frame, size, interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    target_gray = cv2.cvtColor(
        cv2.resize(target_frame, size, interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    detector = cv2.ORB_create(nfeatures=1200, fastThreshold=10)
    input_points, input_descriptors = detector.detectAndCompute(input_gray, None)
    target_points, target_descriptors = detector.detectAndCompute(target_gray, None)
    if input_descriptors is None or target_descriptors is None:
        return 0, 0.0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        input_descriptors, target_descriptors, k=2
    )
    matches = [
        first
        for pair in pairs
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.75 * second.distance
    ]
    if len(matches) < 4:
        return 0, 0.0
    source = np.float32([input_points[item.queryIdx].pt for item in matches])
    target = np.float32([target_points[item.trainIdx].pt for item in matches])
    _, mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if mask is None:
        return 0, 0.0
    inliers = int(mask.sum())
    return inliers, inliers / len(matches)


def alignment_diagnostics(input_path: Path, target_path: Path) -> dict:
    input_frames = _sampled_frames(input_path, count=9)
    target_frames = _sampled_frames(target_path, count=9)
    correlations = []
    differences = []
    correspondence_inliers = []
    correspondence_ratios = []
    for input_frame, target_frame in zip(input_frames, target_frames):
        input_hsv = cv2.cvtColor(input_frame, cv2.COLOR_BGR2HSV)
        target_hsv = cv2.cvtColor(target_frame, cv2.COLOR_BGR2HSV)
        input_hist = cv2.calcHist([input_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        target_hist = cv2.calcHist(
            [target_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256]
        )
        cv2.normalize(input_hist, input_hist)
        cv2.normalize(target_hist, target_hist)
        correlations.append(
            float(cv2.compareHist(input_hist, target_hist, cv2.HISTCMP_CORREL))
        )
        differences.append(float(cv2.absdiff(input_frame, target_frame).mean()))
        inliers, inlier_ratio = _feature_correspondence(input_frame, target_frame)
        correspondence_inliers.append(inliers)
        correspondence_ratios.append(inlier_ratio)
    median_correlation = float(np.median(correlations))
    median_difference = float(np.median(differences))
    median_inliers = int(np.median(correspondence_inliers))
    median_inlier_ratio = float(np.median(correspondence_ratios))
    if median_inliers < defaults.ALIGNMENT_MEDIAN_ORB_INLIERS_MIN:
        raise ValueError(
            "Input and target fail conservative same-scene feature correspondence"
        )
    if median_difference < 0.05:
        raise ValueError("Input and target appear perceptually identical")
    return {
        "sampled_pairs": len(correlations),
        "median_hs_histogram_correlation": round(median_correlation, 6),
        "median_mean_absolute_difference": round(median_difference, 6),
        "median_orb_homography_inliers": median_inliers,
        "minimum_median_orb_homography_inliers": (
            defaults.ALIGNMENT_MEDIAN_ORB_INLIERS_MIN
        ),
        "median_orb_homography_inlier_ratio": round(median_inlier_ratio, 6),
    }


def motion_diagnostics(path: Path, max_frames: int = 150) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video for motion diagnostics: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, math.ceil(total / max_frames))
    translations = []
    previous = None
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride:
            index += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        if previous is not None:
            points = cv2.goodFeaturesToTrack(previous, 300, 0.01, 5)
            if points is not None and len(points) >= 8:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(
                    previous, gray, points, None
                )
                if moved is not None and status is not None:
                    keep = status.reshape(-1).astype(bool)
                    before, after = points[keep], moved[keep]
                    if len(before) >= 8:
                        transform, inliers = cv2.estimateAffinePartial2D(
                            before,
                            after,
                            method=cv2.RANSAC,
                            ransacReprojThreshold=2.0,
                        )
                        if (
                            transform is not None
                            and inliers is not None
                            and int(inliers.sum()) >= 6
                        ):
                            translations.append(
                                [float(transform[0, 2]), float(transform[1, 2])]
                            )
        previous = gray
        index += 1
    capture.release()
    if len(translations) < 4:
        raise ValueError(f"Insufficient global-motion trajectory estimates: {path}")
    motion = np.asarray(translations, dtype=np.float64)
    magnitudes = np.linalg.norm(motion, axis=1)
    high_frequency = np.diff(motion, axis=0)
    energy = float(np.sqrt(np.mean(np.sum(high_frequency**2, axis=1))))
    return {
        "trajectory_steps": len(translations),
        "sampling_stride_frames": stride,
        "median_translation_pixels_at_320x180": round(float(np.median(magnitudes)), 6),
        "high_frequency_translation_energy": round(energy, 6),
    }


def validate_normalized_pair(
    input_path: Path, target_path: Path, frame_count: int
) -> dict:
    input_media = validate_normalized_video(input_path, frame_count)
    target_media = validate_normalized_video(target_path, frame_count)
    if input_media != target_media:
        raise ValueError(
            "Task 544 input and target must have equal normalized media properties"
        )
    if sha256(input_path) == sha256(target_path):
        raise ValueError("Task 544 input and target must not be byte-identical")
    return {
        "input_visual": visual_diagnostics(input_path),
        "target_visual": visual_diagnostics(target_path),
        "alignment": alignment_diagnostics(input_path, target_path),
        "input_motion": motion_diagnostics(input_path),
        "target_motion": motion_diagnostics(target_path),
    }


def retained_area(path: Path) -> dict:
    """Apply the approved conservative luma-intersection rule to one full window."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(
            f"Cannot open MotionStab window for retained-area audit: {path}"
        )
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    left, top, right, bottom = 0, 0, width, height
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        nonblack = gray > 8
        columns = np.flatnonzero(nonblack.mean(axis=0) > 0.05)
        rows = np.flatnonzero(nonblack.mean(axis=1) > 0.05)
        if not len(columns) or not len(rows):
            capture.release()
            raise ValueError(
                f"MotionStab window contains a blank retained-area frame: {path}"
            )
        left = max(left, int(columns[0]))
        right = min(right, int(columns[-1]) + 1)
        top = max(top, int(rows[0]))
        bottom = min(bottom, int(rows[-1]) + 1)
        frames += 1
    capture.release()
    if frames != defaults.WINDOW_FRAMES:
        raise ValueError(f"MotionStab retained-area audit decoded {frames} frames")
    fraction = max(0, right - left) * max(0, bottom - top) / (width * height)
    if fraction < defaults.MOTIONSTAB_RETAINED_AREA_MIN:
        raise ValueError(
            f"MotionStab retained area {fraction:.8f} is below "
            f"{defaults.MOTIONSTAB_RETAINED_AREA_MIN:.2f}"
        )
    return {
        "retained_area_fraction": round(fraction, 9),
        "retained_crop": [left, top, right, bottom],
        "threshold": defaults.MOTIONSTAB_RETAINED_AREA_MIN,
        "threshold_luma": 8,
        "row_column_nonblack_fraction": 0.05,
    }
