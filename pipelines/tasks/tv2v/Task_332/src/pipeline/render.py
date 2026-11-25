"""Deterministically split each official video at a 1:2 Input:Target ratio."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2

from . import config


def _source_properties(source: Path) -> tuple[int, int, float, int]:
    capture = cv2.VideoCapture(str(source))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    if (
        (width, height) != (config.WIDTH, config.HEIGHT)
        or abs(fps - config.FPS) > 1e-9
    ):
        raise ValueError("source media geometry differs from the frozen contract")
    if frame_count < 2:
        raise ValueError("source is too short for an observed prefix and future")
    return width, height, fps, frame_count


def decoded_bgr_sha256(source: Path) -> str:
    """Hash every decoded BGR frame and reject incomplete decoder reads."""

    _, _, _, expected_frame_count = _source_properties(source)
    capture = cv2.VideoCapture(str(source))
    hasher = hashlib.sha256()
    observed_frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            hasher.update(frame.tobytes())
            observed_frame_count += 1
    finally:
        capture.release()
    if observed_frame_count != expected_frame_count:
        raise ValueError("decoder did not return the complete source timeline")
    return hasher.hexdigest()


def one_to_two_partition(source: Path) -> dict[str, Any]:
    """Return the same frame-count 1:2 rule for every source video."""

    _, _, _, frame_count = _source_properties(source)
    split_frame = frame_count // 3
    if not 1 <= split_frame < frame_count:
        raise ValueError("1:2 split is outside the decoded source timeline")
    return {
        "purpose": "input_target_split_boundary",
        "policy_version": config.RATIO_POLICY_VERSION,
        "method": "floor_decoded_source_frame_count_div_3_v1",
        "frame_index": split_frame,
        "requested_input_target_ratio": "1:2",
        "integer_remainder_assignment": "target",
        "applies_to_every_candidate": True,
        "collision_or_motion_detection_used": False,
        "can_filter_rows": False,
        "can_relabel_official_values": False,
        "controls_target_start_frame": True,
        "can_change_target_bytes": True,
        "input_prefix_frame_indices_inclusive": [0, split_frame - 1],
        "input_frame_count": split_frame,
        "target_suffix_frame_indices_inclusive": [split_frame, frame_count - 1],
        "target_frame_count": frame_count - split_frame,
        "decoded_source_frame_count": frame_count,
        "partition_has_overlap": False,
        "partition_has_gap": False,
    }


def open_writer(path: Path, *, width: int, height: int, fps: float):
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=[
            "-crf",
            "18",
            "-preset",
            "medium",
            "-threads",
            "1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    return writer


def render_prediction_pair(
    source: Path,
    input_path: Path,
    target_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write the first third to Input and the remaining two thirds to Target."""

    partition = one_to_two_partition(source)
    capture = cv2.VideoCapture(str(source))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if (
        (width, height) != (config.WIDTH, config.HEIGHT)
        or abs(fps - config.FPS) > 1e-9
    ):
        capture.release()
        raise ValueError("source media geometry differs from the frozen contract")
    input_writer = open_writer(input_path, width=width, height=height, fps=fps)
    target_writer = open_writer(target_path, width=width, height=height, fps=fps)
    frame_count = 0
    split_frame = int(partition["frame_index"])
    source_decoded_hasher = hashlib.sha256()
    input_source_decoded_hasher = hashlib.sha256()
    target_source_decoded_hasher = hashlib.sha256()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_bytes = frame.tobytes()
            source_decoded_hasher.update(frame_bytes)
            if frame_count < split_frame:
                input_source_decoded_hasher.update(frame_bytes)
                input_writer.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            else:
                target_source_decoded_hasher.update(frame_bytes)
                target_writer.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_count += 1
    finally:
        capture.release()
        input_writer.close()
        target_writer.close()
    if frame_count != int(partition["decoded_source_frame_count"]):
        raise ValueError("decoded source frame count differs from container metadata")
    partition["source_decoded_bgr_sha256"] = source_decoded_hasher.hexdigest()
    partition["input_source_decoded_bgr_sha256"] = (
        input_source_decoded_hasher.hexdigest()
    )
    partition["target_source_decoded_bgr_sha256"] = (
        target_source_decoded_hasher.hexdigest()
    )
    return (
        {
            "input": {
                "width": width,
                "height": height,
                "fps": fps,
                "num_frames": split_frame,
            },
            "target": {
                "width": width,
                "height": height,
                "fps": fps,
                "num_frames": frame_count - split_frame,
            },
        },
        partition,
    )
