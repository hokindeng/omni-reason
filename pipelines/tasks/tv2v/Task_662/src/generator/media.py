"""FFmpeg helpers and complete frame-oracle validation for Task_662."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import config
from .contract import sha256_bytes
from .physics import scene_state, validate_candidate_physics
from .render import render_frame_bytes, responder_swept_bbox


MAX_EXPECTED_FRAME_MAE = 7.0


def require_executable(name_or_path: str) -> str:
    path = shutil.which(name_or_path)
    if path is not None:
        return path
    candidate = Path(name_or_path)
    if candidate.is_file():
        return str(candidate.resolve())
    raise ValueError(f"required executable is unavailable: {name_or_path}")


def _parse_rate(value: str) -> float:
    fraction = Fraction(value)
    if fraction.denominator == 0:
        raise ValueError(f"invalid video frame rate: {value}")
    return float(fraction)


def probe_video(path: str | Path, *, ffprobe: str) -> OrderedDict[str, Any]:
    result = subprocess.run(
        [
            require_executable(ffprobe),
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    videos = [item for item in streams if item.get("codec_type") == "video"]
    audios = [item for item in streams if item.get("codec_type") == "audio"]
    if len(videos) != 1 or audios:
        raise ValueError("media must contain exactly one video stream and no audio")
    stream = videos[0]
    if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
        raise ValueError("canonical Task_662 media must use H.264 yuv420p")
    frames_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frames_text in (None, "N/A"):
        raise ValueError("ffprobe did not report a decoded frame count")
    rate = _parse_rate(stream.get("avg_frame_rate", "0/1"))
    return OrderedDict(
        [
            ("file", Path(path).name),
            ("width", int(stream["width"])),
            ("height", int(stream["height"])),
            ("fps", int(rate) if rate.is_integer() else rate),
            ("num_frames", int(frames_text)),
        ]
    )


def assert_video_contract(
    path: str | Path,
    *,
    role: str,
    profile_name: str,
    ffprobe: str,
) -> OrderedDict[str, Any]:
    profile = config.render_profile(profile_name)
    observed = probe_video(path, ffprobe=ffprobe)
    expected = OrderedDict(
        [
            ("file", f"{role}_video.mp4"),
            ("width", int(profile["width"])),
            ("height", int(profile["height"])),
            ("fps", int(profile["fps"])),
            ("num_frames", int(profile["frames"])),
        ]
    )
    if observed != expected:
        raise ValueError(f"{role} media differs from contract: {observed}")
    return expected


def decoded_rgb(path: str | Path, *, ffmpeg: str) -> bytes:
    result = subprocess.run(
        [
            require_executable(ffmpeg),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    if not result.stdout:
        raise ValueError("video decoded to zero RGB bytes")
    return result.stdout


def validate_rendered_video(
    path: str | Path,
    *,
    candidate_index: int,
    role: str,
    profile_name: str,
    ffmpeg: str,
) -> tuple[dict[str, Any], bytes]:
    profile = config.render_profile(profile_name)
    width = int(profile["width"])
    height = int(profile["height"])
    frames = int(profile["frames"])
    frame_bytes = width * height * 3
    observed = decoded_rgb(path, ffmpeg=ffmpeg)
    if len(observed) != frame_bytes * frames:
        raise ValueError("decoded RGB byte count differs from the media contract")
    maximum_mae = 0.0
    total_absolute_error = 0
    oracle_digest_parts: list[str] = []
    for frame_index in range(frames):
        expected = render_frame_bytes(
            candidate_index,
            role,  # type: ignore[arg-type]
            frame_index,
            profile_name,
        )
        start = frame_index * frame_bytes
        actual = observed[start : start + frame_bytes]
        absolute_error = sum(abs(left - right) for left, right in zip(actual, expected))
        frame_mae = absolute_error / frame_bytes
        maximum_mae = max(maximum_mae, frame_mae)
        total_absolute_error += absolute_error
        oracle_digest_parts.append(sha256_bytes(expected))
    if maximum_mae > MAX_EXPECTED_FRAME_MAE:
        raise ValueError(
            f"{role} decoded frame exceeds authoritative render tolerance: "
            f"MAE={maximum_mae:.6f}"
        )
    return (
        {
            "decoded_frames_checked": frames,
            "maximum_frame_mae": round(maximum_mae, 6),
            "mean_byte_mae": round(total_absolute_error / len(observed), 6),
            "maximum_allowed_frame_mae": MAX_EXPECTED_FRAME_MAE,
            "raw_frame_sequence_sha256": sha256_bytes(
                "".join(oracle_digest_parts).encode("ascii")
            ),
            "status": "PASS",
        },
        observed,
    )


def _raw_pair_invariants(
    candidate_index: int, profile_name: str
) -> dict[str, Any]:
    validate_candidate_physics(candidate_index, profile_name)
    candidate = config.candidate_mapping(candidate_index)
    profile = config.render_profile(profile_name)
    width = int(profile["width"])
    height = int(profile["height"])
    frames = int(profile["frames"])
    bbox = responder_swept_bbox(candidate_index, profile_name)
    changed_frames: list[int] = []
    outside_changed_pixels = 0
    first_equal_through = min(
        candidate.input_response_frame, candidate.target_response_frame
    )
    for frame_index in range(frames):
        input_frame = render_frame_bytes(
            candidate_index, "input", frame_index, profile_name
        )
        target_frame = render_frame_bytes(
            candidate_index, "target", frame_index, profile_name
        )
        if input_frame != target_frame:
            changed_frames.append(frame_index)
        if frame_index <= first_equal_through and input_frame != target_frame:
            raise ValueError("Input and Target differ before either response begins")
        for pixel_index in range(width * height):
            start = pixel_index * 3
            if input_frame[start : start + 3] == target_frame[start : start + 3]:
                continue
            x = pixel_index % width
            y = pixel_index // width
            if not (bbox[0] <= x < bbox[2] and bbox[1] <= y < bbox[3]):
                outside_changed_pixels += 1
    if not changed_frames:
        raise ValueError("Input and Target must differ during the response window")
    if changed_frames[-1] >= frames - 2:
        raise ValueError("Input and Target must converge before the final frames")
    if outside_changed_pixels != 0:
        raise ValueError("raw Input/Target changes escaped the responder swept region")
    return {
        "first_changed_frame": changed_frames[0],
        "last_changed_frame": changed_frames[-1],
        "changed_frame_count": len(changed_frames),
        "unchanged_through_frame": first_equal_through,
        "final_frames_equal": True,
        "responder_swept_bbox_xyxy": list(bbox),
        "changed_pixels_outside_responder_swept_bbox": outside_changed_pixels,
        "status": "PASS",
    }


def compare_timing_pair(
    input_path: str | Path,
    target_path: str | Path,
    *,
    candidate_index: int,
    profile_name: str,
    ffmpeg: str,
) -> dict[str, Any]:
    raw_invariants = _raw_pair_invariants(candidate_index, profile_name)
    input_oracle, input_decoded = validate_rendered_video(
        input_path,
        candidate_index=candidate_index,
        role="input",
        profile_name=profile_name,
        ffmpeg=ffmpeg,
    )
    target_oracle, target_decoded = validate_rendered_video(
        target_path,
        candidate_index=candidate_index,
        role="target",
        profile_name=profile_name,
        ffmpeg=ffmpeg,
    )
    profile = config.render_profile(profile_name)
    frame_bytes = int(profile["width"]) * int(profile["height"]) * 3
    frames = int(profile["frames"])
    if input_decoded[:frame_bytes] != target_decoded[:frame_bytes]:
        raise ValueError("decoded Input and Target must share the exact initial frame")
    if input_decoded[-frame_bytes:] != target_decoded[-frame_bytes:]:
        raise ValueError("decoded Input and Target must share the exact final frame")
    differing_decoded_frames = sum(
        input_decoded[index * frame_bytes : (index + 1) * frame_bytes]
        != target_decoded[index * frame_bytes : (index + 1) * frame_bytes]
        for index in range(frames)
    )
    if differing_decoded_frames == 0:
        raise ValueError("decoded Input and Target are unexpectedly identical")
    candidate = config.candidate_mapping(candidate_index)
    target_after_contact = scene_state(
        candidate_index,
        role="target",
        frame_index=candidate.contact_frame + 1,
        profile_name=profile_name,
    )
    input_after_contact = scene_state(
        candidate_index,
        role="input",
        frame_index=candidate.contact_frame + 1,
        profile_name=profile_name,
    )
    return {
        "defect": candidate.defect,
        "contact_frame": candidate.contact_frame,
        "input_response_frame": candidate.input_response_frame,
        "target_response_frame": candidate.target_response_frame,
        "timing_shift_frames": candidate.timing_shift_frames,
        "target_progress_one_frame_after_contact": round(
            target_after_contact.response_progress, 9
        ),
        "input_progress_one_frame_after_contact": round(
            input_after_contact.response_progress, 9
        ),
        "differing_decoded_frames": differing_decoded_frames,
        "raw_pair_invariants": raw_invariants,
        "authoritative_frame_oracle": {
            "input": input_oracle,
            "target": target_oracle,
        },
        "status": "PASS",
    }
