"""Official-timing RGB reconstruction, mask rendering, and lossless encoding."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
from typing import Any
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    ENCODER_CODEC,
    ENCODER_PIXEL_FORMAT,
    ENCODER_PRESET,
    ENCODER_QUANTIZER,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LEFT_RGB,
    MASK_ALPHA_DENOMINATOR,
    MASK_ALPHA_NUMERATOR,
    OBJECT_RGB,
    RIGHT_RGB,
)
from .contact import HandState, derive_frame_masks, frame_number


def nominal_fps(video_id: str) -> int:
    return 60 if len(video_id.rsplit("_", 1)[1]) == 2 else 50


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True, capture_output=True)


def _sparse_anchor(archive: zipfile.ZipFile, video_id: str, number: int) -> np.ndarray:
    name = f"{video_id}_frame_{number:010d}.jpg"
    matches = [item for item in archive.namelist() if Path(item).name == name]
    if len(matches) != 1:
        raise ValueError(f"expected one sparse RGB anchor {name}, found {len(matches)}")
    encoded = np.frombuffer(archive.read(matches[0]), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unreadable sparse RGB anchor: {name}")
    return cv2.resize(image, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_LINEAR)


def extract_window(
    video: Path,
    sparse_rgb: Path,
    video_id: str,
    start_frame: int,
    end_frame: int,
    output: Path,
) -> list[Path]:
    if start_frame <= 0 or end_frame < start_frame:
        raise ValueError("invalid VISOR frame interval")
    output.mkdir(parents=True, exist_ok=False)
    fps = nominal_fps(video_id)
    frame_count = end_frame - start_frame + 1
    start_seconds = (start_frame - 1) / fps
    pattern = output / "frame_%06d.png"
    _run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{start_seconds:.12f}",
            "-i",
            str(video),
            "-vf",
            f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=bilinear",
            "-frames:v",
            str(frame_count),
            "-start_number",
            "0",
            str(pattern),
        ]
    )
    frames = sorted(output.glob("frame_*.png"))
    if len(frames) != frame_count:
        raise ValueError(f"RGB extraction yielded {len(frames)} frames, expected {frame_count}")
    with zipfile.ZipFile(sparse_rgb) as archive:
        anchors = {
            0: _sparse_anchor(archive, video_id, start_frame),
            frame_count - 1: _sparse_anchor(archive, video_id, end_frame),
        }
    for index, image in anchors.items():
        if not cv2.imwrite(str(frames[index]), image):
            raise RuntimeError(f"failed to write sparse anchor {index}")
    return frames


def _overlay(image: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int]) -> None:
    selected = mask.astype(bool)
    if not np.any(selected):
        return
    alpha = MASK_ALPHA_NUMERATOR
    denominator = MASK_ALPHA_DENOMINATOR
    source = image[selected].astype(np.uint16)
    bgr = np.asarray(tuple(reversed(rgb)), dtype=np.uint16)
    image[selected] = (
        (source * (denominator - alpha) + bgr * alpha + denominator // 2) // denominator
    ).astype(np.uint8)


def render_frames(
    rgb_frames: list[Path],
    dense: dict[str, Any],
    interpolation_id: str,
    start_frame: int,
    left_state: HandState,
    right_state: HandState,
    target_directory: Path,
) -> tuple[list[Path], list[np.ndarray], dict[str, int]]:
    target_directory.mkdir(parents=True, exist_ok=False)
    by_number = {
        frame_number(item["image"]["name"]): item
        for item in dense["video_annotations"]
        if item["image"]["interpolation"] == interpolation_id
    }
    target_paths: list[Path] = []
    union_masks: list[np.ndarray] = []
    pixels = {"object": 0, "left_hand": 0, "right_hand": 0}
    for offset, source_path in enumerate(rgb_frames):
        number = start_frame + offset
        if number not in by_number:
            raise ValueError(f"missing dense frame {interpolation_id}/{number}")
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
            raise ValueError(f"invalid extracted RGB frame: {source_path}")
        masks = derive_frame_masks(by_number[number]["annotations"], left_state, right_state)
        for name in pixels:
            pixels[name] += int(np.count_nonzero(masks[name]))
        union = masks["object"] | masks["left_hand"] | masks["right_hand"]
        _overlay(image, masks["object"], OBJECT_RGB)
        _overlay(image, masks["left_hand"], LEFT_RGB)
        _overlay(image, masks["right_hand"], RIGHT_RGB)
        target = target_directory / f"frame_{offset:06d}.png"
        if not cv2.imwrite(str(target), image):
            raise RuntimeError(f"failed to write target frame {offset}")
        target_paths.append(target)
        union_masks.append(union)
    return target_paths, union_masks, pixels


def encode(frames: list[Path], output: Path, fps: int) -> None:
    if not frames or [path.name for path in frames] != [
        f"frame_{index:06d}.png" for index in range(len(frames))
    ]:
        raise ValueError("frame sequence must be continuous from zero")
    _run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames[0].parent / "frame_%06d.png"),
            "-an",
            "-c:v",
            ENCODER_CODEC,
            "-preset",
            ENCODER_PRESET,
            "-qp",
            str(ENCODER_QUANTIZER),
            "-pix_fmt",
            ENCODER_PIXEL_FORMAT,
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            "-frames:v",
            str(len(frames)),
            str(output),
        ]
    )


def verify_encoded_pair(
    input_video: Path,
    target_video: Path,
    union_masks: list[np.ndarray],
) -> dict[str, int]:
    input_capture = cv2.VideoCapture(str(input_video))
    target_capture = cv2.VideoCapture(str(target_video))
    frame_index = 0
    outside_max = 0
    changed_inside = 0
    while True:
        input_ok, input_frame = input_capture.read()
        target_ok, target_frame = target_capture.read()
        if input_ok != target_ok:
            raise ValueError("input/target decode length mismatch")
        if not input_ok:
            break
        if frame_index >= len(union_masks) or input_frame.shape != target_frame.shape:
            raise ValueError("input/target decoded geometry mismatch")
        delta = np.abs(input_frame.astype(np.int16) - target_frame.astype(np.int16))
        outside = ~union_masks[frame_index].astype(bool)
        if np.any(outside):
            outside_max = max(outside_max, int(delta[outside].max()))
        inside = ~outside
        if np.any(inside):
            changed_inside += int(np.count_nonzero(np.any(delta[inside] != 0, axis=1)))
        frame_index += 1
    input_capture.release()
    target_capture.release()
    if frame_index != len(union_masks):
        raise ValueError(f"decoded {frame_index} frames, expected {len(union_masks)}")
    if outside_max != 0:
        raise ValueError(f"mask-exterior decoded pixels changed: max delta {outside_max}")
    if any(np.any(mask) for mask in union_masks) and changed_inside == 0:
        raise ValueError("non-empty masks produced no decoded target change")
    return {"mask_exterior_max_channel_delta": outside_max, "changed_mask_pixels": changed_inside}


def load_dense(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"expected one dense JSON in {path}")
        with archive.open(members[0]) as binary, io.TextIOWrapper(
            binary, encoding="utf-8"
        ) as text:
            return json.load(text)
