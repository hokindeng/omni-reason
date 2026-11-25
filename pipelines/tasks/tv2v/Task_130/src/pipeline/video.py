"""Decode paired PNGs and encode contract-bound H.264 videos."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

MIN_ROUND_TRIP_PSNR_DB = 30.0


@dataclass(frozen=True)
class FramePair:
    name: str
    input_raw: bytes
    target_raw: bytes
    input_sha256: str
    target_sha256: str


@dataclass(frozen=True)
class EncodingResult:
    frame_count: int
    width: int
    height: int
    input_min_psnr_db: float
    target_min_psnr_db: float


def _decode(raw: bytes, label: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode {label}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected three-channel RGB source at {label}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _mp4_atom_order(path: Path) -> list[str]:
    atoms: list[str] = []
    size = path.stat().st_size
    with path.open("rb") as stream:
        offset = 0
        while offset + 8 <= size:
            stream.seek(offset)
            atom_size, atom_type = struct.unpack(">I4s", stream.read(8))
            header_size = 8
            if atom_size == 1:
                atom_size = struct.unpack(">Q", stream.read(8))[0]
                header_size = 16
            elif atom_size == 0:
                atom_size = size - offset
            if atom_size < header_size or offset + atom_size > size:
                raise ValueError(f"invalid MP4 atom layout in {path}")
            atoms.append(atom_type.decode("ascii", errors="replace"))
            offset += atom_size
    return atoms


def _probe(
    path: Path,
    expected_frames: int,
    expected_width: int,
    expected_height: int,
    fps: float,
) -> None:
    executable = shutil.which("ffprobe")
    if executable is not None:
        result = subprocess.run(
            [
                executable,
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)
        streams = payload.get("streams", [])
        if len(streams) != 1 or streams[0].get("codec_type") != "video":
            raise ValueError(f"{path} must contain exactly one video stream and no audio")
        stream = streams[0]
        if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
            raise ValueError(f"{path} must be H.264/yuv420p")
        if (int(stream["width"]), int(stream["height"])) != (expected_width, expected_height):
            raise ValueError(f"{path} geometry differs from the source")
        numerator, denominator = stream["avg_frame_rate"].split("/")
        observed_fps = int(numerator) / int(denominator)
        if abs(observed_fps - fps) > 0.001:
            raise ValueError(f"{path} FPS mismatch: {observed_fps}")
        if int(stream.get("nb_frames", -1)) != expected_frames:
            raise ValueError(f"{path} frame-count mismatch: {stream.get('nb_frames')}")
        duration = float(stream.get("duration", payload.get("format", {}).get("duration", 0)))
        if abs(duration - expected_frames / fps) > 0.02:
            raise ValueError(f"{path} duration mismatch: {duration}")
    else:
        result = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        stream_lines = [
            line.strip()
            for line in result.stderr.splitlines()
            if re.match(r"^\s*Stream #\d+:\d+", line)
        ]
        if (
            len(stream_lines) != 1
            or "Video: h264" not in stream_lines[0]
            or "yuv420p" not in stream_lines[0]
        ):
            raise ValueError(f"{path} must contain one H.264/yuv420p stream and no audio")
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"cannot inspect encoded video: {path}")
        observed = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(capture.get(cv2.CAP_PROP_FPS)),
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        capture.release()
        if observed[:2] != (expected_width, expected_height):
            raise ValueError(f"{path} geometry mismatch: {observed[:2]}")
        if abs(observed[2] - fps) > 0.01 or observed[3] != expected_frames:
            raise ValueError(f"{path} timing mismatch: fps={observed[2]} frames={observed[3]}")
    atoms = _mp4_atom_order(path)
    if "moov" not in atoms or "mdat" not in atoms or atoms.index("moov") > atoms.index("mdat"):
        raise ValueError(f"{path} is not fast-start MP4")


def _source_contract(
    frames: list[FramePair],
    expected_width: int,
    expected_height: int,
) -> None:
    if not frames:
        raise ValueError("cannot encode an empty sequence")
    if len({frame.name for frame in frames}) != len(frames):
        raise ValueError("duplicate source frame name")
    if len({frame.input_sha256 for frame in frames}) == 1:
        raise ValueError("input source sequence is frozen")
    if len({frame.target_sha256 for frame in frames}) == 1:
        raise ValueError("target source sequence is frozen")
    if all(frame.input_sha256 == frame.target_sha256 for frame in frames):
        raise ValueError("input and target source sequences are identical")
    for frame in frames:
        if hashlib.sha256(frame.input_raw).hexdigest() != frame.input_sha256:
            raise ValueError(f"input source digest changed at {frame.name}")
        if hashlib.sha256(frame.target_raw).hexdigest() != frame.target_sha256:
            raise ValueError(f"target source digest changed at {frame.name}")
        input_rgb = _decode(frame.input_raw, f"input frame {frame.name}")
        target_rgb = _decode(frame.target_raw, f"target frame {frame.name}")
        if input_rgb.shape != target_rgb.shape:
            raise ValueError(f"input/target source geometry mismatch at {frame.name}")
        if input_rgb.shape[:2] != (expected_height, expected_width):
            raise ValueError(
                f"source geometry mismatch at {frame.name}: "
                f"expected {expected_width}x{expected_height}, "
                f"observed {input_rgb.shape[1]}x{input_rgb.shape[0]}"
            )


def _validate_round_trip(path: Path, frames: list[FramePair], role: str) -> float:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode {role} video: {path}")
    values: list[float] = []
    try:
        for index, frame in enumerate(frames):
            ok, decoded_bgr = capture.read()
            if not ok:
                raise ValueError(f"{role} video ended before frame {index}")
            raw = frame.input_raw if role == "input" else frame.target_raw
            source_rgb = _decode(raw, f"{role} source frame {frame.name}")
            decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
            if decoded_rgb.shape != source_rgb.shape:
                raise ValueError(f"{role} decoded geometry mismatch at frame {index}")
            mse = float(
                np.mean(
                    (decoded_rgb.astype(np.float32) - source_rgb.astype(np.float32)) ** 2
                )
            )
            values.append(float("inf") if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse))
        if capture.read()[0]:
            raise ValueError(f"{role} video contains more than {len(frames)} frames")
    finally:
        capture.release()
    minimum = min(values)
    if minimum < MIN_ROUND_TRIP_PSNR_DB:
        raise ValueError(
            f"{role} H.264 round-trip PSNR {minimum:.2f} dB is below "
            f"{MIN_ROUND_TRIP_PSNR_DB:.2f} dB"
        )
    return minimum


def validate_existing_video_pair(
    frames: list[FramePair],
    input_path: Path,
    target_path: Path,
    *,
    fps: float,
    width: int,
    height: int,
) -> EncodingResult:
    _source_contract(frames, width, height)
    for path in (input_path, target_path):
        _probe(path, len(frames), width, height, fps)
    input_min_psnr = _validate_round_trip(input_path, frames, "input")
    target_min_psnr = _validate_round_trip(target_path, frames, "target")
    if hashlib.sha256(input_path.read_bytes()).digest() == hashlib.sha256(
        target_path.read_bytes()
    ).digest():
        raise ValueError("encoded input and target videos are byte-identical")
    return EncodingResult(
        frame_count=len(frames),
        width=width,
        height=height,
        input_min_psnr_db=input_min_psnr,
        target_min_psnr_db=target_min_psnr,
    )


def write_and_validate_video_pair(
    frames: list[FramePair],
    input_path: Path,
    target_path: Path,
    *,
    fps: float,
    width: int,
    height: int,
) -> EncodingResult:
    _source_contract(frames, width, height)
    writer_args = {
        "size": (width, height),
        "fps": fps,
        "codec": "libx264",
        "pix_fmt_in": "rgb24",
        "pix_fmt_out": "yuv420p",
        "macro_block_size": 1,
        "ffmpeg_log_level": "error",
        "output_params": [
            "-an",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
        ],
    }
    input_writer = imageio_ffmpeg.write_frames(str(input_path), **writer_args)
    target_writer = imageio_ffmpeg.write_frames(str(target_path), **writer_args)
    try:
        input_writer.send(None)
        target_writer.send(None)
        for frame in frames:
            input_writer.send(_decode(frame.input_raw, f"input frame {frame.name}").tobytes())
            target_writer.send(_decode(frame.target_raw, f"target frame {frame.name}").tobytes())
    finally:
        input_writer.close()
        target_writer.close()
    return validate_existing_video_pair(
        frames,
        input_path,
        target_path,
        fps=fps,
        width=width,
        height=height,
    )
