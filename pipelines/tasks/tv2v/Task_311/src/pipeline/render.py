"""Deterministic full-video normalization, answer rendering, and media I/O."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Literal, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    BANNER_HEIGHT,
    BANNER_RGB,
    BANNER_TOP,
    ENCODER_PRESET,
    INPUT_ENCODER_CRF,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_PIXEL_FORMAT,
    OUTPUT_WIDTH,
    TARGET_ENCODER_CRF,
    TEXT_FONT_SIZE,
    TEXT_MARGIN_X,
    TEXT_RGB,
    TEXT_STROKE_WIDTH,
    VIDEO_TRACK_TIMESCALE,
)


@dataclass(frozen=True)
class SourceMediaFacts:
    width: int
    height: int
    fps_fraction: str
    fps: float
    num_frames: int


def probe_source(ffprobe: str, path: Path) -> SourceMediaFacts:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames",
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
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one primary video stream: {path}")
    stream = streams[0]
    raw_rate = stream.get("avg_frame_rate")
    if raw_rate in {None, "0/0", "N/A"}:
        raw_rate = stream.get("r_frame_rate")
    rate = Fraction(str(raw_rate))
    if rate <= 0:
        raise ValueError(f"Source FPS is unavailable: {path}")
    raw_frames = stream.get("nb_read_frames")
    if not isinstance(raw_frames, str) or not raw_frames.isdigit():
        raw_frames = stream.get("nb_frames")
    if not isinstance(raw_frames, str) or not raw_frames.isdigit():
        raise ValueError(f"Decoded source frame count is unavailable: {path}")
    width = int(stream["width"])
    height = int(stream["height"])
    frames = int(raw_frames)
    if min(width, height, frames) <= 0:
        raise ValueError(f"Invalid source media facts: {path}")
    return SourceMediaFacts(
        width=width,
        height=height,
        fps_fraction=f"{rate.numerator}/{rate.denominator}",
        fps=float(rate),
        num_frames=frames,
    )


def output_frame_count(source: SourceMediaFacts) -> int:
    return max(1, int(round(source.num_frames * OUTPUT_FPS / source.fps)))


def selected_source_indices(source_frames: int, output_frames: int) -> tuple[int, ...]:
    if min(source_frames, output_frames) <= 0:
        raise ValueError("Frame counts must be positive")
    return tuple(
        min(source_frames - 1, index * source_frames // output_frames)
        for index in range(output_frames)
    )


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected one uint8 RGB source frame")
    source_height, source_width = frame.shape[:2]
    scale = min(OUTPUT_WIDTH / source_width, OUTPUT_HEIGHT / source_height)
    resized_width = max(1, min(OUTPUT_WIDTH, int(round(source_width * scale))))
    resized_height = max(1, min(OUTPUT_HEIGHT, int(round(source_height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    left = (OUTPUT_WIDTH - resized_width) // 2
    top = (OUTPUT_HEIGHT - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


def banner_mask() -> np.ndarray:
    mask = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH), dtype=np.bool_)
    mask[BANNER_TOP:OUTPUT_HEIGHT, :] = True
    return mask


def answer_text_box(answer: str) -> tuple[int, int, int, int]:
    if not answer or answer != answer.strip() or any(c in answer for c in "\r\n"):
        raise ValueError("answer must be one non-empty outer-trimmed line")
    font = ImageFont.load_default(size=TEXT_FONT_SIZE)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    box = draw.textbbox(
        (0, 0),
        answer,
        font=font,
        stroke_width=TEXT_STROKE_WIDTH,
    )
    if box[2] - box[0] > OUTPUT_WIDTH - 2 * TEXT_MARGIN_X:
        raise ValueError(f"Official answer does not fit the frozen banner: {answer!r}")
    if box[3] - box[1] > BANNER_HEIGHT:
        raise ValueError(f"Official answer is taller than the frozen banner: {answer!r}")
    return box


def draw_answer_banner(frame: np.ndarray, answer: str) -> np.ndarray:
    if frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3) or frame.dtype != np.uint8:
        raise ValueError(f"Unexpected normalized frame: {frame.shape}/{frame.dtype}")
    box = answer_text_box(answer)
    output = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(output)
    draw.rectangle(
        (0, BANNER_TOP, OUTPUT_WIDTH - 1, OUTPUT_HEIGHT - 1),
        fill=BANNER_RGB,
    )
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    x = (OUTPUT_WIDTH - text_width) // 2 - box[0]
    y = BANNER_TOP + (BANNER_HEIGHT - text_height) // 2 - box[1]
    draw.text(
        (x, y),
        answer,
        font=ImageFont.load_default(size=TEXT_FONT_SIZE),
        fill=TEXT_RGB,
        stroke_width=TEXT_STROKE_WIDTH,
    )
    return np.asarray(output, dtype=np.uint8)


class NativeFrameDecoder:
    def __init__(self, ffmpeg: str, source: Path, facts: SourceMediaFacts):
        self.facts = facts
        self.frame_bytes = facts.width * facts.height * 3
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-noautorotate",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def __iter__(self) -> Iterator[np.ndarray]:
        if self.process.stdout is None or self.process.stderr is None:
            raise RuntimeError("FFmpeg decoder pipes are unavailable")
        count = 0
        try:
            while True:
                data = self.process.stdout.read(self.frame_bytes)
                if not data:
                    break
                while len(data) < self.frame_bytes:
                    block = self.process.stdout.read(self.frame_bytes - len(data))
                    if not block:
                        raise RuntimeError("FFmpeg returned a partial RGB frame")
                    data += block
                count += 1
                yield np.frombuffer(data, dtype=np.uint8).reshape(
                    self.facts.height,
                    self.facts.width,
                    3,
                )
            self.process.stdout.close()
            stderr = self.process.stderr.read().decode("utf-8", errors="replace")
            code = self.process.wait()
            self.process.stderr.close()
            if code != 0:
                raise RuntimeError(f"FFmpeg decode failed: {stderr.strip()}")
            if count != self.facts.num_frames:
                raise ValueError(
                    f"Decoded {count} frames; ffprobe counted {self.facts.num_frames}"
                )
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait()
            if self.process.stdout is not None and not self.process.stdout.closed:
                self.process.stdout.close()
            if self.process.stderr is not None and not self.process.stderr.closed:
                self.process.stderr.close()


EncoderRole = Literal["input", "target"]


def encoder_crf_for_role(role: EncoderRole) -> int:
    if role == "input":
        return INPUT_ENCODER_CRF
    if role == "target":
        return TARGET_ENCODER_CRF
    raise ValueError(f"Unsupported encoder role: {role!r}")


class RawVideoEncoder:
    def __init__(self, ffmpeg: str, destination: Path, *, role: EncoderRole):
        self.destination = destination
        self.role = role
        self.crf = encoder_crf_for_role(role)
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
                "-framerate",
                f"{OUTPUT_FPS:g}",
                "-i",
                "pipe:0",
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-an",
                "-sn",
                "-dn",
                "-c:v",
                "libx264",
                "-preset",
                ENCODER_PRESET,
                "-crf",
                str(self.crf),
                "-pix_fmt",
                OUTPUT_PIXEL_FORMAT,
                "-profile:v",
                "high",
                "-threads",
                "1",
                "-bf",
                "0",
                "-g",
                "150",
                "-keyint_min",
                "150",
                "-sc_threshold",
                "0",
                "-r",
                f"{OUTPUT_FPS:g}",
                "-fps_mode",
                "cfr",
                "-video_track_timescale",
                str(VIDEO_TRACK_TIMESCALE),
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                "-movflags",
                "+faststart",
                str(destination),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Unexpected encoder frame: {frame.shape}/{frame.dtype}")
        if self.process.stdin is None:
            raise RuntimeError("FFmpeg encoder stdin is unavailable")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def finish(self) -> None:
        if self.process.stdin is None or self.process.stderr is None:
            raise RuntimeError("FFmpeg encoder pipes are unavailable")
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        code = self.process.wait()
        self.process.stderr.close()
        if code != 0:
            raise RuntimeError(
                f"FFmpeg encode failed for {self.destination.name}: {stderr.strip()}"
            )

    def terminate(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.stderr is not None and not self.process.stderr.closed:
            self.process.stderr.close()


def encode_targets_from_model_input(
    ffmpeg: str,
    input_path: Path,
    input_facts: SourceMediaFacts,
    targets: Mapping[str, tuple[str, Path]],
) -> int:
    """Render every Target from the decoded video the model actually receives."""
    if not targets:
        raise ValueError("At least one Target is required")
    destinations = [destination for _, destination in targets.values()]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Target destinations must be unique")

    encoders: dict[str, RawVideoEncoder] = {}
    decoded = 0
    try:
        for sample_id, (_, destination) in targets.items():
            encoders[sample_id] = RawVideoEncoder(
                ffmpeg,
                destination,
                role="target",
            )
        for frame in NativeFrameDecoder(ffmpeg, input_path, input_facts):
            for sample_id, (answer, _) in targets.items():
                encoders[sample_id].write(draw_answer_banner(frame, answer))
            decoded += 1
        if decoded != input_facts.num_frames:
            raise ValueError(
                f"Rendered {decoded} Target frames; expected {input_facts.num_frames}"
            )
        for encoder in encoders.values():
            encoder.finish()
    except BaseException:
        for encoder in encoders.values():
            encoder.terminate()
        raise
    return decoded


def probe_output(ffprobe: str, path: Path) -> dict[str, object]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    video = [item for item in streams if item.get("codec_type") == "video"]
    audio = [item for item in streams if item.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"Expected one video stream and no audio: {path}")
    stream = video[0]
    return {
        "codec_name": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "num_frames": int(stream["nb_frames"]),
    }
