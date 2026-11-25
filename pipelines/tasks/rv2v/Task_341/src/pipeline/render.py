#!/usr/bin/env python3
"""Render Task 341 Reference/Input/Target media from a pinned DROID episode."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TFDS_DISABLE_GCS", "1")

import numpy as np
from PIL import Image, ImageDraw, ImageFont


EPISODE_INDEX = 24
EPISODE_ID = "AUTOLab+9aed6d7a+2023-11-30-14h-10m-48s"
CAMERA_STREAM = "exterior_image_2_left"
COMMAND_START = 310
FRAME_COUNT = 90
FPS = 15
WIDTH = 960
HEIGHT = 720
CHART_HEIGHT = 288
VIDEO_HEIGHT = HEIGHT - CHART_HEIGHT
TRACE_FRAMES = 30
HEADER_HEIGHT = 38
CHANNEL_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6", "J7", "GRIP"]
CHANNEL_COLORS = [
    (65, 156, 255),
    (111, 207, 151),
    (255, 190, 86),
    (204, 139, 255),
    (255, 118, 135),
    (77, 211, 220),
    (244, 221, 90),
    (244, 151, 73),
]
SEVERITY_COLORS = {
    0: (59, 201, 109),
    1: (246, 190, 55),
    2: (242, 78, 85),
}
MAGNITUDE_NAMES = {0: "SMALL", 1: "MEDIUM", 2: "LARGE"}
FIXED_SMALL_MAX = 0.025
FIXED_MEDIUM_MAX = 0.060
CHANNEL_THRESHOLDS = {
    name: {"small_max": FIXED_SMALL_MAX, "medium_max": FIXED_MEDIUM_MAX}
    for name in CHANNEL_NAMES
}

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "raw" / "droid_100" / "1.0.0"
OUTPUT_DIR = SCRIPT_DIR / "output"
PILOT_DIR = OUTPUT_DIR / "pilot_rv2v_v0.3"
REFERENCE_DIR = PILOT_DIR / "reference"
INPUT_PATH = PILOT_DIR / "input_video.mp4"
TARGET_PATH = PILOT_DIR / "target_video.mp4"
REFERENCE_PATH = REFERENCE_DIR / "annotation_style_reference.mp4"
PROMPT_PATH = PILOT_DIR / "prompt.txt"
METADATA_PATH = PILOT_DIR / "metadata.json"
PROMPT_SOURCE = SCRIPT_DIR / "prompt_v4.txt"
ANNOTATION_SPEC_SOURCE = SCRIPT_DIR / "annotation_spec_v4.json"
AUDIT_PATH = OUTPUT_DIR / "2026-08-26_rv2v-smoke-audit.json"
MONTAGE_PATH = OUTPUT_DIR / "2026-08-26_rv2v-visual-audit-montage.png"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    del bold
    return ImageFont.load_default(size=size)


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def classify_magnitude(
    displayed_magnitude: np.ndarray,
    smaller_max: float | np.ndarray = FIXED_SMALL_MAX,
    medium_max: float | np.ndarray = FIXED_MEDIUM_MAX,
) -> np.ndarray:
    """Classify displayed absolute magnitudes with fixed visible thresholds."""
    return np.where(
        displayed_magnitude > medium_max,
        2,
        np.where(displayed_magnitude > smaller_max, 1, 0),
    ).astype(int)


def load_episode(episode_index: int = EPISODE_INDEX) -> tuple[dict, list[dict]]:
    import tensorflow_datasets as tfds

    builder = tfds.builder_from_directory(str(RAW_DIR))
    skip = tfds.decode.SkipDecoding()
    decoders = {
        "steps": {
            "observation": {
                "exterior_image_1_left": skip,
                "exterior_image_2_left": skip,
                "wrist_image_left": skip,
            }
        }
    }
    dataset = builder.as_dataset(
        split=f"train[{episode_index}:{episode_index + 1}]", decoders=decoders
    )
    episode = next(iter(tfds.as_numpy(dataset)))
    steps = list(episode["steps"])
    if len(steps) < FRAME_COUNT + 1:
        raise RuntimeError(f"episode has {len(steps)} steps; no 90-frame response window exists")
    return episode, steps


def extract_signals(
    steps: list[dict],
    rgb_step_index: np.ndarray,
    command_step_index: np.ndarray,
    measured_step_index: np.ndarray,
    camera_after_command_ms: np.ndarray,
    camera_after_measurement_ms: np.ndarray,
) -> dict[str, np.ndarray]:
    all_command_joint = np.asarray(
        [step["action_dict"]["joint_position"] for step in steps], dtype=float
    )
    all_measured_joint = np.asarray(
        [step["observation"]["joint_position"] for step in steps], dtype=float
    )
    all_command_gripper = np.asarray(
        [step["action_dict"]["gripper_position"] for step in steps], dtype=float
    ).reshape(-1, 1)
    all_measured_gripper = np.asarray(
        [step["observation"]["gripper_position"] for step in steps], dtype=float
    ).reshape(-1, 1)
    if not (
        len(rgb_step_index)
        == len(command_step_index)
        == len(measured_step_index)
        == len(camera_after_command_ms)
        == len(camera_after_measurement_ms)
    ):
        raise ValueError("timestamp-alignment arrays must have equal length")
    command = np.concatenate(
        [all_command_joint[command_step_index], all_command_gripper[command_step_index]], axis=1
    )
    measured = np.concatenate(
        [all_measured_joint[measured_step_index], all_measured_gripper[measured_step_index]], axis=1
    )
    signed_error = command - measured
    absolute_error = np.abs(signed_error)

    # The reviewer sees three decimals, so classification uses exactly the same
    # displayed absolute magnitude. The fixed thresholds are explicitly listed
    # for every channel in the style Reference and annotation specification.
    # They are identical across channels so raw displayed magnitudes remain
    # globally monotonic: a larger |ERR| can never receive a lighter color.
    displayed_magnitude = np.round(absolute_error, 3)
    small_max = np.full(len(CHANNEL_NAMES), FIXED_SMALL_MAX, dtype=float)
    medium_max = np.full(len(CHANNEL_NAMES), FIXED_MEDIUM_MAX, dtype=float)
    channel_severity = classify_magnitude(displayed_magnitude, small_max, medium_max)

    return {
        "command": command,
        "measured": measured,
        "signed_error": signed_error,
        "absolute_error": absolute_error,
        "displayed_magnitude": displayed_magnitude,
        "magnitude_small_max": small_max,
        "magnitude_medium_max": medium_max,
        "channel_severity": channel_severity,
        "rgb_step_index": np.asarray(rgb_step_index, dtype=int),
        "command_step_index": np.asarray(command_step_index, dtype=int),
        "measured_step_index": np.asarray(measured_step_index, dtype=int),
        "camera_after_command_ms": np.asarray(camera_after_command_ms, dtype=int),
        "camera_after_measurement_ms": np.asarray(camera_after_measurement_ms, dtype=int),
    }


def make_bounds(command: np.ndarray, measured: np.ndarray) -> np.ndarray:
    lower = np.minimum(command.min(axis=0), measured.min(axis=0))
    upper = np.maximum(command.max(axis=0), measured.max(axis=0))
    minimum_span = np.asarray([0.08] * 7 + [0.12])
    span = np.maximum(upper - lower, minimum_span)
    center = (upper + lower) / 2
    return np.column_stack([center - 0.6 * span, center + 0.6 * span])


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    fill: tuple[int, int, int],
    width: int = 2,
) -> None:
    for index, (start, end) in enumerate(zip(points, points[1:])):
        if index % 2 == 0:
            draw.line((start, end), fill=fill, width=width)


def trace_points(
    values: np.ndarray,
    current_index: int,
    channel: int,
    box: tuple[int, int, int, int],
    bounds: np.ndarray,
) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = box
    start = max(COMMAND_START, current_index - TRACE_FRAMES + 1)
    indexes = np.arange(start, current_index + 1)
    dx = (x1 - x0) / max(1, TRACE_FRAMES - 1)
    low, high = bounds[channel]
    points = []
    for index in indexes:
        x = x1 - (current_index - index) * dx
        ratio = float(np.clip((values[index, channel] - low) / (high - low), 0, 1))
        y = y1 - ratio * (y1 - y0)
        points.append((x, y))
    return points


def compose_frame(
    source: np.ndarray,
    output_index: int,
    signals: dict[str, np.ndarray],
    bounds: np.ndarray,
    target: bool,
) -> np.ndarray:
    command_index = COMMAND_START + output_index
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (6, 10, 18))
    draw = ImageDraw.Draw(canvas)

    if not target:
        source_image = Image.fromarray(source).convert("RGB")
        scale = min(WIDTH / source_image.width, VIDEO_HEIGHT / source_image.height)
        resized = source_image.resize(
            (round(source_image.width * scale), round(source_image.height * scale)),
            Image.Resampling.LANCZOS,
        )
        video_x = (WIDTH - resized.width) // 2
        video_y = CHART_HEIGHT + (VIDEO_HEIGHT - resized.height) // 2
        canvas.paste(resized, (video_x, video_y))
        return np.asarray(canvas, dtype=np.uint8)

    header = "COMMAND + MEASURED  |  TRACKING ERROR"
    header_color = (226, 234, 245)
    draw.rectangle((0, 0, WIDTH, HEADER_HEIGHT), fill=(10, 17, 29))
    draw.text((12, 7), header, font=font(22, True), fill=header_color)

    margin = 8
    gap = 8
    cell_width = (WIDTH - 2 * margin - 3 * gap) // 4
    cell_height = (CHART_HEIGHT - HEADER_HEIGHT - margin - gap) // 2
    for channel in range(8):
        row, col = divmod(channel, 4)
        x0 = margin + col * (cell_width + gap)
        y0 = HEADER_HEIGHT + margin + row * (cell_height + gap)
        x1 = x0 + cell_width
        y1 = min(CHART_HEIGHT - 1, y0 + cell_height)
        channel_color = CHANNEL_COLORS[channel]
        channel_severity = int(signals["channel_severity"][command_index, channel])
        border = SEVERITY_COLORS[channel_severity]
        border_width = 3
        draw.rounded_rectangle(
            (x0, y0, x1, y1), radius=8, fill=(13, 22, 36), outline=border,
            width=border_width,
        )
        draw.text((x0 + 9, y0 + 7), CHANNEL_NAMES[channel], font=font(19, True), fill=channel_color)
        error_value = signals["signed_error"][command_index, channel]
        draw.text(
            (x1 - 9, y0 + 8),
            f"ERR {error_value:+.3f}",
            font=font(17, True),
            fill=border,
            anchor="ra",
        )

        plot_box = (x0 + 9, y0 + 37, x1 - 9, y1 - 10)
        px0, py0, px1, py1 = plot_box
        draw.line((px0, (py0 + py1) / 2, px1, (py0 + py1) / 2), fill=(38, 51, 69), width=1)
        command_points = trace_points(
            signals["command"], command_index, channel, plot_box, bounds
        )
        if len(command_points) > 1:
            draw.line(command_points, fill=channel_color, width=4, joint="curve")
        measured_points = trace_points(
            signals["measured"], command_index, channel, plot_box, bounds
        )
        draw_dashed_line(draw, measured_points, (238, 244, 250), width=3)

    source_image = Image.fromarray(source).convert("RGB")
    scale = min(WIDTH / source_image.width, VIDEO_HEIGHT / source_image.height)
    resized = source_image.resize(
        (round(source_image.width * scale), round(source_image.height * scale)),
        Image.Resampling.LANCZOS,
    )
    video_x = (WIDTH - resized.width) // 2
    video_y = CHART_HEIGHT + (VIDEO_HEIGHT - resized.height) // 2
    canvas.paste(resized, (video_x, video_y))
    return np.asarray(canvas, dtype=np.uint8)


def compose_telemetry_reference_frame(
    output_index: int,
    signals: dict[str, np.ndarray],
    bounds: np.ndarray,
) -> np.ndarray:
    """Render same-sample synchronized command/measured data in a neutral style."""
    command_index = COMMAND_START + output_index
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (6, 10, 18))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, WIDTH, HEADER_HEIGHT), fill=(10, 17, 29))
    draw.text(
        (12, 7), "SYNCHRONIZED TELEMETRY  |  SAME SAMPLE DATA",
        font=font(22, True), fill=(226, 234, 245),
    )
    draw.text(
        (WIDTH - 12, 9), "TIME-ALIGNED TO INPUT", font=font(18, True),
        fill=(78, 211, 220), anchor="ra",
    )

    margin = 14
    gap = 10
    cell_width = (WIDTH - 2 * margin - 3 * gap) // 4
    cell_height = 260
    for channel in range(8):
        row, col = divmod(channel, 4)
        x0 = margin + col * (cell_width + gap)
        y0 = 54 + row * (cell_height + gap)
        x1 = x0 + cell_width
        y1 = y0 + cell_height
        draw.rounded_rectangle(
            (x0, y0, x1, y1), radius=8, fill=(13, 22, 36),
            outline=(70, 88, 112), width=2,
        )
        draw.text((x0 + 9, y0 + 8), CHANNEL_NAMES[channel], font=font(20, True), fill=(220, 229, 241))
        command_value = signals["command"][command_index, channel]
        measured_value = signals["measured"][command_index, channel]
        draw.text((x0 + 9, y0 + 38), f"CMD  {command_value:+.3f}", font=font(17, True), fill=(77, 211, 220))
        draw.text((x0 + 9, y0 + 62), f"MEAS {measured_value:+.3f}", font=font(17, True), fill=(220, 142, 255))
        plot_box = (x0 + 9, y0 + 96, x1 - 9, y1 - 14)
        px0, py0, px1, py1 = plot_box
        draw.line((px0, (py0 + py1) / 2, px1, (py0 + py1) / 2), fill=(38, 51, 69), width=1)
        command_points = trace_points(signals["command"], command_index, channel, plot_box, bounds)
        measured_points = trace_points(signals["measured"], command_index, channel, plot_box, bounds)
        if len(command_points) > 1:
            draw.line(command_points, fill=(77, 211, 220), width=4, joint="curve")
            draw.line(measured_points, fill=(220, 142, 255), width=4, joint="curve")

    draw.text(
        (WIDTH // 2, 684),
        "DATA REFERENCE ONLY  |  VALUES BELONG TO THIS INPUT",
        font=font(22, True), fill=(174, 190, 211), anchor="ma",
    )
    return np.asarray(canvas, dtype=np.uint8)


def compose_reference_frame(output_index: int) -> np.ndarray:
    """Render a content-independent Reference that specifies annotation style only."""
    overall_severity = min(2, output_index // 30)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (6, 10, 18))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, WIDTH, HEADER_HEIGHT), fill=(10, 17, 29))
    draw.text(
        (12, 7),
        "REFERENCE  |  VISUAL STYLE ONLY",
        font=font(22, True),
        fill=(226, 234, 245),
    )
    draw.text(
        (WIDTH - 12, 9), "VALUES ARE EXAMPLES", font=font(18, True),
        fill=(242, 184, 88), anchor="ra",
    )

    margin = 8
    gap = 8
    cell_width = (WIDTH - 2 * margin - 3 * gap) // 4
    cell_height = (CHART_HEIGHT - HEADER_HEIGHT - margin - gap) // 2
    history_start = max(0, output_index - TRACE_FRAMES + 1)
    history_indexes = np.arange(history_start, output_index + 1)
    for channel in range(8):
        row, col = divmod(channel, 4)
        x0 = margin + col * (cell_width + gap)
        y0 = HEADER_HEIGHT + margin + row * (cell_height + gap)
        x1 = x0 + cell_width
        y1 = min(CHART_HEIGHT - 1, y0 + cell_height)
        channel_color = CHANNEL_COLORS[channel]
        channel_severity = (overall_severity + channel) % 3
        border = SEVERITY_COLORS[channel_severity]
        draw.rounded_rectangle(
            (x0, y0, x1, y1), radius=8, fill=(13, 22, 36), outline=border, width=3
        )
        example_magnitudes = (0.012, 0.036, 0.080)
        example_error = example_magnitudes[channel_severity] * (-1 if channel % 2 else 1)
        draw.text((x0 + 9, y0 + 7), CHANNEL_NAMES[channel], font=font(19, True), fill=channel_color)
        draw.text(
            (x1 - 9, y0 + 8),
            f"ERR {example_error:+.3f}",
            font=font(17, True),
            fill=border,
            anchor="ra",
        )
        px0, py0, px1, py1 = (x0 + 9, y0 + 37, x1 - 9, y1 - 10)
        draw.line((px0, (py0 + py1) / 2, px1, (py0 + py1) / 2), fill=(38, 51, 69), width=1)
        dx = (px1 - px0) / max(1, TRACE_FRAMES - 1)
        command_points = []
        measured_points = []
        for index in history_indexes:
            x = px1 - (output_index - index) * dx
            phase = index * 0.11 + channel * 0.55
            command_value = 0.5 + 0.31 * np.sin(phase)
            measured_value = 0.5 + 0.31 * np.sin(phase - 0.18) - example_error * 1.8
            command_points.append((x, py1 - command_value * (py1 - py0)))
            measured_points.append((x, py1 - measured_value * (py1 - py0)))
        if len(command_points) > 1:
            draw.line(command_points, fill=channel_color, width=4, joint="curve")
            draw_dashed_line(draw, measured_points, (238, 244, 250), width=3)

    draw.rectangle((0, CHART_HEIGHT, WIDTH, HEIGHT), fill=(9, 14, 23))
    draw.line((55, 354, 235, 354), fill=CHANNEL_COLORS[0], width=7)
    draw.text((265, 338), "SOLID COLOR = COMMAND", font=font(24, True), fill=(221, 229, 240))
    draw_dashed_line(draw, [(55, 426), (235, 426)], (238, 244, 250), width=6)
    draw.text((265, 410), "WHITE DASH = MEASURED", font=font(24, True), fill=(221, 229, 240))
    draw.text((55, 486), "FIXED ABSOLUTE ERROR |ERR|  ·  SAME RULE FOR J1-J7 + GRIP", font=font(22, True), fill=(174, 190, 211))
    cards = [(0, "SMALL <= .025"), (1, "MEDIUM <= .060"), (2, "LARGE > .060")]
    for card_index, (severity, label) in enumerate(cards):
        card_x = 55 + card_index * 290
        draw.rounded_rectangle(
            (card_x, 530, card_x + 250, 600),
            radius=10,
            fill=(14, 24, 39),
            outline=SEVERITY_COLORS[severity],
            width=4,
        )
        draw.text(
            (card_x + 125, 551), label, font=font(24, True),
            fill=SEVERITY_COLORS[severity], anchor="ma",
        )
    draw.text(
        (WIDTH // 2, 654),
        "STYLE ONLY  |  VALUES ARE EXAMPLES",
        font=font(28, True),
        fill=(242, 184, 88),
        anchor="ma",
    )
    return np.asarray(canvas, dtype=np.uint8)


def encoder(path: Path) -> subprocess.Popen[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is unavailable")
    return subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def frame_hashes(path: Path) -> list[str]:
    ffmpeg = shutil.which("ffmpeg")
    result = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        line.rsplit(",", 1)[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#") and "," in line
    ]


def make_montage(frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    canvas = Image.new("RGB", (WIDTH * 3, HEIGHT * len(frames)), (8, 12, 20))
    for row, (reference_frame, input_frame, target_frame) in enumerate(frames):
        canvas.paste(Image.fromarray(reference_frame), (0, row * HEIGHT))
        canvas.paste(Image.fromarray(input_frame), (WIDTH, row * HEIGHT))
        canvas.paste(Image.fromarray(target_frame), (WIDTH * 2, row * HEIGHT))
    canvas.save(MONTAGE_PATH)


def main() -> None:
    import tensorflow as tf
    import tensorflow_datasets as tfds

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    PROMPT_PATH.write_text(PROMPT_SOURCE.read_text())
    episode, steps = load_episode()
    signals = extract_signals(steps)
    command_slice = signals["command"][COMMAND_START : COMMAND_START + FRAME_COUNT]
    measured_slice = signals["measured"][COMMAND_START : COMMAND_START + FRAME_COUNT]
    bounds = make_bounds(command_slice, measured_slice)

    input_process = encoder(INPUT_PATH)
    target_process = encoder(TARGET_PATH)
    reference_process = encoder(REFERENCE_PATH)
    source_hashes: list[str] = []
    raw_bottom_mae: list[float] = []
    montage_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    try:
        assert input_process.stdin is not None
        assert target_process.stdin is not None
        assert reference_process.stdin is not None
        for output_index in range(FRAME_COUNT):
            response_index = RESPONSE_START + output_index
            jpeg = steps[response_index]["observation"][CAMERA_STREAM]
            source = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.uint8)
            input_frame = compose_frame(source, output_index, signals, bounds, target=False)
            target_frame = compose_frame(source, output_index, signals, bounds, target=True)
            reference_frame = compose_reference_frame(output_index)
            source_hashes.append(hashlib.sha256(source.tobytes()).hexdigest())
            raw_bottom_mae.append(
                float(
                    np.abs(
                        input_frame[CHART_HEIGHT:].astype(np.int16)
                        - target_frame[CHART_HEIGHT:].astype(np.int16)
                    ).mean()
                )
            )
            input_process.stdin.write(input_frame.tobytes())
            target_process.stdin.write(target_frame.tobytes())
            reference_process.stdin.write(reference_frame.tobytes())
            if output_index in {10, 44, 74}:
                montage_frames.append((reference_frame, input_frame, target_frame))
    finally:
        if input_process.stdin:
            input_process.stdin.close()
        if target_process.stdin:
            target_process.stdin.close()
        if reference_process.stdin:
            reference_process.stdin.close()
        input_code = input_process.wait()
        target_code = target_process.wait()
        reference_code = reference_process.wait()
    if input_code or target_code or reference_code:
        raise RuntimeError(
            f"ffmpeg failed: input={input_code}, target={target_code}, reference={reference_code}"
        )

    make_montage(montage_frames)
    input_hashes = frame_hashes(INPUT_PATH)
    target_hashes = frame_hashes(TARGET_PATH)
    reference_hashes = frame_hashes(REFERENCE_PATH)
    selected = slice(COMMAND_START, COMMAND_START + FRAME_COUNT)
    selected_absolute = signals["absolute_error"][selected]
    selected_signed = signals["signed_error"][selected]
    selected_severity = signals["overall_severity"][selected]
    counts = np.bincount(selected_severity, minlength=3)
    shard = RAW_DIR / "r2d2_faceblur-train.tfrecord-00008-of-00031"
    file_path = decode_text(episode["episode_metadata"]["file_path"])
    instruction = decode_text(steps[0]["language_instruction"])

    payload_hashes = {
        "input_video.mp4": sha256_file(INPUT_PATH),
        "target_video.mp4": sha256_file(TARGET_PATH),
        "prompt.txt": sha256_file(PROMPT_PATH),
        "reference/annotation_style_reference.mp4": sha256_file(REFERENCE_PATH),
    }
    fingerprint_payload = json.dumps(
        {
            "task_id": "Task_341",
            "task_modality": "rv2v",
            "episode_id": EPISODE_ID,
            "command_range": [COMMAND_START, COMMAND_START + FRAME_COUNT],
            "payload_hashes": payload_hashes,
            "annotation_spec_sha256": sha256_file(ANNOTATION_SPEC_SOURCE),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    sample_fingerprint = hashlib.sha256(fingerprint_payload).hexdigest()
    metadata = {
        "schema_version": "pilot-0.3",
        "formal_rv2v_metadata_1_0": False,
        "sample_id": "Task_341_rv2v_real_smoke_000001",
        "task": {
            "id": "Task_341",
            "name": "robot_command_state_tracking_error_visualization",
            "modality": "rv2v",
        },
        "source": {
            "dataset": "DROID droid_100/1.0.0",
            "split": "train debugging subset",
            "sample_id": EPISODE_ID,
            "uri": "generator://droid_100/1.0.0/episode-24/command-310-400",
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAME_COUNT},
            "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAME_COUNT},
        },
        "reference": {
            "directory": "reference",
            "role": "annotation_style_only",
            "assets": [
                {
                    "path": "reference/annotation_style_reference.mp4",
                    "mime_type": "video/mp4",
                    "bytes": REFERENCE_PATH.stat().st_size,
                    "sha256": payload_hashes["reference/annotation_style_reference.mp4"],
                    "properties": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAME_COUNT},
                }
            ],
        },
        "prompt": {"file": "prompt.txt", "sha256": payload_hashes["prompt.txt"]},
        "annotation_spec": {
            "source_file": ANNOTATION_SPEC_SOURCE.name,
            "sha256": sha256_file(ANNOTATION_SPEC_SOURCE),
        },
        "pipeline": {"version": "0.3-real-rv2v-smoke", "commit": "local-uncommitted"},
        "identity": {"sample_fingerprint": sample_fingerprint},
        "payload_hashes": payload_hashes,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    audit = {
        "task_id": "Task_341",
        "task_name": "robot_command_state_tracking_error_visualization",
        "task_modality": "rv2v",
        "status": "real_rv2v_style_reference_smoke_noncanonical_raw_timestamps_pending",
        "source": "official DROID droid_100 RLDS 1.0.0 face-blurred debugging subset",
        "episode_index": EPISODE_INDEX,
        "episode_id": EPISODE_ID,
        "source_episode_file_path": file_path,
        "language_instruction": instruction,
        "camera_stream": CAMERA_STREAM,
        "episode_steps": len(steps),
        "alignment_rule": "command action_dict[k] versus measured observation[k+1], rendered on observation RGB[k+1]",
        "command_steps_zero_based_half_open": [COMMAND_START, COMMAND_START + FRAME_COUNT],
        "response_rgb_steps_zero_based_half_open": [RESPONSE_START, RESPONSE_START + FRAME_COUNT],
        "fps": FPS,
        "frame_count": FRAME_COUNT,
        "duration_seconds": FRAME_COUNT / FPS,
        "resolution": [WIDTH, HEIGHT],
        "chart_height": CHART_HEIGHT,
        "source_resolution": [320, 180],
        "source_unique_frames": len(set(source_hashes)),
        "raw_bottom_rgb_mae_input_vs_target": max(raw_bottom_mae),
        "threshold_policy": "episode-wide shared displayed-absolute-error p50/p90 across all eight channels",
        "channel_names": CHANNEL_NAMES,
        "magnitude_smaller_max_p50": float(signals["magnitude_smaller_max"]),
        "magnitude_medium_max_p90": float(signals["magnitude_medium_max"]),
        "selected_overall_severity_frames": {
            "green_small": int(counts[0]),
            "yellow_medium": int(counts[1]),
            "red_large": int(counts[2]),
        },
        "selected_signed_error_min": selected_signed.min(axis=0).tolist(),
        "selected_signed_error_max": selected_signed.max(axis=0).tolist(),
        "selected_absolute_error_p95": np.percentile(selected_absolute, 95, axis=0).tolist(),
        "selected_absolute_error_max": selected_absolute.max(axis=0).tolist(),
        "plot_bounds": bounds.tolist(),
        "input_sha256": sha256_file(INPUT_PATH),
        "target_sha256": sha256_file(TARGET_PATH),
        "reference_sha256": sha256_file(REFERENCE_PATH),
        "prompt_sha256": sha256_file(PROMPT_PATH),
        "metadata_sha256": sha256_file(METADATA_PATH),
        "annotation_spec_sha256": sha256_file(ANNOTATION_SPEC_SOURCE),
        "sample_fingerprint": sample_fingerprint,
        "input_bytes": INPUT_PATH.stat().st_size,
        "target_bytes": TARGET_PATH.stat().st_size,
        "reference_bytes": REFERENCE_PATH.stat().st_size,
        "input_decoded_frames": len(input_hashes),
        "target_decoded_frames": len(target_hashes),
        "input_unique_decoded_frames": len(set(input_hashes)),
        "target_unique_decoded_frames": len(set(target_hashes)),
        "reference_decoded_frames": len(reference_hashes),
        "reference_unique_decoded_frames": len(set(reference_hashes)),
        "reference_role": "annotation_style_only_synthetic_values_do_not_copy",
        "source_shard": {
            "name": shard.name,
            "bytes": shard.stat().st_size,
            "sha256": sha256_file(shard),
        },
        "generator_sha256": sha256_file(Path(__file__)),
        "runtime": {
            "python": os.sys.version.split()[0],
            "tensorflow": tf.__version__,
            "tensorflow_datasets": tfds.__version__,
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "ffmpeg": subprocess.run(
                [shutil.which("ffmpeg"), "-version"], capture_output=True, text=True, check=True
            ).stdout.splitlines()[0],
        },
        "limitations": [
            "RLDS 1.0.0 does not expose Raw camera/control/robot timestamps.",
            "The one-step rule follows the released collection-loop order but is not a Raw physical-time alignment certificate.",
            "One shared p50/p90 threshold pair is calibrated from displayed absolute errors across all eight episode channels.",
            "The Reference contains synthetic example values and specifies annotation style only.",
            "The pilot metadata is not formal RV2V Metadata 1.0 because the local generator is not committed.",
        ],
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
