"""Exact annotated-frame extraction and deterministic H.264 media helpers."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg
from PIL import Image

from .config import (
    EXPECTED_VIDEO_ARCHIVE_MEMBERS,
    OUTPUT_FPS,
    RELATION_PANEL_HEIGHT,
    VIDEO_CODEC,
    VIDEO_CRF,
    VIDEO_PIXEL_FORMAT,
    VIDEO_PRESET,
)


def video_members(archive_path: Path) -> dict[str, str]:
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".mp4")]
    if len(members) != EXPECTED_VIDEO_ARCHIVE_MEMBERS:
        raise ValueError("Charades video archive member count differs from pinned Raw")
    result: dict[str, str] = {}
    for name in members:
        filename = Path(name).name
        if filename in result:
            raise ValueError(
                f"duplicate Charades video filename in archive: {filename}"
            )
        result[filename] = name
    return result


def extract_source_video(
    archive_path: Path, member_name: str, destination: Path
) -> None:
    if destination.exists():
        raise ValueError(f"refusing to overwrite temporary source video: {destination}")
    with zipfile.ZipFile(archive_path) as archive, archive.open(member_name) as source:
        with destination.open("xb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    if destination.stat().st_size <= 0:
        raise ValueError(f"empty source video extracted from archive: {member_name}")


def extract_annotated_frames(
    video_path: Path,
    frame_numbers: list[int],
    output_dir: Path,
) -> list[Path]:
    if not frame_numbers or frame_numbers != sorted(set(frame_numbers)):
        raise ValueError(
            "annotated frame numbers must be non-empty, unique, and increasing"
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    expression = "+".join(f"eq(n\\,{number - 1})" for number in frame_numbers)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select={expression}",
        "-vsync",
        "0",
        "-start_number",
        "0",
        str(output_dir / "%06d.png"),
    ]
    subprocess.run(command, check=True)
    paths = sorted(output_dir.glob("*.png"))
    if len(paths) != len(frame_numbers):
        raise ValueError(
            f"decoded {len(paths)} frames but expected {len(frame_numbers)} annotated frames"
        )
    expected_names = [f"{index:06d}.png" for index in range(len(frame_numbers))]
    if [path.name for path in paths] != expected_names:
        raise ValueError("ffmpeg annotated-frame sequence is not continuous")
    dimensions: set[tuple[int, int]] = set()
    for path in paths:
        with Image.open(path) as image:
            dimensions.add(image.size)
    if len(dimensions) != 1:
        raise ValueError("decoded source frames have inconsistent dimensions")
    width, height = next(iter(dimensions))
    if width % 2 or height % 2:
        raise ValueError(
            "Task_356 requires even source dimensions for yuv420p without resize"
        )
    return paths


def encode_frames(frame_paths: list[Path], destination: Path) -> None:
    if not frame_paths:
        raise ValueError("cannot encode an empty frame sequence")
    if destination.exists():
        raise ValueError(f"refusing to overwrite video: {destination}")
    expected = [
        f"{index:06d}{frame_paths[0].suffix}" for index in range(len(frame_paths))
    ]
    if [path.name for path in frame_paths] != expected:
        raise ValueError("frame sequence must use continuous zero-based names")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(OUTPUT_FPS),
        "-i",
        str(frame_paths[0].parent / f"%06d{frame_paths[0].suffix}"),
        "-an",
        "-c:v",
        VIDEO_CODEC,
        "-preset",
        VIDEO_PRESET,
        "-crf",
        str(VIDEO_CRF),
        "-pix_fmt",
        VIDEO_PIXEL_FORMAT,
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    subprocess.run(command, check=True)


def probe_video(path: Path) -> dict[str, int | float]:
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        metadata = reader.get_meta_data()
        size = metadata.get("size")
        if not isinstance(size, tuple) or len(size) != 2:
            raise ValueError(f"video has no valid geometry: {path}")
        width, height = (int(size[0]), int(size[1]))
        fps = float(metadata["fps"])
        num_frames = int(reader.count_frames())
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"invalid decoded media result: {path}") from error
    finally:
        reader.close()
    if min(width, height, fps, num_frames) <= 0:
        raise ValueError(f"non-positive media property: {path}")
    return {"width": width, "height": height, "fps": fps, "num_frames": num_frames}


def validate_media_pair(
    input_path: Path, target_path: Path, expected_frames: int
) -> dict[str, Any]:
    input_media = probe_video(input_path)
    target_media = probe_video(target_path)
    if input_media["fps"] != OUTPUT_FPS or target_media["fps"] != OUTPUT_FPS:
        raise ValueError(
            "Input or Target FPS differs from the frozen display rate"
        )
    if (
        input_media["num_frames"] != expected_frames
        or target_media["num_frames"] != expected_frames
    ):
        raise ValueError("Input or Target frame count differs from the annotated sequence")
    if target_media["width"] != input_media["width"]:
        raise ValueError("Target width must preserve the complete Input width")
    if target_media["height"] != input_media["height"] + RELATION_PANEL_HEIGHT:
        raise ValueError("Target height must equal Input height plus the top relation panel")
    return {"input": dict(input_media), "target": dict(target_media)}
