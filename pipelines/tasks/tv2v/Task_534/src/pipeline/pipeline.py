"""Deterministic PDEArena shallow-water rollout renderer."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import compute_sample_fingerprint, validate_metadata

TASK_ID = "Task_534"
TASK_NAME = "global_shallow_water_height_anomaly_rollout_forecasting"
UPSTREAM_REVISION = "c4557b2eae797dd8c339200ce03aeefe3c397176"
INPUT_FRAMES = 16
TARGET_FRAMES = 32
TOTAL_FRAMES = INPUT_FRAMES + TARGET_FRAMES
WIDTH = 768
HEIGHT = 432
FPS = 4.0
PIPELINE_VERSION = "0.1.0"
SCALE_PERCENTILE = 99.5
CANONICAL_FILES = ["input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _read_source(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        required = {"pres", "time", "lat", "lon"}
        missing = sorted(required.difference(handle.keys()))
        if missing:
            raise ValueError(f"source is missing required variables: {missing}")
        field = np.asarray(handle["pres"], dtype=np.float32)
        time = np.asarray(handle["time"])
        lat = np.asarray(handle["lat"], dtype=np.float64)
        lon = np.asarray(handle["lon"], dtype=np.float64)
        long_name = _decode_attr(handle["pres"].attrs.get("long_name", ""))
        units = _decode_attr(handle["pres"].attrs.get("units", ""))
    if field.ndim != 3 or field.shape[0] < TOTAL_FRAMES:
        raise ValueError("pres must be time x latitude x longitude with at least 48 frames")
    if field.shape[1:] != (lat.size, lon.size) or time.size != field.shape[0]:
        raise ValueError("source coordinate dimensions do not match pres")
    if long_name != "interface displacement" or units != "m":
        raise ValueError("pres metadata must be interface displacement in metres")
    if not all(np.isfinite(value).all() for value in (field, time, lat, lon)):
        raise ValueError("source contains non-finite values")
    if not np.all(np.diff(time) > 0):
        raise ValueError("source time must be strictly increasing")
    return field, time, lat, lon


def _display_order(lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wrapped = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(wrapped, kind="stable")
    return order, wrapped[order]


def _diverging_rgb(field: np.ndarray, scale: float) -> np.ndarray:
    value = np.clip(field / scale, -1.0, 1.0)
    white = np.array([245.0, 245.0, 240.0], dtype=np.float32)
    blue = np.array([24.0, 60.0, 170.0], dtype=np.float32)
    red = np.array([190.0, 25.0, 35.0], dtype=np.float32)
    amount = np.abs(value)[..., None]
    endpoint = np.where((value >= 0)[..., None], red, blue)
    return np.rint(white + amount * (endpoint - white)).astype(np.uint8)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("Arial.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _render_frame(
    field: np.ndarray,
    *,
    scale: float,
    hour: int,
    source_index: int,
    split: str,
    seed: int,
    run: int,
) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (10, 15, 26))
    map_image = Image.fromarray(_diverging_rgb(field, scale), mode="RGB")
    map_image = map_image.resize((720, 360), Image.Resampling.NEAREST)
    canvas.paste(map_image, (24, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 8),
        f"GLOBAL SHALLOW-WATER HEIGHT ANOMALY | t={hour:03d} h | source frame {source_index:02d}",
        font=_font(16),
        fill=(242, 246, 255),
    )
    draw.text(
        (744, 8),
        f"{split} seed={seed} run={run:04d}",
        font=_font(13),
        fill=(188, 202, 225),
        anchor="ra",
    )
    for x in range(200, 568):
        normalized = (x - 200) / 367.0 * 2.0 - 1.0
        color = tuple(int(v) for v in _diverging_rgb(np.array([[normalized * scale]]), scale)[0, 0])
        draw.line((x, 403, x, 414), fill=color)
    draw.rectangle((199, 402, 568, 415), outline=(225, 230, 240), width=1)
    draw.text((192, 417), f"-{scale:.2f} m", font=_font(12), fill=(225, 230, 240), anchor="ma")
    draw.text((384, 417), "0 m", font=_font(12), fill=(225, 230, 240), anchor="ma")
    draw.text((576, 417), f"+{scale:.2f} m", font=_font(12), fill=(225, 230, 240), anchor="ma")
    draw.text((24, 405), "180°W", font=_font(12), fill=(225, 230, 240))
    draw.text((744, 405), "180°E", font=_font(12), fill=(225, 230, 240), anchor="ra")
    return canvas


def _encode(frame_pattern: Path, output: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-framerate", str(FPS),
            "-i", str(frame_pattern), "-an", "-c:v", "libx264",
            "-profile:v", "high", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-threads", "1", "-map_metadata", "-1",
            "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def _probe_video(path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries",
            "stream=codec_name,codec_tag_string,pix_fmt,width,height,nb_read_frames",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    return streams[0]


def _validate_existing_sample(
    sample_dir: Path,
    *,
    expected_metadata: dict[str, object],
    expected_prompt: str,
    expected_commit: str,
) -> None:
    if not sample_dir.is_dir() or sample_dir.is_symlink():
        raise ValueError(f"existing sample path is not a regular directory: {sample_dir}")
    names = sorted(path.name for path in sample_dir.iterdir())
    if names != CANONICAL_FILES:
        raise ValueError(f"existing sample does not contain exactly four canonical files: {sample_dir}")
    for path in sample_dir.iterdir():
        if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
            raise ValueError(f"existing sample contains an invalid file: {path}")
    observed_metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        observed_metadata,
        sample_id=str(expected_metadata["sample_id"]),
        expected_commit=expected_commit,
    )
    if observed_metadata != expected_metadata:
        raise ValueError(f"existing sample metadata differs from requested generation: {sample_dir}")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
        raise ValueError(f"existing sample prompt differs from requested generation: {sample_dir}")
    for role, frames in (("input", INPUT_FRAMES), ("target", TARGET_FRAMES)):
        expected_probe = {
            "codec_name": "h264",
            "codec_tag_string": "avc1",
            "pix_fmt": "yuv420p",
            "width": WIDTH,
            "height": HEIGHT,
            "nb_read_frames": str(frames),
        }
        if _probe_video(sample_dir / f"{role}_video.mp4") != expected_probe:
            raise ValueError(f"existing {role} video differs from the media contract: {sample_dir}")


def generate_sample(
    *,
    source_file: Path,
    split: str,
    seed: int,
    run: int,
    sample_number: int,
    output_root: Path,
    source_uri: str,
    source_sha256: str,
    commit: str,
) -> Path:
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be train, valid, or test")
    if sample_number < 1 or seed < 0 or run < 0:
        raise ValueError("sample number must be positive and seed/run non-negative")
    observed_sha256 = _sha256(source_file)
    if observed_sha256 != source_sha256:
        raise ValueError("source SHA-256 mismatch")
    field, time, _lat, lon = _read_source(source_file)
    source_shape = list(map(int, field.shape))
    field = field[:TOTAL_FRAMES]
    time = time[:TOTAL_FRAMES]
    order, display_lon = _display_order(lon)
    field = field[:, :, order]
    scale = float(np.percentile(np.abs(field[:INPUT_FRAMES]), SCALE_PERCENTILE))
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.0
    target_saturation = float(np.mean(np.abs(field[INPUT_FRAMES:]) > scale))

    sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_number:09d}"
    prompt = (
        "Given the first 16 frames of this global shallow-water free-surface height "
        "anomaly trajectory, forecast the immediately following 32 frames. Preserve "
        "the latitude-longitude layout, temporal cadence, and the fixed input-derived "
        f"blue-white-red scale from -{scale:.2f} m to +{scale:.2f} m shown in the video.\n"
    )
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "pdearena/ShallowWater-2D",
            "split": split,
            "sample_id": f"{split}/seed={seed}/run{run:04d}",
            "uri": source_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": INPUT_FRAMES},
            "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": TARGET_FRAMES},
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "upstream_revision": UPSTREAM_REVISION,
            "source_sha256": source_sha256,
            "source_variable": "pres",
            "source_long_name": "interface displacement",
            "source_units": "m",
            "source_shape": source_shape,
            "input_source_indices": [0, INPUT_FRAMES - 1],
            "target_source_indices": [INPUT_FRAMES, TOTAL_FRAMES - 1],
            "input_hours": [int(value) for value in time[:INPUT_FRAMES]],
            "target_hours": [int(value) for value in time[INPUT_FRAMES:]],
            "display_longitude_range_degrees": [float(display_lon[0]), float(display_lon[-1])],
            "input_scale_percentile": SCALE_PERCENTILE,
            "symmetric_scale_abs_metres": scale,
            "target_saturation_fraction": target_saturation,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit)

    output_root.mkdir(parents=True, exist_ok=True)
    sample_dir = output_root / sample_id
    if sample_dir.exists():
        _validate_existing_sample(
            sample_dir,
            expected_metadata=metadata,
            expected_prompt=prompt,
            expected_commit=commit,
        )
        return sample_dir
    work = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root))
    try:
        frames = work / "frames"
        frames.mkdir()
        for index in range(TOTAL_FRAMES):
            rendered = _render_frame(
                field[index], scale=scale, hour=int(time[index]), source_index=index,
                split=split, seed=seed, run=run,
            )
            role = "input" if index < INPUT_FRAMES else "target"
            role_index = index if role == "input" else index - INPUT_FRAMES
            rendered.save(frames / f"{role}-{role_index:04d}.png")
        _encode(frames / "input-%04d.png", work / "input_video.mp4")
        _encode(frames / "target-%04d.png", work / "target_video.mp4")
        (work / "prompt.txt").write_text(prompt, encoding="utf-8")
        (work / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(frames)
        if sorted(path.name for path in work.iterdir()) != CANONICAL_FILES:
            raise ValueError("sample does not contain exactly four canonical files")
        work.replace(sample_dir)
        return sample_dir
    finally:
        if work.exists():
            shutil.rmtree(work)
