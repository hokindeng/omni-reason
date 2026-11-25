"""Render deterministic Digital Typhoon Input/Target video pairs."""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import compute_sample_fingerprint, validate_metadata

TASK_ID = "Task_533"
TASK_NAME = "digital_typhoon_intensity_track_visualization"
PIPELINE_VERSION = "0.2.0"
FPS = 2
PROMPT = (
    "Visualize the tropical cyclone's observed center track and intensity over time. "
    "Preserve the infrared satellite sequence and add the timestamp, center latitude and "
    "longitude, central pressure, maximum wind speed, and observed strengthening or "
    "weakening trend from the publisher metadata."
)


def _load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row.get("file_1", "").strip()]


def _frame(path: Path) -> Image.Image:
    with h5py.File(path, "r") as handle:
        kelvin = np.asarray(handle["Infrared"], dtype=np.float32)
    normalized = np.clip((kelvin - 180.0) / 130.0, 0.0, 1.0)
    pixels = np.rint((1.0 - normalized) * 255.0).astype(np.uint8)
    return Image.fromarray(pixels).convert("RGB")


def _trend(rows: list[dict[str, str]], index: int) -> str:
    if index == 0:
        return "baseline"
    delta = float(rows[index]["pressure"]) - float(rows[index - 1]["pressure"])
    return "strengthening" if delta < 0 else "weakening" if delta > 0 else "steady"


def _coordinate(value: str, positive: str, negative: str) -> str:
    coordinate = float(value)
    hemisphere = positive if coordinate >= 0 else negative
    return f"{abs(coordinate):.2f} {hemisphere}"


def _track(rows: list[dict[str, str]]) -> list[tuple[int, int]]:
    latitudes = [float(row["lat"]) for row in rows]
    longitudes = [float(row["lng"]) for row in rows]
    latitude_span = max(latitudes) - min(latitudes)
    longitude_span = max(longitudes) - min(longitudes)

    def scale(value: float, minimum: float, span: float, low: int, high: int) -> int:
        fraction = 0.5 if span == 0 else (value - minimum) / span
        return round(low + fraction * (high - low))

    return [
        (
            scale(longitude, min(longitudes), longitude_span, 548, 748),
            scale(latitude, min(latitudes), latitude_span, 480, 390),
        )
        for latitude, longitude in zip(latitudes, longitudes, strict=True)
    ]


def _encode(frame_pattern: Path, output: Path, width: int) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-framerate", str(FPS),
            "-i", str(frame_pattern), "-vf", f"scale={width}:512:flags=neighbor",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def generate_window(
    *, source_root: Path, storm_id: str, start: int, length: int,
    sample_number: int, output_root: Path, source_uri: str, commit: str,
    basin: str = "WP", split: str = "gate-b",
) -> Path:
    if basin not in {"WP", "AU"}:
        raise ValueError(f"unsupported basin: {basin}")
    if not split.strip():
        raise ValueError("split must not be empty")
    rows = _load_rows(source_root / basin / "metadata" / f"{storm_id}.csv")
    rows = rows[start : start + length]
    if len(rows) != length:
        raise ValueError("requested window is incomplete")
    sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_number:09d}"
    sample_dir = output_root / sample_id
    if sample_dir.exists():
        raise FileExistsError(sample_dir)
    sample_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="task533-") as tmp:
        tmp_path = Path(tmp)
        for index, row in enumerate(rows):
            image_path = source_root / basin / "image" / storm_id / row["file_1"]
            image = _frame(image_path)
            image.save(tmp_path / f"input-{index:04d}.png")
            target = Image.new("RGB", (768, 512), (12, 18, 28))
            target.paste(image, (0, 0))
            draw = ImageDraw.Draw(target)
            font = ImageFont.load_default(size=18)
            timestamp = f'{row["year"]}-{int(row["month"]):02d}-{int(row["day"]):02d} {int(row["hour"]):02d}:00 UTC'
            fields = [
                "DIGITAL TYPHOON V2", f"Storm: {storm_id}", timestamp,
                f'Center: {_coordinate(row["lat"], "N", "S")}',
                f'        {_coordinate(row["lng"], "E", "W")}',
                f'Pressure: {float(row["pressure"]):.0f} hPa',
                f'Max wind: {float(row["wind"]):.0f} kt', f'Trend: {_trend(rows, index)}',
            ]
            y = 28
            for text in fields:
                draw.text((532, y), text, font=font, fill=(238, 244, 255))
                y += 42
            track = _track(rows)[: index + 1]
            if len(track) > 1:
                draw.line(track, fill=(255, 193, 7), width=3)
            draw.ellipse((track[-1][0]-4, track[-1][1]-4, track[-1][0]+4, track[-1][1]+4), fill=(255, 82, 82))
            target.save(tmp_path / f"target-{index:04d}.png")
        _encode(tmp_path / "input-%04d.png", sample_dir / "input_video.mp4", 512)
        _encode(tmp_path / "target-%04d.png", sample_dir / "target_video.mp4", 768)
    (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    optional = {
        "basin": basin, "storm_id": storm_id, "window_start": start,
        "window_length": length, "first_source_file": rows[0]["file_1"],
        "last_source_file": rows[-1]["file_1"], "temperature_scale_kelvin": [180.0, 310.0],
    }
    metadata = {
        "schema_version": "1.2", "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": "Digital Typhoon Dataset V2", "split": split,
                   "sample_id": f"{basin}-{storm_id}-{start:04d}-{length}", "uri": source_uri},
        "media": {
            "input": {"file": "input_video.mp4", "width": 512, "height": 512, "fps": float(FPS), "num_frames": length},
            "target": {"file": "target_video.mp4", "width": 768, "height": 512, "fps": float(FPS), "num_frames": length},
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional, "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    (sample_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return sample_dir
