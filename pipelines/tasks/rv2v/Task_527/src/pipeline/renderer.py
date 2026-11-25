"""Render one exact Input/Target pair from official annotations."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
from PIL import Image, ImageDraw, ImageFont

from core.base import Annotation


COLORS = {
    "Black-headed Gull": "#E41A1C",
    "Black-winged Stilt": "#377EB8",
    "Eurasian Coot": "#4DAF4A",
    "Eurasian Magpie": "#984EA3",
    "Eurasian Moorhen": "#FF7F00",
    "Gadwall": "#A65628",
    "Glossy Ibis": "#F781BF",
    "Little Ringed Plover": "#999999",
    "Mallard": "#66C2A5",
    "Northern Shoveler": "#FC8D62",
    "Squacco Heron": "#8DA0CB",
    "White Wagtail": "#E78AC3",
    "Yellow-legged Gull": "#A6D854",
}


def _fps(stream: av.video.stream.VideoStream) -> float:
    rate = stream.average_rate or stream.base_rate
    if rate is None or float(rate) <= 0:
        raise ValueError("source video has no positive native FPS")
    return float(rate)


def _encode(frames: list[Any], output: Path, fps: float, width: int, height: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(output), "w") as container:
        # Browser-compatible deterministic MP4: H.264/AVC with 4:2:0 pixels.
        # The frame list, native rate, and overlay pixels are unchanged.
        stream = container.add_stream(
            "libx264",
            rate=Fraction(str(fps)),
            options={"preset": "medium", "crf": "18"},
        )
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for image in frames:
            frame = av.VideoFrame.from_image(image)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _asset_inventory(reference_root: Path) -> list[dict[str, Any]]:
    assets: list[dict[str, Any]] = []
    for path in sorted(p for p in reference_root.rglob("*") if p.is_file()):
        rel = path.relative_to(reference_root.parent).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        props: dict[str, Any] = {}
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            with Image.open(path) as image:
                props = {"width": image.width, "height": image.height}
        assets.append({
            "path": rel,
            "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "bytes": path.stat().st_size,
            "sha256": digest,
            "properties": props,
        })
    if not assets:
        raise ValueError("shared Reference directory is empty")
    return assets


def _draw_target(image, boxes: list[Annotation]):
    draw = ImageDraw.Draw(image)
    line_width = max(4, image.width // 300)
    font = ImageFont.load_default(size=max(30, image.width // 50))
    for box in boxes:
        color = COLORS.get(box.species, "#FFFFFF")
        xy = (round(box.x1), round(box.y1), round(box.x2), round(box.y2))
        draw.rectangle(xy, outline=color, width=line_width)
        label = box.species
        bbox = draw.textbbox((xy[0], max(0, xy[1] - font.size - 12)), label, font=font)
        bbox = (bbox[0] - 6, bbox[1] - 6, bbox[2] + 6, bbox[3] + 6)
        draw.rectangle(bbox, fill=color)
        draw.text((bbox[0] + 6, bbox[1] + 6), label, fill="#000000", font=font)
    return image


def render_sample(
    *,
    video_path: str | Path,
    output_root: str | Path,
    sample_id: str,
    source_sample_id: str,
    split: str,
    start_frame: int,
    annotations: dict[tuple[str, int], list[Annotation]],
    video_id: str,
    reference_source: str | Path,
    commit: str,
    frame_count: int = 81,
    stride: int = 81,
) -> Path:
    """Create one sample; existing samples are never overwritten."""
    sample_root = Path(output_root) / sample_id
    if sample_root.exists():
        raise FileExistsError(f"refusing to overwrite {sample_root}")
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = _fps(stream)
        decoded = []
        for index, frame in enumerate(container.decode(stream)):
            if index < start_frame:
                continue
            if len(decoded) == frame_count:
                break
            decoded.append(frame.to_image().convert("RGB"))
    if len(decoded) != frame_count:
        raise ValueError(f"source video does not contain a complete {frame_count}-frame window")
    width, height = decoded[0].size
    target = []
    for offset, image in enumerate(decoded):
        frame_boxes = annotations.get((video_id, start_frame + offset), [])
        if any(not (0 <= b.x1 < b.x2 <= width and 0 <= b.y1 < b.y2 <= height) for b in frame_boxes):
            raise ValueError("window contains an out-of-bounds official bbox")
        target.append(_draw_target(image.copy(), frame_boxes))
    sample_root.mkdir(parents=True)
    try:
        _encode(decoded, sample_root / "input_video.mp4", fps, width, height)
        _encode(target, sample_root / "target_video.mp4", fps, width, height)
        (sample_root / "prompt.txt").write_text(
            "Use the shared visual guide to localize every guide species in this wetland video.",
            encoding="utf-8",
        )
        shutil.copytree(reference_source, sample_root / "reference")
        assets = _asset_inventory(sample_root / "reference")
        metadata = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": "Task_527", "name": "wetland_bird_species_localization_visualization", "modality": "rv2v"},
            "source": {"dataset": "Visual WetlandBirds Dataset", "split": split, "sample_id": source_sample_id, "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_527_wetland_bird_species_localization_visualization_data-pipeline/"},
            "media": {
                "input": {"file": "input_video.mp4", "width": width, "height": height, "fps": fps, "num_frames": frame_count},
                "target": {"file": "target_video.mp4", "width": width, "height": height, "fps": fps, "num_frames": frame_count},
            },
            "reference": {"directory": "reference", "assets": assets},
            "pipeline": {"name": "task527_species_bbox_overlay", "version": "0.1.0", "commit": commit},
            "optional": {"window_start_frame": start_frame, "window_length": frame_count, "stride": stride, "species": sorted({b.species for f in range(start_frame, start_frame + frame_count) for b in annotations.get((video_id, f), [])}), "instance_tracking": False, "shared_reference": True},
        }
        identity = {k: metadata[k] for k in ("task", "source", "reference", "optional")}
        metadata["identity"] = {"sample_fingerprint": hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
        (sample_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(sample_root, ignore_errors=True)
        raise
    return sample_root
