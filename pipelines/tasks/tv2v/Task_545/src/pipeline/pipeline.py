"""Task 545: deterministic RGB-window overlay pipeline.

The source release contains 41 RGB frames around each annotated center frame.
The task uses the original model context of five frames before the center and
four after it. Annotation labels are snapshots at the center frame; tracklets,
when present in the companion archive, provide stable boxes across the window.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import compute_sample_fingerprint, validate_metadata
from .config import (
    DATASET,
    FPS,
    PALETTE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    MAIN_SOURCE_URI,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    WINDOW_OFFSETS,
)


@dataclass(frozen=True)
class Player:
    box: tuple[int, int, int, int]
    action: str
    track_boxes: tuple[tuple[int, int, int, int], ...] | None = None


@dataclass(frozen=True)
class Sample:
    video_id: str
    center_frame: int
    frame_dir: Path
    group_action: str
    players: tuple[Player, ...]
    annotation_uri: str


def _box(values: Iterable[str]) -> tuple[int, int, int, int]:
    x, y, w, h = (max(0, int(float(v))) for v in values)
    return x, y, max(1, w), max(1, h)


def parse_annotation_line(line: str) -> tuple[int, str, list[Player]]:
    tokens = line.strip().split()
    if len(tokens) < 2:
        raise ValueError("annotation line needs a frame and group label")
    frame_token = Path(tokens[0]).stem
    center_frame = int(frame_token)
    group_action = tokens[1]
    remainder = tokens[2:]
    if len(remainder) % 5:
        raise ValueError(f"malformed player groups for frame {center_frame}")
    players = []
    for start in range(0, len(remainder), 5):
        players.append(Player(_box(remainder[start : start + 4]), remainder[start + 4]))
    return center_frame, group_action, players


def _sorted_jpegs(frame_dir: Path) -> list[Path]:
    return sorted(
        frame_dir.glob("*.jpg"),
        key=lambda p: (int(p.stem) if p.stem.isdigit() else 10**18, p.name),
    )


def discover_samples(raw_root: Path) -> list[Sample]:
    videos_root = raw_root / "videos"
    if not videos_root.is_dir():
        raise FileNotFoundError(f"expected extracted VolleyballDataset videos at {videos_root}")
    samples: list[Sample] = []
    for video_root in sorted(p for p in videos_root.iterdir() if p.is_dir()):
        annotation_path = video_root / "annotations.txt"
        if not annotation_path.is_file():
            continue
        for raw_line in annotation_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue
            center_frame, group_action, players = parse_annotation_line(raw_line)
            frame_dir = video_root / str(center_frame)
            samples.append(
                Sample(
                    video_id=video_root.name,
                    center_frame=center_frame,
                    frame_dir=frame_dir,
                    group_action=group_action,
                    players=tuple(sorted(players, key=lambda p: (p.box[0], p.box[1], p.box[2], p.box[3]))),
                    annotation_uri=str(annotation_path),
                )
            )
    return sorted(samples, key=lambda s: (s.video_id, s.center_frame))


def _read_tracklets(extra_root: Path | None, sample: Sample) -> list[tuple[str, tuple[tuple[int, int, int, int], ...]]]:
    if extra_root is None:
        return []
    candidates = (
        extra_root / sample.video_id / str(sample.center_frame) / "tracklets.txt",
        extra_root / "volleyball-extra" / sample.video_id / str(sample.center_frame) / "tracklets.txt",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        return []
    result = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        values = [value for field in fields[1:] for value in field.split()]
        if len(values) < 4 * 41 or len(values) % 4:
            continue
        try:
            boxes = tuple(_box(values[i : i + 4]) for i in range(0, len(values), 4))
        except ValueError:
            continue
        result.append((fields[0], boxes))
    return result


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def attach_tracklets(sample: Sample, extra_root: Path | None) -> Sample:
    tracks = _read_tracklets(extra_root, sample)
    if not tracks:
        return sample
    remaining = set(range(len(tracks)))
    aligned: list[Player] = []
    for player in sample.players:
        if not remaining:
            aligned.append(player)
            continue
        best = max(remaining, key=lambda i: _iou(player.box, tracks[i][1][20]))
        remaining.remove(best)
        aligned.append(Player(player.box, player.action, tracks[best][1]))
    return Sample(sample.video_id, sample.center_frame, sample.frame_dir, sample.group_action, tuple(aligned), sample.annotation_uri)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x = min(max(0, x), max(0, width - 1))
    y = min(max(0, y), max(0, height - 1))
    return x, y, min(w, width - x), min(h, height - y)


def _frame_boxes(sample: Sample, frame_index: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    result = []
    for player in sample.players:
        if player.track_boxes:
            track_index = 15 + frame_index
            raw = player.track_boxes[min(track_index, len(player.track_boxes) - 1)]
        else:
            raw = player.box
        result.append(_clamp_box(raw, width, height))
    return result


def _sync_scores(sample: Sample) -> list[float]:
    speeds: list[list[float]] = [[] for _ in WINDOW_OFFSETS]
    for player in sample.players:
        if not player.track_boxes:
            continue
        centers = [
            (b[0] + b[2] / 2, b[1] + b[3] / 2)
            for b in player.track_boxes[15:25]
        ]
        for i in range(len(centers)):
            if i == 0:
                speeds[i].append(0.0)
            else:
                speeds[i].append(math.dist(centers[i], centers[i - 1]))
    if not any(speeds):
        return [1.0] * len(WINDOW_OFFSETS)
    scores = []
    for values in speeds:
        if not values:
            scores.append(1.0)
            continue
        mean = float(np.mean(values))
        std = float(np.std(values))
        scores.append(max(0.0, min(1.0, 1.0 - std / (mean + 1.0))))
    return scores


def _render_frame(image: Image.Image, sample: Sample, frame_index: int, total: int) -> Image.Image:
    width, height = image.size
    canvas = image.convert("RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    players = _frame_boxes(sample, frame_index, width, height)
    label_font = _font(max(14, width // 70), bold=True)
    small_font = _font(max(12, width // 90), bold=True)

    group_text = f"GROUP  {sample.group_action}  |  CENTER-FRAME SNAPSHOT"
    bbox = draw.textbbox((0, 0), group_text, font=label_font)
    panel_w = bbox[2] - bbox[0] + 28
    draw.rectangle((14, 12, min(width - 14, panel_w), 50), fill=(0, 0, 0, 168))
    draw.text((28, 19), group_text, fill=(255, 255, 255, 255), font=label_font)

    for index, (player, box) in enumerate(zip(sample.players, players), start=1):
        color = PALETTE[(index - 1) % len(PALETTE)] + (245,)
        x, y, w, h = box
        draw.rectangle((x, y, x + w, y + h), outline=color, width=max(2, width // 320))
        identity = f"P{index:02d}  {player.action}  Δt=0f"
        text_box = draw.textbbox((0, 0), identity, font=small_font)
        tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
        ly = max(0, y - th - 6)
        draw.rectangle((x, ly, min(width, x + tw + 10), ly + th + 6), fill=(0, 0, 0, 180))
        draw.text((x + 5, ly + 3), identity, fill=color, font=small_font)

    panel_top = max(0, height - 104)
    panel_bottom = height - 8
    draw.rectangle((10, panel_top, width - 10, panel_bottom), fill=(0, 0, 0, 185))
    left, right = 26, width - 26
    timeline_y = panel_top + 31
    draw.rectangle((left, timeline_y - 2, right, timeline_y + 2), fill=(205, 211, 219, 230))
    cell_w = (right - left) / total
    for i in range(total):
        x0 = int(left + i * cell_w)
        x1 = int(left + (i + 1) * cell_w)
        color = PALETTE[i % len(PALETTE)] + (170,)
        draw.rectangle((x0, timeline_y - 8, max(x0 + 1, x1 - 1), timeline_y + 8), fill=color)
        tick = f"t={WINDOW_OFFSETS[i]:+d}"
        tick_box = draw.textbbox((0, 0), tick, font=_font(max(9, width // 140)))
        tick_width = tick_box[2] - tick_box[0]
        draw.text(
            (int((x0 + x1) / 2 - tick_width / 2), timeline_y + 11),
            tick,
            fill=(235, 238, 242, 255),
            font=_font(max(9, width // 140)),
        )
    marker_x = int(left + (frame_index + 0.5) * cell_w)
    draw.ellipse((marker_x - 5, timeline_y - 5, marker_x + 5, timeline_y + 5), fill=(255, 255, 255, 255))

    scores = _sync_scores(sample)
    graph_top, graph_bottom = panel_top + 49, panel_bottom - 18
    points = []
    for i, score in enumerate(scores):
        px = int(left + i * (right - left) / max(1, len(scores) - 1))
        py = int(graph_bottom - score * (graph_bottom - graph_top))
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=(102, 220, 205, 255), width=2)
    draw.text((left, graph_bottom + 1), "SYNC", fill=(170, 240, 230, 255), font=_font(max(10, width // 110), bold=True))
    delta = "0f" if sample.players else "n/a"
    draw.text((right - 125, graph_bottom + 1), f"ACTION Δ {delta}  |  t={WINDOW_OFFSETS[frame_index]:+d}f", fill=(240, 240, 240, 255), font=_font(max(10, width // 110), bold=True))
    return canvas.convert("RGB")


def _encode(frames: list[np.ndarray], output: Path, fps: float) -> None:
    if not frames:
        raise ValueError("cannot encode an empty clip")
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264rgb", "-crf", "0",
        "-preset", "medium", "-pix_fmt", "rgb24", str(output),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed while writing {output}")


def _metadata(sample: Sample, sample_id: str, pipeline_commit: str, width: int, height: int, count: int) -> dict:
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": "raw-annotation-windows",
            "sample_id": f"{sample.video_id}/{sample.center_frame}",
            "uri": MAIN_SOURCE_URI,
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": width, "height": height, "fps": FPS, "num_frames": count},
            "target": {"file": "target_video.mp4", "width": width, "height": height, "fps": FPS, "num_frames": count},
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": pipeline_commit},
        "optional": {
            "reference_used": False,
            "group_action_snapshot": sample.group_action,
            "player_count": len(sample.players),
            "player_actions_snapshot": [p.action for p in sample.players],
            "identity_policy": "deterministic left-to-right P01..Pn within clip; no source identity claim",
            "window_offsets_frames": list(WINDOW_OFFSETS),
            "annotation_timing": "official labels are center-frame snapshots; action delta is displayed as 0f observed snapshot delta",
            "fps_policy": "10.0 fps task normalization because source frame archive does not publish a video FPS; input and target are identical",
            "tracklet_policy": "companion volleyball-extra tracklets used when available, otherwise center boxes are held constant",
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=pipeline_commit, require_1_2=True)
    return metadata


def generate_sample(sample: Sample, output_root: Path, pipeline_commit: str, extra_root: Path | None, overwrite: bool = False) -> Path:
    sample = attach_tracklets(sample, extra_root)
    sample_id = f"volleyball_{sample.video_id}_{sample.center_frame}"
    sample_dir = output_root / sample_id
    expected_files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if sample_dir.exists() and not overwrite:
        actual_files = {path.name for path in sample_dir.iterdir() if path.is_file()}
        if actual_files == expected_files:
            metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
            validate_metadata(
                metadata,
                sample_id=sample_id,
                expected_commit=pipeline_commit,
                require_1_2=True,
            )
            return sample_dir
        raise FileExistsError(
            f"sample output exists but is incomplete or has extra files: {sample_dir}"
        )
    if sample_dir.exists() and overwrite:
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    source_frames = _sorted_jpegs(sample.frame_dir)
    if len(source_frames) != 41:
        raise FileNotFoundError(
            f"sample {sample.video_id}/{sample.center_frame} needs 41 source frames; found {len(source_frames)}"
        )
    selected = source_frames[15:25]
    images = [Image.open(path).convert("RGB") for path in selected]
    arrays = [np.asarray(image) for image in images]
    targets = [np.asarray(_render_frame(image, sample, i, len(images))) for i, image in enumerate(images)]
    _encode(arrays, sample_dir / "input_video.mp4", FPS)
    _encode(targets, sample_dir / "target_video.mp4", FPS)
    (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    metadata = _metadata(sample, sample_id, pipeline_commit, arrays[0].shape[1], arrays[0].shape[0], len(arrays))
    (sample_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sample_dir


def generate(raw_root: Path, output_root: Path, num_samples: int, pipeline_commit: str, overwrite: bool = False, candidate_indices: list[int] | None = None) -> dict:
    samples = discover_samples(raw_root)
    if candidate_indices is not None:
        if any(i < 1 or i > len(samples) for i in candidate_indices):
            raise ValueError("candidate index is outside the sorted census")
        selected = [samples[i - 1] for i in candidate_indices]
    else:
        selected = samples[:num_samples]
    extra_root = raw_root / "volleyball-extra"
    extra_root = extra_root if extra_root.is_dir() else None
    output_root.mkdir(parents=True, exist_ok=True)
    generated = [generate_sample(s, output_root, pipeline_commit, extra_root, overwrite) for s in selected]
    manifest = {
        "schema": "task-545-generation/1",
        "task_id": TASK_ID,
        "dataset": DATASET,
        "pipeline_commit": pipeline_commit,
        "raw_prefix": RAW_PREFIX,
        "census_count": len(samples),
        "selected_count": len(selected),
        "selected_sample_ids": [p.name for p in generated],
        "fps": FPS,
        "window_offsets_frames": list(WINDOW_OFFSETS),
    }
    (output_root / "generation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
