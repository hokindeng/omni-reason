from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .config import (
    FPS,
    HISTORY_FRAMES,
    MIN_VISIBLE_AREA_PIXELS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PEDESTRIAN_LABELS,
    STATE_COLORS,
)
from .geometry import Projection, project_center, project_cuboid
from .source import Candidate


@dataclass(frozen=True)
class RenderAudit:
    drawn_actor_frames: int
    distinct_tracks: int
    class_state_counts: dict[str, int]
    source_label_counts: dict[str, int]
    sibling_rows_merged: int

    def as_dict(self) -> dict[str, object]:
        return {
            "drawn_actor_frames": self.drawn_actor_frames,
            "distinct_tracks": self.distinct_tracks,
            "class_state_counts": dict(sorted(self.class_state_counts.items())),
            "source_label_counts": dict(sorted(self.source_label_counts.items())),
            "sibling_rows_merged": self.sibling_rows_merged,
        }


def _text(value: object) -> str:
    return str(value).strip() if value is not None and not pd.isna(value) else ""


def _optional_field(row: object, name: str) -> object | None:
    getter = getattr(row, "get", None)
    if callable(getter):
        return getter(name)
    try:
        return row[name]
    except (KeyError, TypeError):
        return None


def _physical_id(row: object) -> str:
    own = _text(row["uuid"])
    sibling = _text(row["cuboids.sibling_id"])
    return min(own, sibling) if sibling and sibling not in {"-", "None"} else own


def _class_state(row: object) -> str | None:
    label = _text(row["label"])
    if label not in PEDESTRIAN_LABELS:
        return None
    behavior = _text(_optional_field(row, "attributes.pedestrian_behavior")).lower()
    if behavior not in {"walking", "standing", "sitting", "lying"}:
        return None
    return f"pedestrian:{behavior}"


def _scale_intrinsics(
    source: dict[str, object], source_width: int, source_height: int
) -> dict[str, float]:
    return {
        "fx": float(source["fx"]) * OUTPUT_WIDTH / source_width,
        "fy": float(source["fy"]) * OUTPUT_HEIGHT / source_height,
        "cx": float(source["cx"]) * OUTPUT_WIDTH / source_width,
        "cy": float(source["cy"]) * OUTPUT_HEIGHT / source_height,
    }


def _load_frame_rows(path: Path) -> pd.DataFrame:
    frame = pd.read_pickle(path)
    required = {
        "uuid",
        "label",
        "yaw",
        "position.x",
        "position.y",
        "position.z",
        "dimensions.x",
        "dimensions.y",
        "dimensions.z",
        "cuboids.sibling_id",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"PandaSet cuboid schema drift: {sorted(missing)}")
    # PandaSet omits a class-specific attribute column from frames in which no
    # cuboid uses that attribute. Normalize those documented sparse columns;
    # _class_state omits a relevant row whose own required class attribute is
    # unexpectedly blank instead of inventing a state.
    for column in ("attributes.pedestrian_behavior",):
        if column not in frame.columns:
            frame[column] = ""
    return frame


def build_frames(
    candidate: Candidate,
) -> tuple[list[np.ndarray], list[np.ndarray], RenderAudit]:
    camera_root = candidate.sequence_root / "camera" / "front_camera"
    poses = json.loads((camera_root / "poses.json").read_text(encoding="utf-8"))
    source_intrinsics = json.loads(
        (camera_root / "intrinsics.json").read_text(encoding="utf-8")
    )
    input_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    history: dict[str, deque[tuple[int, np.ndarray]]] = defaultdict(
        lambda: deque(maxlen=HISTORY_FRAMES)
    )
    all_tracks: set[str] = set()
    state_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    sibling_merged = 0
    drawn = 0
    for local_index, frame_index in enumerate(
        range(candidate.window_start, candidate.window_stop)
    ):
        with Image.open(camera_root / f"{frame_index:02d}.jpg") as source_image:
            source_rgb = source_image.convert("RGB")
            source_width, source_height = source_rgb.size
            input_image = source_rgb.resize(
                (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS
            )
            input_frames.append(np.asarray(input_image, dtype=np.uint8).copy())
        intrinsics = _scale_intrinsics(source_intrinsics, source_width, source_height)
        pose = poses[frame_index]
        rows = _load_frame_rows(
            candidate.sequence_root
            / "annotations"
            / "cuboids"
            / f"{frame_index:02d}.pkl.gz"
        )
        grouped: dict[str, list[tuple[object, Projection, str]]] = defaultdict(list)
        for _, row in rows.iterrows():
            class_state = _class_state(row)
            if class_state is None:
                continue
            projection = project_cuboid(
                row, pose, intrinsics, width=OUTPUT_WIDTH, height=OUTPUT_HEIGHT
            )
            if projection is None or projection.area < MIN_VISIBLE_AREA_PIXELS:
                continue
            grouped[_physical_id(row)].append((row, projection, class_state))
        canvas = Image.new("RGB", (OUTPUT_WIDTH, OUTPUT_HEIGHT), (0, 0, 0))
        selected: list[tuple[str, object, Projection, str]] = []
        for physical_id, choices in grouped.items():
            if len(choices) > 1:
                sibling_merged += len(choices) - 1
            row, projection, class_state = max(choices, key=lambda item: item[1].area)
            selected.append((physical_id, row, projection, class_state))
        # Far objects first; near boxes and trajectories remain legible.
        selected.sort(key=lambda item: (-item[2].depth, item[0]))
        visible_ids = {item[0] for item in selected}
        for track_id in list(history):
            while (
                history[track_id]
                and local_index - history[track_id][0][0] >= HISTORY_FRAMES
            ):
                history[track_id].popleft()
            if history[track_id] and local_index - history[track_id][-1][0] > 2:
                history[track_id].clear()
            if not history[track_id] and track_id not in visible_ids:
                del history[track_id]
        for physical_id, row, projection, class_state in selected:
            center_world = np.asarray(
                [row["position.x"], row["position.y"], row["position.z"]],
                dtype=np.float64,
            )
            history[physical_id].append((local_index, center_world))
            all_tracks.add(physical_id)
            state_counts[class_state] += 1
            label_counts[_text(row["label"])] += 1
            drawn += 1
            color = STATE_COLORS[class_state]
            overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.polygon(projection.polygon, fill=(*color, 72))
            canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert(
                "RGB"
            )
            draw = ImageDraw.Draw(canvas)
            for start, stop in projection.edges:
                draw.line((start, stop), fill=color, width=4)
            trail: list[tuple[float, float]] = []
            previous_index: int | None = None
            for history_index, history_center in history[physical_id]:
                point = project_center(
                    history_center,
                    pose,
                    intrinsics,
                    width=OUTPUT_WIDTH,
                    height=OUTPUT_HEIGHT,
                )
                if point is None or (
                    previous_index is not None and history_index != previous_index + 1
                ):
                    if len(trail) >= 2:
                        draw.line(trail, fill=color, width=5, joint="curve")
                    trail = []
                if point is not None:
                    trail.append(point)
                previous_index = history_index
            if len(trail) >= 2:
                draw.line(trail, fill=color, width=5, joint="curve")
            if projection.center is not None:
                x, y = projection.center
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        target_frames.append(np.asarray(canvas, dtype=np.uint8).copy())
    return (
        input_frames,
        target_frames,
        RenderAudit(
            drawn,
            len(all_tracks),
            dict(state_counts),
            dict(label_counts),
            sibling_merged,
        ),
    )


def encode_rgb_frames(frames: list[np.ndarray], destination: Path, *, crf: int) -> None:
    if not frames:
        raise ValueError("cannot encode an empty frame list")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    height, width, channels = frames[0].shape
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "medium",
        "-threads",
        "1",
        "-g",
        "10",
        "-bf",
        "0",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stderr is not None
    try:
        for frame in frames:
            if frame.shape != (height, width, channels) or frame.dtype != np.uint8:
                raise ValueError("all frames must share uint8 RGB geometry")
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        diagnostic = process.stderr.read().decode(errors="replace")
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code:
        raise RuntimeError(f"ffmpeg failed: {diagnostic.strip()}")
