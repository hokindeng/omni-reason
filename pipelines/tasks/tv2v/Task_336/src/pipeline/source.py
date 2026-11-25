from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from .config import WINDOW_FRAMES, WINDOW_STRIDE


def natural_key(value: str) -> tuple[Any, ...]:
    return tuple(int(x) if x.isdigit() else x.casefold() for x in re.split(r"(\d+)", value))


@dataclass(frozen=True)
class Candidate:
    index: int
    video_id: str
    object_id: int
    start: int
    frame_names: tuple[str, ...]
    first_frame_pixels: int

    @property
    def sample_id(self) -> str:
        return f"Task_336_mask-guided_video_object_segmentation_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"{self.video_id}:{self.object_id}:{self.start}:{self.start + WINDOW_FRAMES - 1}"


class MOSESource:
    def __init__(self, raw_root: Path, meta_json: Path):
        self.raw_root = raw_root
        payload = json.loads(meta_json.read_text(encoding="utf-8"))
        self.videos = payload.get("videos", payload)
        if not isinstance(self.videos, dict):
            raise ValueError("meta_train.json must contain a video mapping")

    def rgb_path(self, video_id: str, frame_name: str) -> Path:
        return self.raw_root / "JPEGImages" / video_id / f"{frame_name}.jpg"

    def annotation_path(self, video_id: str, frame_name: str) -> Path:
        return self.raw_root / "Annotations" / video_id / f"{frame_name}.png"

    @staticmethod
    def _object_ids(record: dict[str, Any]) -> tuple[int, ...]:
        objects = record.get("objects", [])
        values = objects.keys() if isinstance(objects, dict) else objects
        ids = []
        for value in values:
            if isinstance(value, dict):
                value = value.get("id", value.get("object_id"))
            ids.append(int(value))
        return tuple(sorted(set(ids)))

    @staticmethod
    def _label_histogram(image: Image.Image) -> list[int]:
        if image.mode in {"P", "L"}:
            return image.histogram()
        counts = [0] * 256
        for value in image.getdata():
            label = int(value)
            if not 0 <= label < len(counts):
                raise ValueError(f"unsupported annotation label {label}")
            counts[label] += 1
        return counts

    def inventory(self) -> tuple[Candidate, ...]:
        provisional: list[tuple[str, int, int, tuple[str, ...], int]] = []
        for video_id in sorted(self.videos, key=natural_key):
            record = self.videos[video_id]
            frames = tuple(Path(str(x)).stem for x in record.get("frames", []))
            if len(frames) < WINDOW_FRAMES:
                continue
            object_ids = self._object_ids(record)
            if any(not 0 <= object_id < 256 for object_id in object_ids):
                raise ValueError(f"unsupported object ID in {video_id}: {object_ids}")
            pixel_counts = {object_id: [0] * len(frames) for object_id in object_ids}
            complete = True
            for frame_index, name in enumerate(frames):
                annotation_path = self.annotation_path(video_id, name)
                if not annotation_path.is_file() or not self.rgb_path(video_id, name).is_file():
                    complete = False
                    break
                with Image.open(annotation_path) as image:
                    image.load()
                    counts = self._label_histogram(image)
                for object_id in object_ids:
                    pixel_counts[object_id][frame_index] = counts[object_id]
            if not complete:
                continue
            last_start = len(frames) - WINDOW_FRAMES
            for object_id in object_ids:
                cursor = 0
                while cursor <= last_start:
                    start = next(
                        (
                            frame_index
                            for frame_index in range(cursor, last_start + 1)
                            if pixel_counts[object_id][frame_index] > 0
                        ),
                        None,
                    )
                    if start is None:
                        break
                    names = frames[start : start + WINDOW_FRAMES]
                    provisional.append(
                        (video_id, object_id, start, names, pixel_counts[object_id][start])
                    )
                    cursor = start + WINDOW_STRIDE
        return tuple(Candidate(i, *item) for i, item in enumerate(provisional))

    def frames(self, candidate: Candidate) -> Iterator[tuple[Image.Image, Image.Image]]:
        for name in candidate.frame_names:
            with Image.open(self.rgb_path(candidate.video_id, name)) as rgb_image:
                rgb = rgb_image.convert("RGB")
            with Image.open(self.annotation_path(candidate.video_id, name)) as annotation_image:
                annotation_image.load()
                annotation = annotation_image.copy()
            if rgb.size != annotation.size:
                raise ValueError(f"geometry mismatch for {candidate.video_id}/{name}")
            yield rgb, annotation
