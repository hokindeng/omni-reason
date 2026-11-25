from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .config import FRAMES_PER_SCENE
from .selection import parse_scene_name


def expected_image_paths(scene_directory: str | Path) -> list[Path]:
    scene = Path(scene_directory)
    parse_scene_name(scene.name)
    image_directory = scene / "img"
    paths = [image_directory / f"{index:04d}.exr" for index in range(FRAMES_PER_SCENE)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing source EXR files: " + ", ".join(missing[:3]))
    return paths


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_exr(path: str | Path) -> np.ndarray:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode EXR: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.asarray(image, dtype=np.float32)


def load_scene(scene_directory: str | Path) -> tuple[np.ndarray, list[dict[str, object]]]:
    paths = expected_image_paths(scene_directory)
    frames = []
    records = []
    for path in paths:
        frame = read_exr(path)
        frames.append(frame)
        records.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "channels": int(frame.shape[2]),
                "dtype": str(frame.dtype),
            }
        )
    return np.stack(frames, axis=0), records
