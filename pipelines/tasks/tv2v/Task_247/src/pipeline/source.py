"""Read and validate paired BeGAN compressed CSV matrices."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        value = np.loadtxt(handle, delimiter=",")
    if not np.isfinite(value).all():
        raise ValueError(f"non-finite values in {path}")
    return np.ascontiguousarray(value, dtype=np.float32)


def load_aligned_pair(input_path: Path, target_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    current = read_csv_gz(input_path)
    voltage = read_csv_gz(target_path)
    if current.ndim != 2 or voltage.ndim != 2:
        raise ValueError("source maps must be two-dimensional")
    delta_y = current.shape[0] - voltage.shape[0]
    delta_x = current.shape[1] - voltage.shape[1]
    if not (0 <= delta_y <= 16 and 0 <= delta_x <= 16):
        raise ValueError(f"unexpected paired shapes {current.shape} and {voltage.shape}")
    crop_top, crop_left = delta_y // 2, delta_x // 2
    current = current[crop_top:crop_top + voltage.shape[0], crop_left:crop_left + voltage.shape[1]]
    if current.shape != voltage.shape:
        raise AssertionError("aligned current and voltage grids differ")
    alignment = {
        "source_input_shape": [current.shape[0] + delta_y, current.shape[1] + delta_x],
        "source_target_shape": list(voltage.shape),
        "input_center_crop": {"top": crop_top, "left": crop_left,
                              "height": voltage.shape[0], "width": voltage.shape[1]},
    }
    return np.ascontiguousarray(current), np.ascontiguousarray(voltage), alignment
