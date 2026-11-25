"""Deterministic GigaHands object-pose parsing and interpolation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class ObjectPoseTrack:
    """Sparse official object poses, normalized to rotation matrices."""

    frames: tuple[int, ...]
    translations: np.ndarray
    rotations: np.ndarray


@dataclass(frozen=True)
class ObjectTransformSequence:
    """Dense rigid transforms on an explicitly requested in-range frame axis."""

    frames: tuple[int, ...]
    translations: np.ndarray
    rotations: np.ndarray


def _readonly(values, *, dtype=np.float64) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _rotation_matrix(raw_rotation, *, frame: int) -> np.ndarray:
    values = np.asarray(raw_rotation, dtype=np.float64).squeeze()
    if values.shape not in ((3,), (4,)) or not np.isfinite(values).all():
        raise ValueError(f"object frame {frame} rotation must be a finite rotvec or quaternion")
    if values.shape == (3,):
        matrix = Rotation.from_rotvec(values).as_matrix()
    else:
        norm = float(np.linalg.norm(values))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"object frame {frame} quaternion has invalid norm")
        w, x, y, z = values / norm
        # Release quaternions are PyTorch3D [w,x,y,z]. The audited GigaHands conversion changes
        # to scipy [x,y,z,w] and transposes for the dataset coordinate convention.
        matrix = Rotation.from_quat([x, y, z, w]).as_matrix().T
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix @ matrix.T, np.eye(3), rtol=0.0, atol=1e-8)
        or not np.isclose(np.linalg.det(matrix), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ValueError(f"object frame {frame} produced an invalid rotation matrix")
    return matrix


def load_object_pose_track(path: Path) -> ObjectPoseTrack:
    """Load official sparse poses without smoothing, extrapolation, or per-sample correction."""

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"object pose is not a file: {path}")
    try:
        raw = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse object pose JSON: {path}") from exc
    if not isinstance(raw, dict) or not raw:
        raise ValueError("object pose JSON must be a non-empty object")

    parsed = []
    for key, value in raw.items():
        if not isinstance(key, str) or not key.isdigit() or not isinstance(value, dict):
            raise ValueError(f"invalid object pose entry: {key!r}")
        frame = int(key)
        if frame < 0 or "mesh_translation" not in value or "mesh_rotation" not in value:
            raise ValueError(f"object pose frame {key!r} is missing required values")
        translation = np.asarray(value["mesh_translation"], dtype=np.float64).squeeze()
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(f"object frame {frame} translation must be a finite (3,) array")
        parsed.append((frame, translation, _rotation_matrix(value["mesh_rotation"], frame=frame)))
    parsed.sort(key=lambda item: item[0])
    frames = tuple(item[0] for item in parsed)
    if len(set(frames)) != len(frames):
        raise ValueError("object pose JSON contains duplicate numeric frames")
    if any(current >= following for current, following in zip(frames, frames[1:])):
        raise ValueError("object pose frames must be strictly increasing")
    return ObjectPoseTrack(
        frames=frames,
        translations=_readonly([item[1] for item in parsed]),
        rotations=_readonly([item[2] for item in parsed]),
    )


def _requested_frames(frames: Iterable[int]) -> tuple[int, ...]:
    try:
        values = tuple(frames)
    except TypeError as exc:
        raise ValueError("requested object frames must be an iterable of integers") from exc
    if not values:
        raise ValueError("requested object frames must not be empty")
    normalized = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError("requested object frames must contain only integers")
        normalized.append(int(value))
    if any(current >= following for current, following in zip(normalized, normalized[1:])):
        raise ValueError("requested object frames must be strictly increasing")
    return tuple(normalized)


def interpolate_object_transforms(
    track: ObjectPoseTrack,
    frames: Iterable[int],
) -> ObjectTransformSequence:
    """Linearly interpolate translation and Slerp rotation strictly inside the tracked range."""

    requested = _requested_frames(frames)
    if requested[0] < track.frames[0] or requested[-1] > track.frames[-1]:
        raise ValueError(
            f"requested object frames {requested[0]}..{requested[-1]} exceed tracked range "
            f"{track.frames[0]}..{track.frames[-1]}"
        )
    source_frames = np.asarray(track.frames, dtype=np.float64)
    target_frames = np.asarray(requested, dtype=np.float64)
    if len(track.frames) == 1:
        if requested != track.frames:
            raise ValueError("a single-frame object track cannot be interpolated")
        translations = track.translations
        rotations = track.rotations
    else:
        translations = np.column_stack(
            [
                np.interp(target_frames, source_frames, track.translations[:, axis])
                for axis in range(3)
            ]
        )
        rotations = Slerp(source_frames, Rotation.from_matrix(track.rotations))(
            target_frames
        ).as_matrix()
    if not np.isfinite(translations).all() or not np.isfinite(rotations).all():
        raise ValueError("object interpolation produced non-finite transforms")
    return ObjectTransformSequence(
        frames=requested,
        translations=_readonly(translations),
        rotations=_readonly(rotations),
    )


def transform_object_vertices(vertices, rotation, translation) -> np.ndarray:
    """Apply one object-to-world rigid transform using row-vector storage."""

    vertices = np.asarray(vertices, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("object vertices must be a finite (N,3) array")
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("object rotation/translation shapes must be (3,3)/(3,)")
    if (
        not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
        or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0.0, atol=1e-8)
        or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ValueError("object transform must contain a finite proper rotation and translation")
    return vertices @ rotation.T + translation
