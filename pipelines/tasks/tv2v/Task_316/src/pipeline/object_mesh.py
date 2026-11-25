"""Strict geometry-only loading for canonical GigaHands object scans."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from trimesh.exchange.obj import load_obj


@dataclass(frozen=True)
class ObjectMesh:
    """Immutable triangle geometry and compressed-source identity for one OBJ."""

    path: Path
    sha256: str
    vertices: np.ndarray
    faces: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _readonly(values, *, dtype) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def load_geometry_only_obj(
    path: Path, *, expected_sha256: str | None = None
) -> ObjectMesh:
    """Load only OBJ triangle geometry without resolving MTL or texture dependencies.

    Contact geometry must not change when optional renderer assets are absent.  The generic
    ``trimesh.load`` path can construct lazy texture materials even with ``skip_materials`` and
    therefore pull Pillow into a geometry-only builder.  Calling the audited OBJ parser directly
    keeps that boundary explicit.  Multiple named OBJ groups are concatenated in lexical order.
    """

    path = Path(path).resolve()
    if path.suffix.lower() != ".obj" or not path.is_file():
        raise ValueError(f"canonical object mesh is not an OBJ file: {path}")
    actual_sha256 = _sha256(path)
    if expected_sha256 is not None:
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise ValueError(
                "expected object OBJ SHA-256 must be 64 lowercase hex characters"
            )
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"canonical object OBJ SHA-256 mismatch: expected {expected_sha256}, "
                f"got {actual_sha256}"
            )

    try:
        with path.open("rb") as source:
            parsed = load_obj(
                source,
                resolver=None,
                skip_materials=True,
                group_material=False,
                maintain_order=True,
            )
    except (OSError, UnicodeError, ValueError, IndexError) as exc:
        raise ValueError(f"cannot parse canonical object OBJ: {path}") from exc
    geometries = parsed.get("geometry") if isinstance(parsed, dict) else None
    if not isinstance(geometries, dict) or not geometries:
        raise ValueError(f"canonical object OBJ contains no geometry: {path}")

    vertices = []
    faces = []
    vertex_offset = 0
    for name in sorted(geometries):
        geometry = geometries[name]
        if (
            not isinstance(geometry, dict)
            or "vertices" not in geometry
            or "faces" not in geometry
        ):
            raise ValueError(
                f"canonical object OBJ group {name!r} has no triangle geometry"
            )
        group_vertices = np.asarray(geometry["vertices"], dtype=np.float64)
        raw_faces = np.asarray(geometry["faces"])
        if (
            group_vertices.ndim != 2
            or group_vertices.shape[1] != 3
            or len(group_vertices) < 3
            or not np.isfinite(group_vertices).all()
        ):
            raise ValueError(
                f"canonical object OBJ group {name!r} has invalid vertices"
            )
        if (
            raw_faces.ndim != 2
            or raw_faces.shape[1] != 3
            or len(raw_faces) < 1
            or not np.issubdtype(raw_faces.dtype, np.integer)
        ):
            raise ValueError(
                f"canonical object OBJ group {name!r} has invalid triangle faces"
            )
        group_faces = raw_faces.astype(np.int64, copy=False)
        if np.any(group_faces < 0) or np.any(group_faces >= len(group_vertices)):
            raise ValueError(
                f"canonical object OBJ group {name!r} has out-of-range faces"
            )
        # The OBJ parser can attach the complete global vertex table to every named group.
        # Retain only vertices referenced by that group's faces before concatenation.
        referenced = np.unique(group_faces)
        remap = np.full(len(group_vertices), -1, dtype=np.int64)
        remap[referenced] = np.arange(len(referenced), dtype=np.int64)
        vertices.append(group_vertices[referenced])
        faces.append(remap[group_faces] + vertex_offset)
        vertex_offset += len(referenced)

    return ObjectMesh(
        path=path,
        sha256=actual_sha256,
        vertices=_readonly(np.concatenate(vertices, axis=0), dtype=np.float64),
        faces=_readonly(np.concatenate(faces, axis=0), dtype=np.int64),
    )
