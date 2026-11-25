"""Deterministic frame-to-parameter indexing for the two MANO hands.

The audited upstream visualizer iterates a ``list(set(...))`` frame union.  The release stores both
hands' parameter arrays on that bimanual union axis, even when one hand has fewer chosen frames.
This module makes the union order and per-hand presence explicit.  It does not load or redistribute
licensed MANO model files.
"""

from __future__ import annotations

import hashlib
import inspect
import subprocess
import sys
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .config import (
    MANO_REFINEMENT_MAX_JOINT_DISPLACEMENT_M,
    MANO_REFINEMENT_MAX_ROTATION_DEGREES,
)


EASYMOCAP_REVISION = "b61bf7148d4411bb81ddcf6350a3ef1427213649"
GIGAHANDS_REVISION = "8ad3ef9a50157f44a7eef5645b0766362110a961"
MANO_MODEL_SHA256 = {
    "left": "c4022f7083f2ca7c78b2b3d595abbab52debd32b09d372b16923a801f0ea6a30",
    "right": "45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767",
}
MANO_REGRESSOR_SHA256 = {
    "left": "bd048f5b6340722ee6990e75c681e95ce0c788300e766b4130f00797862b4340",
    "right": "b99789a0b90304846da3001cd1e8c02aa3ad1baa9abdeee9a69494eabc09ff2e",
}
MANO_VERTEX_COUNT = 778
MANO_JOINT_COUNT = 21
MANO_FACE_COUNT = 1538


@dataclass(frozen=True)
class FrameParameterIndex:
    """Parameter-array indices for one source frame; ``None`` means that hand is absent."""

    frame: int
    left_index: int | None
    right_index: int | None


@dataclass(frozen=True)
class BimanualFrameIndex:
    """A strictly increasing, immutable bimanual source-frame map."""

    entries: tuple[FrameParameterIndex, ...]

    @property
    def frames(self) -> tuple[int, ...]:
        return tuple(entry.frame for entry in self.entries)


@dataclass(frozen=True)
class ManoMeshSequence:
    """Validated posed MANO geometry for one hand and one parameter-row interval."""

    side: str
    vertices: np.ndarray
    joints: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class ManoRigidAlignmentAudit:
    """Summary of an official-keypoint rigid refinement applied to one hand."""

    side: str
    aligned_frame_count: int
    valid_joint_count: int
    raw_median_error_mm: float
    raw_p95_error_mm: float
    aligned_median_error_mm: float
    aligned_p95_error_mm: float
    maximum_joint_displacement_mm: float
    maximum_rotation_degrees: float
    identity_frame_count: int
    translation_frame_count: int
    kabsch_frame_count: int


@dataclass(frozen=True)
class EasyMocapManoModels:
    """Pinned left/right model instances; model files remain builder-only inputs."""

    left: object
    right: object


def _normalize_chosen_frames(side: str, frames: Iterable[int]) -> tuple[int, ...]:
    try:
        values = tuple(frames)
    except TypeError as exc:
        raise ValueError(f"{side} chosen frames must be an iterable of integers") from exc
    if not values:
        raise ValueError(f"{side} chosen frames must not be empty")

    normalized = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError(f"{side} chosen frames must contain only integers")
        frame = int(value)
        if frame < 0:
            raise ValueError(f"{side} chosen frames must be non-negative")
        normalized.append(frame)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{side} chosen frames contain duplicates")
    if any(current >= following for current, following in zip(normalized, normalized[1:])):
        raise ValueError(f"{side} chosen frames must be strictly increasing")
    return tuple(normalized)


def validate_mano_parameter_arrays(
    side: str,
    frame_count: int,
    parameters: Mapping[str, np.ndarray],
) -> None:
    """Validate the release's MANO parameter shapes without evaluating a MANO model."""

    expected_shapes = {
        "poses": {(frame_count, 48)},
        "Rh": {(frame_count, 3)},
        "Th": {(frame_count, 3)},
        "shapes": {(1, 10), (frame_count, 10)},
    }
    for name, allowed_shapes in expected_shapes.items():
        if name not in parameters:
            raise ValueError(f"{side} MANO parameters are missing {name}")
        values = np.asarray(parameters[name])
        if values.shape not in allowed_shapes:
            allowed = ", ".join(str(shape) for shape in sorted(allowed_shapes))
            raise ValueError(
                f"{side} MANO {name} has shape {values.shape}; expected one of {allowed}"
            )
        try:
            finite = np.isfinite(values).all()
        except TypeError as exc:
            raise ValueError(f"{side} MANO {name} must be numeric") from exc
        if not finite:
            raise ValueError(f"{side} MANO {name} contains non-finite values")


def _validated_side(side: str) -> str:
    if not isinstance(side, str):
        raise ValueError("MANO side must be left or right")
    normalized = side.lower()
    if normalized not in ("left", "right"):
        raise ValueError("MANO side must be left or right")
    return normalized


def _readonly_array(values, *, dtype=None) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _validate_faces(side: str, faces) -> np.ndarray:
    raw_faces = np.asarray(faces)
    if raw_faces.shape != (MANO_FACE_COUNT, 3):
        raise ValueError(
            f"{side} MANO faces have shape {raw_faces.shape}; "
            f"expected ({MANO_FACE_COUNT}, 3)"
        )
    if not np.issubdtype(raw_faces.dtype, np.integer):
        raise ValueError(f"{side} MANO faces must contain integer indices")
    normalized = raw_faces.astype(np.int64, copy=False)
    if np.any(normalized < 0) or np.any(normalized >= MANO_VERTEX_COUNT):
        raise ValueError(f"{side} MANO faces contain out-of-range vertex indices")
    return _readonly_array(normalized)


def reconstruct_mano_mesh_sequence(
    side: str,
    parameters: Mapping[str, np.ndarray],
    model,
) -> ManoMeshSequence:
    """Evaluate and strictly validate one pinned EasyMocap MANO model.

    ``model`` is injected so ordinary tests do not need PyTorch, EasyMocap, or licensed model
    files.  A production model must support the pinned ``SMPLlayer`` calling convention.
    """

    side = _validated_side(side)
    if "poses" not in parameters:
        raise ValueError(f"{side} MANO parameters are missing poses")
    poses = np.asarray(parameters["poses"])
    if poses.ndim != 2:
        raise ValueError(f"{side} MANO poses must be a two-dimensional array")
    frame_count = poses.shape[0]
    if frame_count < 1:
        raise ValueError(f"{side} MANO parameters must contain at least one frame")
    validate_mano_parameter_arrays(side, frame_count, parameters)

    model_parameters = {
        name: np.asarray(parameters[name], dtype=np.float32)
        for name in ("poses", "shapes", "Rh", "Th")
    }
    vertices = np.asarray(
        model(return_verts=True, return_tensor=False, **model_parameters),
        dtype=np.float64,
    )
    joints = np.asarray(
        model(return_verts=False, return_tensor=False, **model_parameters),
        dtype=np.float64,
    )
    expected_vertices = (frame_count, MANO_VERTEX_COUNT, 3)
    expected_joints = (frame_count, MANO_JOINT_COUNT, 3)
    if vertices.shape != expected_vertices:
        raise ValueError(
            f"{side} MANO model returned vertices with shape {vertices.shape}; "
            f"expected {expected_vertices}"
        )
    if joints.shape != expected_joints:
        raise ValueError(
            f"{side} MANO model returned joints with shape {joints.shape}; "
            f"expected {expected_joints}"
        )
    if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
        raise ValueError(f"{side} MANO model returned non-finite geometry")

    faces = _validate_faces(side, model.faces)
    return ManoMeshSequence(
        side=side,
        vertices=_readonly_array(vertices),
        joints=_readonly_array(joints),
        faces=faces,
    )


def rigidly_align_mano_to_official_keypoints(
    side: str,
    mesh: ManoMeshSequence,
    frame_index: BimanualFrameIndex,
    dense_keypoints,
) -> tuple[ManoMeshSequence, ManoRigidAlignmentAudit]:
    """Rigidly register each present MANO frame to the official 3D joints.

    The fit applies one rotation and translation per frame without scaling or
    deforming the licensed MANO surface.  Vertices and joints receive the same
    transform, so rendered geometry and metric hand/object contact remain in
    one shared world coordinate system.
    """

    side = _validated_side(side)
    if mesh.side != side:
        raise ValueError("MANO mesh side differs from requested alignment side")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    joints = np.asarray(mesh.joints, dtype=np.float64)
    dense = np.asarray(dense_keypoints, dtype=np.float64)
    if vertices.shape != (len(joints), MANO_VERTEX_COUNT, 3):
        raise ValueError("MANO alignment vertices have an invalid shape")
    if joints.ndim != 3 or joints.shape[1:] != (MANO_JOINT_COUNT, 3):
        raise ValueError("MANO alignment joints have an invalid shape")
    if dense.ndim != 3 or dense.shape[1:] != (MANO_JOINT_COUNT, 4):
        raise ValueError("official 3D keypoints must have shape (frames,21,4)")
    if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
        raise ValueError("MANO alignment geometry contains non-finite values")

    aligned_vertices = np.array(vertices, copy=True)
    aligned_joints = np.array(joints, copy=True)
    raw_errors = []
    aligned_errors = []
    joint_displacements = []
    rotation_angles = []
    mode_counts = {"identity": 0, "translation": 0, "kabsch": 0}
    aligned_parameter_indexes = set()
    for entry in frame_index.entries:
        parameter_index = getattr(entry, f"{side}_index")
        if parameter_index is None:
            continue
        if not 0 <= parameter_index < len(joints):
            raise ValueError("MANO alignment parameter index is out of range")
        if parameter_index in aligned_parameter_indexes:
            raise ValueError("MANO alignment parameter index is duplicated")
        aligned_parameter_indexes.add(parameter_index)
        if entry.frame >= len(dense):
            raise ValueError("MANO alignment frame lies beyond official 3D rows")
        official = dense[entry.frame]
        valid = (
            (official[:, 3] > 0)
            & np.isfinite(official[:, :3]).all(axis=1)
        )
        if np.count_nonzero(valid) < 3:
            raise ValueError("MANO rigid alignment requires at least three valid joints")
        source = joints[parameter_index, valid]
        target = official[valid, :3]
        source_center = source.mean(axis=0)
        target_center = target.mean(axis=0)
        source_centered = source - source_center
        target_centered = target - target_center
        if np.linalg.matrix_rank(source_centered) < 2 or np.linalg.matrix_rank(
            target_centered
        ) < 2:
            raise ValueError("MANO rigid alignment joints are degenerate")
        left_vectors, _, right_vectors = np.linalg.svd(
            source_centered.T @ target_centered
        )
        row_rotation = left_vectors @ right_vectors
        if np.linalg.det(row_rotation) < 0:
            right_vectors[-1] *= -1
            row_rotation = left_vectors @ right_vectors
        if not np.isfinite(row_rotation).all() or not np.isclose(
            np.linalg.det(row_rotation), 1.0, atol=1e-8
        ):
            raise ValueError("MANO rigid alignment produced an invalid rotation")
        kabsch_translation = target_center - source_center @ row_rotation
        candidates = (
            ("identity", np.eye(3), np.zeros(3)),
            (
                "translation",
                np.eye(3),
                np.median(target - source, axis=0),
            ),
            (
                "translation",
                np.eye(3),
                target_center - source_center,
            ),
            ("kabsch", row_rotation, kabsch_translation),
        )
        identity_errors = np.linalg.norm(source - target, axis=1)
        identity_p95 = float(np.percentile(identity_errors, 95))
        identity_median = float(np.median(identity_errors))
        scored = []
        for candidate_order, (mode, candidate_rotation, candidate_translation) in enumerate(
            candidates
        ):
            candidate_joints = source @ candidate_rotation + candidate_translation
            candidate_errors = np.linalg.norm(candidate_joints - target, axis=1)
            candidate_displacement = np.linalg.norm(candidate_joints - source, axis=1)
            candidate_cosine = np.clip(
                (np.trace(candidate_rotation) - 1.0) / 2.0, -1.0, 1.0
            )
            candidate_angle = float(np.degrees(np.arccos(candidate_cosine)))
            candidate_p95 = float(np.percentile(candidate_errors, 95))
            candidate_median = float(np.median(candidate_errors))
            if candidate_order and (
                float(np.max(candidate_displacement))
                > MANO_REFINEMENT_MAX_JOINT_DISPLACEMENT_M
                or candidate_angle > MANO_REFINEMENT_MAX_ROTATION_DEGREES
                or candidate_p95 > identity_p95 + 1e-12
                or candidate_median > identity_median + 1e-12
            ):
                continue
            score = (
                candidate_p95,
                candidate_median,
                float(np.mean(candidate_errors)),
                candidate_order,
            )
            scored.append(
                (
                    score,
                    mode,
                    candidate_rotation,
                    candidate_translation,
                    candidate_errors,
                    candidate_displacement,
                    candidate_angle,
                )
            )
        (
            _,
            mode,
            chosen_rotation,
            translation,
            chosen_errors,
            chosen_displacement,
            chosen_angle,
        ) = min(
            scored, key=lambda item: item[0]
        )
        aligned_vertices[parameter_index] = (
            vertices[parameter_index] @ chosen_rotation + translation
        )
        aligned_joints[parameter_index] = (
            joints[parameter_index] @ chosen_rotation + translation
        )
        raw_errors.extend(np.linalg.norm(source - target, axis=1))
        aligned_errors.extend(chosen_errors)
        mode_counts[mode] += 1
        joint_displacements.append(float(np.max(chosen_displacement)))
        rotation_angles.append(chosen_angle)

    if not raw_errors:
        raise ValueError("MANO rigid alignment found no present hand frames")
    raw_values = np.asarray(raw_errors, dtype=np.float64)
    aligned_values = np.asarray(aligned_errors, dtype=np.float64)
    if (
        not np.isfinite(aligned_vertices).all()
        or not np.isfinite(aligned_joints).all()
        or not np.isfinite(aligned_values).all()
    ):
        raise ValueError("MANO rigid alignment failed to improve finite joint error")
    refined = ManoMeshSequence(
        side=side,
        vertices=_readonly_array(aligned_vertices),
        joints=_readonly_array(aligned_joints),
        faces=mesh.faces,
    )
    audit = ManoRigidAlignmentAudit(
        side=side,
        aligned_frame_count=len(aligned_parameter_indexes),
        valid_joint_count=len(raw_values),
        raw_median_error_mm=float(np.median(raw_values) * 1000.0),
        raw_p95_error_mm=float(np.percentile(raw_values, 95) * 1000.0),
        aligned_median_error_mm=float(np.median(aligned_values) * 1000.0),
        aligned_p95_error_mm=float(np.percentile(aligned_values, 95) * 1000.0),
        maximum_joint_displacement_mm=float(max(joint_displacements) * 1000.0),
        maximum_rotation_degrees=float(max(rotation_angles)),
        identity_frame_count=mode_counts["identity"],
        translation_frame_count=mode_counts["translation"],
        kabsch_frame_count=mode_counts["kabsch"],
    )
    return refined, audit


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(label: str, path: Path, expected: str) -> None:
    if not path.is_file():
        raise ValueError(f"required {label} is not a file: {path}")
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")


def _require_git_revision(label: str, root: Path, expected: str) -> None:
    if not root.is_dir():
        raise ValueError(f"required {label} root is not a directory: {root}")
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot verify {label} revision at {root}") from exc
    actual = result.stdout.strip()
    if actual != expected:
        raise ValueError(f"{label} revision mismatch: expected {expected}, got {actual}")
    try:
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot verify {label} worktree state at {root}") from exc
    if status.stdout:
        raise ValueError(f"{label} worktree is not clean at pinned revision {expected}")


def _install_legacy_mano_compatibility() -> None:
    """Provide the aliases required by chumpy 0.70 on Python 3.11 / NumPy 2.

    This process-local compatibility step is called only inside the licensed builder runtime.
    """

    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
        "unicode": str,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def load_pinned_easymocap_mano_models(
    *,
    easymocap_root: Path,
    gigahands_root: Path,
    mano_left_path: Path,
    mano_right_path: Path,
    device: str = "cpu",
) -> EasyMocapManoModels:
    """Load the exact audited backend and official MANO v1.2 builder inputs."""

    easymocap_root = Path(easymocap_root).resolve()
    gigahands_root = Path(gigahands_root).resolve()
    model_paths = {
        "left": Path(mano_left_path).resolve(),
        "right": Path(mano_right_path).resolve(),
    }
    _require_git_revision("EasyMocap", easymocap_root, EASYMOCAP_REVISION)
    _require_git_revision("GigaHands", gigahands_root, GIGAHANDS_REVISION)
    regressor_paths = {
        side: gigahands_root / "body_models" / f"J_regressor_mano_{side.upper()}.txt"
        for side in ("left", "right")
    }
    for side in ("left", "right"):
        _require_sha256(f"MANO {side} model", model_paths[side], MANO_MODEL_SHA256[side])
        _require_sha256(
            f"MANO {side} regressor",
            regressor_paths[side],
            MANO_REGRESSOR_SHA256[side],
        )

    _install_legacy_mano_compatibility()
    if str(easymocap_root) not in sys.path:
        sys.path.insert(0, str(easymocap_root))
    try:
        import torch
        from easymocap.smplmodel.body_model import SMPLlayer
    except ImportError as exc:
        raise ValueError("pinned MANO runtime requires torch, chumpy, and EasyMocap") from exc

    try:
        torch_device = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"invalid MANO torch device: {device}") from exc
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"requested MANO device is unavailable: {device}")

    models = {}
    for side in ("left", "right"):
        models[side] = SMPLlayer(
            str(model_paths[side]),
            model_type="mano",
            gender="neutral",
            device=torch_device,
            regressor_path=str(regressor_paths[side]),
            num_pca_comps=6,
            use_pose_blending=True,
            use_shape_blending=True,
            use_pca=False,
            use_flat_mean=False,
        )
        models[side].to(torch_device)
        _validate_faces(side, models[side].faces)
    if np.array_equal(np.asarray(models["left"].faces), np.asarray(models["right"].faces)):
        raise ValueError("left and right MANO models unexpectedly share one oriented face array")
    return EasyMocapManoModels(left=models["left"], right=models["right"])


def build_bimanual_frame_index(
    left_chosen_frames: Iterable[int],
    right_chosen_frames: Iterable[int],
    left_parameters: Mapping[str, np.ndarray],
    right_parameters: Mapping[str, np.ndarray],
) -> BimanualFrameIndex:
    """Build the sorted frame axis and retain each hand's original parameter-array index."""

    left_frames = _normalize_chosen_frames("left", left_chosen_frames)
    right_frames = _normalize_chosen_frames("right", right_chosen_frames)
    union_frames = tuple(sorted(set(left_frames) | set(right_frames)))
    validate_mano_parameter_arrays("left", len(union_frames), left_parameters)
    validate_mano_parameter_arrays("right", len(union_frames), right_parameters)

    left_presence = set(left_frames)
    right_presence = set(right_frames)
    entries = tuple(
        FrameParameterIndex(
            frame=frame,
            left_index=index if frame in left_presence else None,
            right_index=index if frame in right_presence else None,
        )
        for index, frame in enumerate(union_frames)
    )
    return BimanualFrameIndex(entries=entries)
