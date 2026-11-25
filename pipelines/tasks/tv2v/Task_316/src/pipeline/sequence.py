"""Prepared same-view GigaHands sequence rendering for formal Task 316 windows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .alignment import read_keypoint_jsonl
from .camera import read_gigahands_calibrations
from .config import CONTACT_POLICY, MINIMUM_TRIANGLE_AREA_M2, ContactPolicy
from .contact import MeshSurfaceDistance, build_static_object_distance_context
from .mano import (
    BimanualFrameIndex,
    EasyMocapManoModels,
    ManoMeshSequence,
    ManoRigidAlignmentAudit,
    build_bimanual_frame_index,
    reconstruct_mano_mesh_sequence,
    rigidly_align_mano_to_official_keypoints,
)
from .object_mesh import ObjectMesh, load_geometry_only_obj
from .object_pose import (
    ObjectPoseTrack,
    interpolate_object_transforms,
    load_object_pose_track,
    transform_object_vertices,
)
from .rasterizer import distorted_pixel_lookup
from .source import SameViewSource, resolve_same_view_sources
from .visualization import (
    classify_surface_faces,
    hand_surface_codes,
    object_surface_codes,
    render_geometry_frame,
)


@dataclass(frozen=True)
class SequenceFrameAudit:
    frame: int
    hands: dict[str, dict[str, object] | None]
    support_pixel_count: int
    xray_patch_pixel_count: int
    surface_code_counts: dict[str, int]
    preencode_bgr_sha256: str


@dataclass(frozen=True)
class SequenceRenderedFrame:
    frame: int
    input_bgr: np.ndarray
    target_bgr: np.ndarray
    audit: SequenceFrameAudit


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse JSON: {path}") from exc


def _parameters(raw, side: str) -> dict[str, np.ndarray]:
    if not isinstance(raw, dict) or side not in raw or not isinstance(raw[side], dict):
        raise ValueError(f"MANO parameter JSON has no {side} object")
    return {name: np.asarray(values) for name, values in raw[side].items()}


def _measure_if_near(
    context,
    hand: ManoMeshSequence,
    parameter_index: int,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    policy: ContactPolicy,
) -> MeshSurfaceDistance:
    preliminary = context.measure(
        hand.vertices[parameter_index],
        hand.faces,
        rotation,
        translation,
        minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
        include_hand_to_object=False,
        include_object_to_hand=False,
    )
    if preliminary.intersects or preliminary.minimum_distance_m <= policy.proximity_threshold_m:
        return context.measure(
            hand.vertices[parameter_index],
            hand.faces,
            rotation,
            translation,
            minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
            include_hand_to_object=True,
            include_object_to_hand=True,
        )
    return preliminary


def _classify_result(
    result: MeshSurfaceDistance,
    hand_faces: np.ndarray,
    object_faces: np.ndarray,
    policy: ContactPolicy,
) -> tuple[np.ndarray, np.ndarray]:
    if result.hand_to_object_vertex_distances_m is None:
        if result.intersects or result.minimum_distance_m <= policy.proximity_threshold_m:
            raise ValueError("near/contact mesh evidence lacks directional surface arrays")
        return (
            np.zeros(len(hand_faces), dtype=np.uint8),
            np.zeros(len(object_faces), dtype=np.uint8),
        )
    if result.object_to_hand_vertex_distances_m is None:
        raise ValueError("directional hand/object surface evidence is incomplete")
    hand = classify_surface_faces(
        hand_faces,
        result.hand_to_object_vertex_distances_m,
        exact_minimum_distance_m=result.minimum_distance_m,
        nearest_face_index=result.nearest_hand_face_index,
        intersects=result.intersects,
        intersection_face_indices=result.hand_intersection_face_indices,
        policy=policy,
    )
    obj = classify_surface_faces(
        object_faces,
        result.object_to_hand_vertex_distances_m,
        exact_minimum_distance_m=result.minimum_distance_m,
        nearest_face_index=result.nearest_object_face_index,
        intersects=result.intersects,
        intersection_face_indices=result.object_intersection_face_indices,
        policy=policy,
    )
    return hand, obj


class PreparedSequence:
    """Immutable source binding plus reusable geometry and collision contexts."""

    def __init__(
        self,
        *,
        sequence_name: str,
        sequence_id: int,
        source: SameViewSource,
        frame_index: BimanualFrameIndex,
        hands: dict[str, ManoMeshSequence],
        hand_alignment: dict[str, ManoRigidAlignmentAudit],
        object_mesh: ObjectMesh,
        object_track: ObjectPoseTrack,
    ):
        self.sequence_name = sequence_name
        self.sequence_id = sequence_id
        self.source = source
        self.frame_index = frame_index
        self.entry_by_frame = {entry.frame: entry for entry in frame_index.entries}
        self.hands = hands
        self.hand_alignment = hand_alignment
        self.object_mesh = object_mesh
        self.object_track = object_track
        self.context = build_static_object_distance_context(
            object_mesh.vertices,
            object_mesh.faces,
            minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
        )
        self.pixel_lookup = distorted_pixel_lookup(source.calibration)

    def _render(
        self,
        frame_number: int,
        source_bgr: np.ndarray,
        rotation: np.ndarray,
        translation: np.ndarray,
        policy: ContactPolicy,
    ) -> SequenceRenderedFrame:
        entry = self.entry_by_frame[frame_number]
        object_world = transform_object_vertices(
            self.object_mesh.vertices, rotation, translation
        )
        results: dict[str, MeshSurfaceDistance | None] = {}
        hand_states = {}
        object_states = {}
        geometries = []
        joints = {}
        for side in ("left", "right"):
            hand = self.hands[side]
            parameter_index = getattr(entry, f"{side}_index")
            if parameter_index is None:
                results[side] = None
                hand_states[side] = np.zeros(len(hand.faces), dtype=np.uint8)
                object_states[side] = np.zeros(
                    len(self.object_mesh.faces), dtype=np.uint8
                )
                joints[side] = None
                continue
            result = _measure_if_near(
                self.context,
                hand,
                parameter_index,
                rotation,
                translation,
                policy=policy,
            )
            results[side] = result
            hand_states[side], object_states[side] = _classify_result(
                result, hand.faces, self.object_mesh.faces, policy
            )
            geometries.append(
                (
                    hand.vertices[parameter_index],
                    hand.faces,
                    hand_surface_codes(side, hand_states[side]),
                )
            )
            joints[side] = hand.joints[parameter_index]
        geometries.insert(
            0,
            (
                object_world,
                self.object_mesh.faces,
                object_surface_codes(object_states["left"], object_states["right"]),
            ),
        )
        rendered = render_geometry_frame(
            source_bgr,
            geometries,
            self.source.calibration,
            left_joints_world=joints["left"],
            right_joints_world=joints["right"],
            object_rotation=rotation,
            object_translation=translation,
            pixel_lookup=self.pixel_lookup,
        )
        if not np.array_equal(
            rendered.bgr[~rendered.support], source_bgr[~rendered.support]
        ):
            raise ValueError("pre-encode renderer changed pixels outside overlay support")
        audit = SequenceFrameAudit(
            frame=frame_number,
            hands={
                side: (
                    None
                    if results[side] is None
                    else {
                        "minimum_distance_m": results[side].minimum_distance_m,
                        "intersects": results[side].intersects,
                        "directional_arrays_computed": (
                            results[side].hand_to_object_vertex_distances_m is not None
                        ),
                    }
                )
                for side in ("left", "right")
            },
            support_pixel_count=int(np.count_nonzero(rendered.support)),
            xray_patch_pixel_count=int(np.count_nonzero(rendered.xray_patch_mask)),
            surface_code_counts={
                str(int(code)): int(count)
                for code, count in zip(
                    *np.unique(rendered.surface_codes, return_counts=True), strict=True
                )
            },
            preencode_bgr_sha256=hashlib.sha256(rendered.bgr.tobytes()).hexdigest(),
        )
        source_copy = np.array(source_bgr, copy=True)
        target_copy = np.array(rendered.bgr, copy=True)
        source_copy.setflags(write=False)
        target_copy.setflags(write=False)
        return SequenceRenderedFrame(frame_number, source_copy, target_copy, audit)

    def iter_window(
        self,
        frame_start: int,
        frame_stop: int,
        *,
        policy: ContactPolicy = CONTACT_POLICY,
    ):
        """Fully decode the bound RGB and yield one contiguous annotated source window."""

        if (
            isinstance(frame_start, bool)
            or isinstance(frame_stop, bool)
            or not isinstance(frame_start, int)
            or not isinstance(frame_stop, int)
            or not 0 <= frame_start < frame_stop <= self.source.frame_count
        ):
            raise ValueError("window must be a non-empty in-range [start, stop) interval")
        frames = tuple(range(frame_start, frame_stop))
        missing = [frame for frame in frames if frame not in self.entry_by_frame]
        if missing:
            raise ValueError(
                f"window contains {len(missing)} frames outside the bimanual parameter union"
            )
        transforms = interpolate_object_transforms(self.object_track, frames)
        capture = cv2.VideoCapture(str(self.source.video_path))
        if not capture.isOpened():
            raise ValueError(f"cannot open exact source RGB: {self.source.video_path}")
        decoded = 0
        yielded = 0
        try:
            while True:
                ok, source_bgr = capture.read()
                if not ok:
                    break
                if frame_start <= decoded < frame_stop:
                    index = decoded - frame_start
                    yield self._render(
                        decoded,
                        source_bgr,
                        transforms.rotations[index],
                        transforms.translations[index],
                        policy,
                    )
                    yielded += 1
                decoded += 1
        finally:
            capture.release()
        if decoded != self.source.frame_count or yielded != len(frames):
            raise ValueError(
                f"source RGB decode mismatch: decoded={decoded}, expected={self.source.frame_count}, "
                f"yielded={yielded}, requested={len(frames)}"
            )


def prepare_sequence(
    *,
    sequence_name: str,
    sequence_id: int,
    hand_root: str | Path,
    object_root: str | Path,
    mesh_path: str | Path,
    camera_name: str,
    models: EasyMocapManoModels,
    expected_mesh_sha256: str | None = None,
    expected_source_stem: str | None = None,
    rgb_sequence_root: str | Path | None = None,
    explicit_source: SameViewSource | None = None,
) -> PreparedSequence:
    """Load and bind all immutable assets required for one formal source sequence."""

    hand_root = Path(hand_root)
    object_root = Path(object_root)
    sequence_key = f"{sequence_id:03d}"
    raw_parameters = _load_json(hand_root / "params" / f"{sequence_key}.json")
    parameters = {
        side: _parameters(raw_parameters, side) for side in ("left", "right")
    }
    chosen = {
        side: _load_json(
            hand_root
            / "keypoints_3d"
            / sequence_key
            / f"chosen_frames_{side}.json"
        )
        for side in ("left", "right")
    }
    frame_index = build_bimanual_frame_index(
        chosen["left"], chosen["right"], parameters["left"], parameters["right"]
    )
    hands = {}
    hand_alignment = {}
    for side in ("left", "right"):
        reconstructed = reconstruct_mano_mesh_sequence(
            side, parameters[side], getattr(models, side)
        )
        dense_keypoints = read_keypoint_jsonl(
            hand_root / "keypoints_3d" / sequence_key / f"{side}.jsonl",
            coordinate_count=3,
        )
        hands[side], hand_alignment[side] = rigidly_align_mano_to_official_keypoints(
            side,
            reconstructed,
            frame_index,
            dense_keypoints,
        )
    object_track = load_object_pose_track(
        object_root / "pose" / "optimized_pose.json"
    )
    object_mesh = load_geometry_only_obj(
        Path(mesh_path), expected_sha256=expected_mesh_sha256
    )
    calibrations = read_gigahands_calibrations(hand_root / "optim_params.txt")
    if explicit_source is None:
        resolution = resolve_same_view_sources(
            hand_root,
            sequence_id=sequence_id,
            calibrations=calibrations,
            camera_order=[calibration.name for calibration in calibrations],
            rgb_sequence_root=(
                None if rgb_sequence_root is None else Path(rgb_sequence_root)
            ),
        )
        matches = [
            source
            for source in resolution.candidates
            if source.camera_name == camera_name
            and (expected_source_stem is None or source.stem == expected_source_stem)
        ]
    else:
        calibration_matches = [
            calibration
            for calibration in calibrations
            if calibration.name == explicit_source.camera_name
            and calibration.width == explicit_source.calibration.width
            and calibration.height == explicit_source.calibration.height
            and np.array_equal(calibration.intrinsic, explicit_source.calibration.intrinsic)
            and np.array_equal(calibration.distortion, explicit_source.calibration.distortion)
            and np.array_equal(calibration.rotation, explicit_source.calibration.rotation)
            and np.array_equal(calibration.translation, explicit_source.calibration.translation)
        ]
        if len(calibration_matches) != 1:
            raise ValueError("explicit source calibration differs from hand release")
        matches = []
        if explicit_source.camera_name == camera_name and (
            expected_source_stem is None or explicit_source.stem == expected_source_stem
        ):
            matches.append(explicit_source)
    if len(matches) != 1:
        raise ValueError(
            f"expected one exact source binding for {camera_name}, got {len(matches)}"
        )
    return PreparedSequence(
        sequence_name=sequence_name,
        sequence_id=sequence_id,
        source=matches[0],
        frame_index=frame_index,
        hands=hands,
        hand_alignment=hand_alignment,
        object_mesh=object_mesh,
        object_track=object_track,
    )
