"""Exact mesh-level separation plus auditable per-vertex surface distances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from trimesh.collision import CollisionManager
from trimesh.proximity import ProximityQuery, closest_point


@dataclass(frozen=True)
class MeshSurfaceDistance:
    """Raw metric geometry evidence; threshold classification is deliberately separate."""

    signed_minimum_distance_m: float
    minimum_distance_m: float
    intersects: bool
    hand_to_object_vertex_distances_m: np.ndarray | None
    object_to_hand_vertex_distances_m: np.ndarray | None
    nearest_hand_point_object_local_m: np.ndarray
    nearest_object_point_object_local_m: np.ndarray
    nearest_hand_face_index: int | None
    nearest_object_face_index: int | None
    intersection_points_object_local_m: np.ndarray
    hand_intersection_face_indices: np.ndarray
    object_intersection_face_indices: np.ndarray


class StaticObjectDistanceContext:
    """Reusable object-local BVHs for a rigid object observed across many frames."""

    def __init__(self, object_mesh):
        self.object_mesh = object_mesh
        self.collision = CollisionManager()
        self.collision.add_object("object", object_mesh)
        self.proximity = ProximityQuery(object_mesh)

    def measure(
        self,
        hand_vertices_world,
        hand_faces,
        object_rotation,
        object_translation,
        *,
        minimum_triangle_area_m2,
        include_hand_to_object=True,
        include_object_to_hand=True,
    ):
        """Measure in object-local coordinates, where distances are rigid-transform invariant."""

        rotation = np.asarray(object_rotation, dtype=np.float64)
        translation = np.asarray(object_translation, dtype=np.float64)
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("object rotation/translation shapes must be (3,3)/(3,)")
        if (
            not np.isfinite(rotation).all()
            or not np.isfinite(translation).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0.0, atol=1e-8)
            or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-8)
        ):
            raise ValueError(
                "object transform must contain a finite proper rotation and translation"
            )
        if not isinstance(include_hand_to_object, bool) or not isinstance(
            include_object_to_hand, bool
        ):
            raise ValueError("directional-distance flags must be boolean")

        hand_vertices_world = np.asarray(hand_vertices_world, dtype=np.float64)
        if hand_vertices_world.ndim != 2 or hand_vertices_world.shape[1] != 3:
            raise ValueError("hand vertices must have shape (N,3)")
        # object_world = object_local @ rotation.T + translation
        hand_vertices_local = (hand_vertices_world - translation) @ rotation
        hand_mesh = _validated_mesh(
            "hand", hand_vertices_local, hand_faces, minimum_triangle_area_m2
        )

        fcl_distance, distance_data = self.collision.min_distance_single(
            hand_mesh,
            return_data=True,
        )
        fcl_distance = float(fcl_distance)
        intersects, contact_data = self.collision.in_collision_single(
            hand_mesh,
            return_data=True,
        )
        intersects = bool(intersects)
        if not np.isfinite(fcl_distance):
            raise ValueError("mesh distance query returned an invalid value")
        nearest_hand_point = np.asarray(
            distance_data.point("__external"), dtype=np.float64
        )
        nearest_object_point = np.asarray(
            distance_data.point("object"), dtype=np.float64
        )
        if (
            nearest_hand_point.shape != (3,)
            or nearest_object_point.shape != (3,)
            or not np.isfinite(nearest_hand_point).all()
            or not np.isfinite(nearest_object_point).all()
        ):
            raise ValueError("mesh distance query returned invalid nearest points")

        def valid_face_index(raw_index, face_count):
            index = int(raw_index)
            return index if 0 <= index < face_count else None

        nearest_hand_face = valid_face_index(
            distance_data.index("__external"), len(hand_mesh.faces)
        )
        nearest_object_face = valid_face_index(
            distance_data.index("object"), len(self.object_mesh.faces)
        )
        intersection_points = []
        hand_intersection_faces = []
        object_intersection_faces = []
        for contact in contact_data:
            point = np.asarray(contact.point, dtype=np.float64)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError(
                    "mesh collision query returned an invalid contact point"
                )
            intersection_points.append(point)
            hand_face = valid_face_index(
                contact.index("__external"), len(hand_mesh.faces)
            )
            object_face = valid_face_index(
                contact.index("object"), len(self.object_mesh.faces)
            )
            if hand_face is not None:
                hand_intersection_faces.append(hand_face)
            if object_face is not None:
                object_intersection_faces.append(object_face)
        if intersects and not intersection_points:
            raise ValueError(
                "mesh collision query reported intersection without contact evidence"
            )
        hand_distances = None
        if include_hand_to_object:
            _, hand_distances, _ = self.proximity.on_surface(hand_mesh.vertices)
            hand_distances = np.asarray(hand_distances, dtype=np.float64)
        object_distances = None
        if include_object_to_hand:
            _, object_distances, _ = closest_point(hand_mesh, self.object_mesh.vertices)
            object_distances = np.asarray(object_distances, dtype=np.float64)
        if (
            hand_distances is not None
            and (not np.isfinite(hand_distances).all() or np.any(hand_distances < 0))
        ) or (
            object_distances is not None
            and (
                not np.isfinite(object_distances).all() or np.any(object_distances < 0)
            )
        ):
            raise ValueError("vertex-to-surface query returned invalid distances")
        return MeshSurfaceDistance(
            signed_minimum_distance_m=fcl_distance,
            minimum_distance_m=max(fcl_distance, 0.0),
            intersects=intersects,
            hand_to_object_vertex_distances_m=hand_distances,
            object_to_hand_vertex_distances_m=object_distances,
            nearest_hand_point_object_local_m=_readonly(nearest_hand_point),
            nearest_object_point_object_local_m=_readonly(nearest_object_point),
            nearest_hand_face_index=nearest_hand_face,
            nearest_object_face_index=nearest_object_face,
            intersection_points_object_local_m=_readonly(
                np.asarray(intersection_points, dtype=np.float64).reshape(-1, 3)
            ),
            hand_intersection_face_indices=_readonly(
                np.unique(hand_intersection_faces), dtype=np.int64
            ),
            object_intersection_face_indices=_readonly(
                np.unique(object_intersection_faces), dtype=np.int64
            ),
        )


def _readonly(values, *, dtype=None):
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _validated_mesh(name, vertices, faces, minimum_triangle_area_m2):
    vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError(f"{name} vertices must have shape (N,3) with N >= 3")
    if not np.isfinite(vertices).all():
        raise ValueError(f"{name} vertices contain non-finite values")
    if raw_faces.ndim != 2 or raw_faces.shape[1] != 3 or len(raw_faces) < 1:
        raise ValueError(f"{name} faces must have shape (M,3) with M >= 1")
    if not np.issubdtype(raw_faces.dtype, np.integer):
        raise ValueError(f"{name} faces must contain integer vertex indices")
    faces = raw_faces.astype(np.int64, copy=False)
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError(f"{name} faces contain out-of-range vertex indices")
    if not np.isfinite(minimum_triangle_area_m2) or minimum_triangle_area_m2 <= 0:
        raise ValueError("minimum_triangle_area_m2 must be finite and positive")

    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    if np.any(areas < minimum_triangle_area_m2):
        raise ValueError(
            f"{name} contains triangles below minimum area {minimum_triangle_area_m2} m^2"
        )
    return trimesh.Trimesh(
        vertices=vertices, faces=faces, process=False, validate=False
    )


def measure_mesh_surface_distance(
    hand_vertices,
    hand_faces,
    object_vertices,
    object_faces,
    *,
    minimum_triangle_area_m2,
):
    """Measure exact mesh separation and directional vertex-to-triangle distances.

    The FCL mesh query catches face/edge intersections that vertex-only proximity can miss.  Its
    signed result is retained as audit evidence; classification uses the clamped non-negative
    surface separation.  Directional arrays support later patch visualization but do not replace
    the exact mesh-level query.
    """

    object_mesh = _validated_mesh(
        "object", object_vertices, object_faces, minimum_triangle_area_m2
    )
    return StaticObjectDistanceContext(object_mesh).measure(
        hand_vertices,
        hand_faces,
        np.eye(3),
        np.zeros(3),
        minimum_triangle_area_m2=minimum_triangle_area_m2,
        include_object_to_hand=True,
    )


def build_static_object_distance_context(
    object_vertices,
    object_faces,
    *,
    minimum_triangle_area_m2,
) -> StaticObjectDistanceContext:
    """Validate one base object mesh and construct reusable collision/proximity trees."""

    object_mesh = _validated_mesh(
        "object", object_vertices, object_faces, minimum_triangle_area_m2
    )
    return StaticObjectDistanceContext(object_mesh)
