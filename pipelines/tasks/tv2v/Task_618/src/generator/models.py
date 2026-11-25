"""Task_618 candidate scene and calibrated camera models."""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import config
from .geometry import Vec3, add, cross, dot, normalize, rotate_z, scale, subtract


@dataclass(frozen=True)
class Camera:
    profile: config.CameraProfile
    position: Vec3
    target: Vec3
    right: Vec3
    up: Vec3
    forward: Vec3

    def project(self, point: Vec3) -> tuple[float, float, float]:
        relative = subtract(point, self.position)
        depth = dot(relative, self.forward)
        if depth <= 1e-6:
            raise ValueError("point lies behind the calibrated camera")
        x = config.WIDTH / 2.0 + self.profile.focal_px * dot(relative, self.right) / depth
        y = config.HEIGHT / 2.0 - self.profile.focal_px * dot(relative, self.up) / depth
        return (x, y, depth)


@dataclass(frozen=True)
class Scene:
    candidate_index: int
    seed: int
    candidate_id: str
    product: config.ProductProfile
    camera_profile: config.CameraProfile
    scenario: str
    variant: config.SceneVariant
    camera: Camera
    marker_center_local: Vec3

    def angle_radians(self, frame_index: int) -> float:
        if not 0 <= frame_index < config.NUM_FRAMES:
            raise ValueError("frame index outside the frozen video")
        fraction = frame_index / float(config.NUM_FRAMES - 1)
        start_degrees = config.ORBIT_START_DEGREES
        end_degrees = config.ORBIT_END_DEGREES
        if self.variant.reverse_orbit:
            start_degrees, end_degrees = end_degrees, start_degrees
        start = math.radians(start_degrees + self.variant.orbit_offset_degrees)
        end = math.radians(end_degrees + self.variant.orbit_offset_degrees)
        return start + (end - start) * fraction

    def transform_local(self, point: Vec3, frame_index: int) -> Vec3:
        return rotate_z(point, self.angle_radians(frame_index))

    def product_corners(self, frame_index: int) -> tuple[Vec3, ...]:
        half_width = self.product.width_cm / 2.0
        half_depth = self.product.depth_cm / 2.0
        local = (
            Vec3(-half_width, -half_depth, 0.0),
            Vec3(half_width, -half_depth, 0.0),
            Vec3(half_width, half_depth, 0.0),
            Vec3(-half_width, half_depth, 0.0),
            Vec3(-half_width, -half_depth, self.product.height_cm),
            Vec3(half_width, -half_depth, self.product.height_cm),
            Vec3(half_width, half_depth, self.product.height_cm),
            Vec3(-half_width, half_depth, self.product.height_cm),
        )
        return tuple(self.transform_local(point, frame_index) for point in local)

    def marker_corners(self, frame_index: int) -> tuple[Vec3, ...]:
        half = config.MARKER_SIZE_CM / 2.0
        center = self.marker_center_local
        local = (
            add(center, Vec3(-half, -half, 0.06)),
            add(center, Vec3(half, -half, 0.06)),
            add(center, Vec3(half, half, 0.06)),
            add(center, Vec3(-half, half, 0.06)),
        )
        return tuple(self.transform_local(point, frame_index) for point in local)

    def optional_json(self) -> dict[str, object]:
        return {
            "candidate_index": self.candidate_index,
            "seed": self.seed,
            "product_profile": self.product.key,
            "product_label": self.product.label,
            "dimensions_cm": {
                "width": self.product.width_cm,
                "depth": self.product.depth_cm,
                "height": self.product.height_cm,
            },
            "camera_profile": self.camera_profile.key,
            "camera": {
                "position_cm": self.camera.position.as_list(),
                "target_cm": self.camera.target.as_list(),
                "focal_px": self.camera_profile.focal_px,
                "azimuth_degrees": self.camera_profile.azimuth_degrees,
                "resolution": [config.WIDTH, config.HEIGHT],
            },
            "scenario": self.scenario,
            "scene_variant": self.variant.key,
            "marker_size_cm": config.MARKER_SIZE_CM,
            "marker_center_local_cm": self.marker_center_local.as_list(),
            "orbit_degrees": [
                round(math.degrees(self.angle_radians(0)), 9),
                round(math.degrees(self.angle_radians(config.NUM_FRAMES - 1)), 9),
            ],
        }


def _camera(profile: config.CameraProfile, product_height_cm: float) -> Camera:
    elevation = math.radians(profile.elevation_degrees)
    azimuth = math.radians(profile.azimuth_degrees)
    focus_z = product_height_cm * 0.48
    horizontal_distance = profile.distance_cm * math.cos(elevation)
    position = Vec3(
        horizontal_distance * math.sin(azimuth),
        -horizontal_distance * math.cos(azimuth),
        focus_z + profile.distance_cm * math.sin(elevation),
    )
    target = Vec3(0.0, 0.0, focus_z)
    forward = normalize(subtract(target, position))
    right = normalize(cross(forward, Vec3(0.0, 0.0, 1.0)))
    up = normalize(cross(right, forward))
    return Camera(
        profile=profile,
        position=position,
        target=target,
        right=right,
        up=up,
        forward=forward,
    )


def construct_scene(candidate_index: int) -> Scene:
    stratum = config.candidate_stratum(candidate_index)
    product = stratum.product
    marker_x_factor = stratum.variant.marker_x_factor
    marker_gap_cm = stratum.variant.marker_gap_cm
    if stratum.scenario == "measurable_boundary":
        marker_x_factor -= 0.04
        marker_gap_cm -= 1.75
    marker_x = product.width_cm * marker_x_factor
    marker_y = -product.depth_cm / 2.0 - marker_gap_cm
    return Scene(
        candidate_index=candidate_index,
        seed=config.candidate_seed(candidate_index),
        candidate_id=config.candidate_id(candidate_index),
        product=product,
        camera_profile=stratum.camera,
        scenario=stratum.scenario,
        variant=stratum.variant,
        camera=_camera(stratum.camera, product.height_cm),
        marker_center_local=Vec3(marker_x, marker_y, 0.0),
    )


def validate_scene(scene: Scene) -> None:
    expected = config.candidate_stratum(scene.candidate_index)
    if scene.seed != config.candidate_seed(scene.candidate_index):
        raise ValueError("scene seed drifted from the canonical candidate mapping")
    if scene.candidate_id != config.candidate_id(scene.candidate_index):
        raise ValueError("scene candidate ID drifted")
    if (scene.product, scene.camera_profile, scene.scenario, scene.variant) != (
        expected.product,
        expected.camera,
        expected.scenario,
        expected.variant,
    ):
        raise ValueError("scene stratum drifted")
    if min(
        scene.product.width_cm,
        scene.product.depth_cm,
        scene.product.height_cm,
    ) <= 0.0:
        raise ValueError("product dimensions must be positive")
    for frame_index in (0, config.NUM_FRAMES // 2, config.NUM_FRAMES - 1):
        projected = [scene.camera.project(point) for point in scene.product_corners(frame_index)]
        if any(not all(math.isfinite(value) for value in point) for point in projected):
            raise ValueError("non-finite calibrated product projection")
        if any(point[2] <= 0.0 for point in projected):
            raise ValueError("product leaves the calibrated camera frustum")
