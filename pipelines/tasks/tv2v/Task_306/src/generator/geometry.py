"""Pure analytical 2D ray intersections and reflection transforms."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from . import config
from .models import Absorber, Emitter, Mirror, Point, RaySegment, RaySolution, Target


@dataclass(frozen=True)
class RayHit:
    distance: float
    point: Point
    event: str
    object_id: str
    mirror: Mirror | None = None


def add(a: Point, b: Point) -> Point:
    return Point(a.x + b.x, a.y + b.y)


def subtract(a: Point, b: Point) -> Point:
    return Point(a.x - b.x, a.y - b.y)


def scale(value: Point, factor: float) -> Point:
    return Point(value.x * factor, value.y * factor)


def dot(a: Point, b: Point) -> float:
    return a.x * b.x + a.y * b.y


def cross(a: Point, b: Point) -> float:
    return a.x * b.y - a.y * b.x


def norm(value: Point) -> float:
    return math.hypot(value.x, value.y)


def normalize(value: Point) -> Point:
    length = norm(value)
    if not math.isfinite(length) or length <= config.RAY_EPSILON:
        raise ValueError("cannot normalize a zero or non-finite vector")
    return Point(value.x / length, value.y / length)


def point_at(origin: Point, direction: Point, distance: float) -> Point:
    return add(origin, scale(direction, distance))


def direction_from_degrees(angle_degrees: float) -> Point:
    angle = math.radians(angle_degrees)
    return Point(math.cos(angle), math.sin(angle))


def canonical_angle_degrees(angle_degrees: float) -> float:
    result = angle_degrees % 180.0
    return 0.0 if abs(result) < 1e-12 else result


def reflect(direction: Point, tangent: Point) -> Point:
    direction = normalize(direction)
    tangent = normalize(tangent)
    return normalize(subtract(scale(tangent, 2.0 * dot(direction, tangent)), direction))


def point_segment_distance(point: Point, start: Point, end: Point) -> float:
    delta = subtract(end, start)
    denominator = dot(delta, delta)
    if denominator <= config.RAY_EPSILON:
        return norm(subtract(point, start))
    fraction = max(0.0, min(1.0, dot(subtract(point, start), delta) / denominator))
    projection = add(start, scale(delta, fraction))
    return norm(subtract(point, projection))


def segment_segment_distance(a0: Point, a1: Point, b0: Point, b1: Point) -> float:
    if segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        point_segment_distance(a0, b0, b1),
        point_segment_distance(a1, b0, b1),
        point_segment_distance(b0, a0, a1),
        point_segment_distance(b1, a0, a1),
    )


def _orientation(a: Point, b: Point, c: Point) -> float:
    return cross(subtract(b, a), subtract(c, a))


def segments_intersect(a0: Point, a1: Point, b0: Point, b1: Point) -> bool:
    o1 = _orientation(a0, a1, b0)
    o2 = _orientation(a0, a1, b1)
    o3 = _orientation(b0, b1, a0)
    o4 = _orientation(b0, b1, a1)
    tolerance = config.GEOMETRY_TOLERANCE
    return (
        o1 > tolerance and o2 < -tolerance or o1 < -tolerance and o2 > tolerance
    ) and (o3 > tolerance and o4 < -tolerance or o3 < -tolerance and o4 > tolerance)


def ray_segment_intersection(
    origin: Point, direction: Point, start: Point, end: Point
) -> float | None:
    segment = subtract(end, start)
    denominator = cross(direction, segment)
    if abs(denominator) <= config.RAY_EPSILON:
        return None
    offset = subtract(start, origin)
    distance = cross(offset, segment) / denominator
    segment_fraction = cross(offset, direction) / denominator
    if distance <= config.RAY_EPSILON:
        return None
    if (
        not -config.GEOMETRY_TOLERANCE
        <= segment_fraction
        <= 1.0 + config.GEOMETRY_TOLERANCE
    ):
        return None
    return distance


def ray_circle_intersection(
    origin: Point, direction: Point, center: Point, radius: float
) -> float | None:
    offset = subtract(origin, center)
    projection = dot(offset, direction)
    constant = dot(offset, offset) - radius * radius
    discriminant = projection * projection - constant
    if discriminant < 0.0:
        return None
    root = math.sqrt(max(0.0, discriminant))
    candidates = [
        value
        for value in (-projection - root, -projection + root)
        if value > config.RAY_EPSILON
    ]
    return min(candidates) if candidates else None


def ray_aabb_intersection(
    origin: Point, direction: Point, minimum: Point, maximum: Point
) -> float | None:
    near = -math.inf
    far = math.inf
    for coordinate, velocity, low, high in (
        (origin.x, direction.x, minimum.x, maximum.x),
        (origin.y, direction.y, minimum.y, maximum.y),
    ):
        if abs(velocity) <= config.RAY_EPSILON:
            if coordinate < low or coordinate > high:
                return None
            continue
        first = (low - coordinate) / velocity
        second = (high - coordinate) / velocity
        if first > second:
            first, second = second, first
        near = max(near, first)
        far = min(far, second)
        if near > far:
            return None
    if far <= config.RAY_EPSILON:
        return None
    return near if near > config.RAY_EPSILON else far


def ray_boundary_intersection(origin: Point, direction: Point) -> float:
    distances: list[float] = []
    for coordinate, velocity in ((origin.x, direction.x), (origin.y, direction.y)):
        if velocity > config.RAY_EPSILON:
            distances.append((config.FIELD_MAX - coordinate) / velocity)
        elif velocity < -config.RAY_EPSILON:
            distances.append((config.FIELD_MIN - coordinate) / velocity)
    positive = [distance for distance in distances if distance > config.RAY_EPSILON]
    if not positive:
        raise ValueError("ray has no finite forward boundary intersection")
    return min(positive)


def _mirror_reflection_error(incoming: Point, outgoing: Point, mirror: Mirror) -> float:
    tangent = normalize(subtract(mirror.endpoint_b, mirror.endpoint_a))
    expected = reflect(incoming, tangent)
    cosine = max(-1.0, min(1.0, dot(expected, normalize(outgoing))))
    return math.degrees(math.acos(cosine))


def _nearest_hit(
    origin: Point,
    direction: Point,
    mirrors: Iterable[Mirror],
    absorbers: Iterable[Absorber],
    target: Target,
    *,
    ignored_mirror_id: str | None,
) -> RayHit:
    hits: list[RayHit] = []
    for mirror in mirrors:
        if mirror.object_id == ignored_mirror_id:
            continue
        distance = ray_segment_intersection(
            origin, direction, mirror.endpoint_a, mirror.endpoint_b
        )
        if distance is not None:
            hits.append(
                RayHit(
                    distance,
                    point_at(origin, direction, distance),
                    "reflection",
                    mirror.object_id,
                    mirror,
                )
            )
    for absorber in absorbers:
        distance = ray_aabb_intersection(
            origin, direction, absorber.minimum, absorber.maximum
        )
        if distance is not None:
            hits.append(
                RayHit(
                    distance,
                    point_at(origin, direction, distance),
                    "absorber",
                    absorber.object_id,
                )
            )
    target_distance = ray_circle_intersection(
        origin, direction, target.center, target.radius
    )
    if target_distance is not None:
        hits.append(
            RayHit(
                target_distance,
                point_at(origin, direction, target_distance),
                "target",
                "target",
            )
        )
    boundary_distance = ray_boundary_intersection(origin, direction)
    hits.append(
        RayHit(
            boundary_distance,
            point_at(origin, direction, boundary_distance),
            "boundary",
            "field-boundary",
        )
    )
    hits.sort(key=lambda item: (item.distance, item.event, item.object_id))
    if len(hits) > 1 and abs(hits[0].distance - hits[1].distance) <= 1e-5:
        raise ValueError("ray solution is not unique: two intersections tie")
    return hits[0]


def trace_ray(
    emitter: Emitter,
    mirrors: Iterable[Mirror],
    absorbers: Iterable[Absorber],
    target: Target,
) -> RaySolution:
    mirrors = tuple(mirrors)
    absorbers = tuple(absorbers)
    start = emitter.origin
    direction = normalize(emitter.direction)
    cumulative = 0.0
    reflected = 0
    ignored_mirror_id: str | None = None
    segments: list[RaySegment] = []
    while True:
        hit = _nearest_hit(
            start,
            direction,
            mirrors,
            absorbers,
            target,
            ignored_mirror_id=ignored_mirror_id,
        )
        if not math.isfinite(hit.distance) or hit.distance <= config.RAY_EPSILON:
            raise ValueError(
                "ray solution contains a non-finite or zero-length segment"
            )
        outgoing: Point | None = None
        reflection_error: float | None = None
        if hit.event == "reflection":
            if hit.mirror is None:
                raise AssertionError("reflection hit lost its mirror")
            if reflected >= config.MAX_REFLECTIONS:
                raise ValueError("ray reached the reflection limit without terminating")
            tangent = normalize(subtract(hit.mirror.endpoint_b, hit.mirror.endpoint_a))
            outgoing = reflect(direction, tangent)
            reflection_error = _mirror_reflection_error(direction, outgoing, hit.mirror)
        segment = RaySegment(
            start=start,
            end=hit.point,
            length=hit.distance,
            cumulative_start=cumulative,
            cumulative_end=cumulative + hit.distance,
            event=hit.event,
            object_id=hit.object_id,
            incoming_direction=direction,
            outgoing_direction=outgoing,
            reflection_angle_error_degrees=reflection_error,
        )
        segments.append(segment)
        cumulative += hit.distance
        if hit.event != "reflection":
            return RaySolution(
                segments=tuple(segments),
                termination=hit.event,
                terminal_object_id=hit.object_id,
                hit_target=hit.event == "target",
                reflection_count=reflected,
                total_length=cumulative,
            )
        reflected += 1
        ignored_mirror_id = hit.object_id
        direction = outgoing  # type: ignore[assignment]
        start = hit.point
