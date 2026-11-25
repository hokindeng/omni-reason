"""Deterministic scene construction with independent analytical validation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import TypeVar

from . import config
from .geometry import (
    add,
    canonical_angle_degrees,
    direction_from_degrees,
    dot,
    norm,
    normalize,
    point_at,
    point_segment_distance,
    ray_boundary_intersection,
    reflect,
    scale,
    segment_segment_distance,
    subtract,
    trace_ray,
)
from .models import Absorber, Emitter, Mirror, Point, Scene, Target

T = TypeVar("T")
MIN_PATH_SEGMENT = 42.0
MAX_PATH_SEGMENT = 70.0
MIN_TURN_DEGREES = 34.0
MAX_TURN_DEGREES = 142.0
MAX_CONSTRUCTION_ATTEMPTS = 512


class DeterministicRNG:
    """Counter-mode SHA-256 generator, independent of Python's random module."""

    def __init__(self, namespace: str) -> None:
        self._key = namespace.encode("ascii")
        self._counter = 0

    def _uint64(self) -> int:
        payload = self._key + b":" + str(self._counter).encode("ascii")
        self._counter += 1
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")

    def unit(self) -> float:
        return self._uint64() / float(1 << 64)

    def uniform(self, low: float, high: float) -> float:
        if high < low:
            raise ValueError("invalid deterministic uniform interval")
        return low + (high - low) * self.unit()

    def integer(self, low: int, high_inclusive: int) -> int:
        if high_inclusive < low:
            raise ValueError("invalid deterministic integer interval")
        width = high_inclusive - low + 1
        return low + self._uint64() % width

    def choice(self, values: Sequence[T]) -> T:
        if not values:
            raise ValueError("cannot choose from an empty sequence")
        return values[self._uint64() % len(values)]


def _box_exit_distance(
    origin: Point, direction: Point, minimum: float, maximum: float
) -> float:
    candidates: list[float] = []
    for coordinate, velocity in ((origin.x, direction.x), (origin.y, direction.y)):
        if velocity > config.RAY_EPSILON:
            candidates.append((maximum - coordinate) / velocity)
        elif velocity < -config.RAY_EPSILON:
            candidates.append((minimum - coordinate) / velocity)
    positive = [value for value in candidates if value > config.RAY_EPSILON]
    if not positive:
        return 0.0
    return min(positive)


def _inside(point: Point, minimum: float, maximum: float) -> bool:
    return minimum <= point.x <= maximum and minimum <= point.y <= maximum


def _mirror_from_center(
    object_id: str,
    center: Point,
    tangent_angle_degrees: float,
    *,
    path_order: int | None,
) -> Mirror:
    tangent = direction_from_degrees(tangent_angle_degrees)
    half = scale(tangent, config.MIRROR_HALF_LENGTH)
    return Mirror(
        object_id=object_id,
        center=center,
        endpoint_a=subtract(center, half),
        endpoint_b=add(center, half),
        tangent_angle_degrees=canonical_angle_degrees(tangent_angle_degrees),
        path_order=path_order,
    )


def _turn_degrees(incoming: Point, outgoing: Point) -> float:
    cosine = max(-1.0, min(1.0, dot(normalize(incoming), normalize(outgoing))))
    return math.degrees(math.acos(cosine))


def _path_clearance_ok(
    new_start: Point,
    new_end: Point,
    prior_segments: Sequence[tuple[Point, Point]],
) -> bool:
    if any(
        norm(subtract(new_end, point)) < 30.0
        for segment in prior_segments
        for point in segment
    ):
        return False
    for prior_start, prior_end in prior_segments[:-1]:
        if segment_segment_distance(new_start, new_end, prior_start, prior_end) < 10.0:
            return False
    return True


def _select_tangent(
    rng: DeterministicRNG,
    point: Point,
    incoming: Point,
    precision_degrees: float,
    *,
    final_bounce: bool,
    outcome: str,
    cumulative_before_terminal: float,
) -> tuple[float, Point]:
    candidates: list[tuple[float, Point]] = []
    count = round(180.0 / precision_degrees)
    for index in range(count):
        tangent_angle = index * precision_degrees
        tangent = direction_from_degrees(tangent_angle)
        outgoing = reflect(incoming, tangent)
        turn = _turn_degrees(incoming, outgoing)
        if not MIN_TURN_DEGREES <= turn <= MAX_TURN_DEGREES:
            continue
        if final_bounce and outcome == "boundary":
            remaining = ray_boundary_intersection(point, outgoing)
            if not 28.0 <= remaining <= 150.0:
                continue
            if (
                cumulative_before_terminal + remaining
                > config.MAX_VISIBLE_DISTANCE - 4.0
            ):
                continue
        else:
            clearance = _box_exit_distance(
                point,
                outgoing,
                config.BOUNCE_MARGIN,
                config.FIELD_MAX - config.BOUNCE_MARGIN + config.FIELD_MIN,
            )
            if clearance < MIN_PATH_SEGMENT + 12.0:
                continue
        candidates.append((tangent_angle, outgoing))
    if not candidates:
        raise ValueError("no quantized mirror angle supports a valid outgoing ray")
    return rng.choice(candidates)


def _construct_path(
    rng: DeterministicRNG,
    reflection_count: int,
    precision_degrees: float,
    outcome: str,
) -> tuple[Emitter, list[Mirror], list[tuple[Point, Point]], Point, Point]:
    emitter_origin = Point(
        rng.uniform(54.0, 202.0),
        rng.uniform(54.0, 202.0),
    )
    direction_steps = round(360.0 / precision_degrees)
    initial_angle = rng.integer(0, direction_steps - 1) * precision_degrees
    direction = normalize(direction_from_degrees(initial_angle))
    emitter = Emitter(emitter_origin, direction)
    current = emitter_origin
    path_segments: list[tuple[Point, Point]] = []
    path_mirrors: list[Mirror] = []
    cumulative = 0.0

    for reflection_index in range(reflection_count):
        clearance = _box_exit_distance(
            current,
            direction,
            config.BOUNCE_MARGIN,
            config.FIELD_MAX - config.BOUNCE_MARGIN + config.FIELD_MIN,
        )
        maximum = min(MAX_PATH_SEGMENT, clearance - 5.0)
        if maximum < MIN_PATH_SEGMENT:
            raise ValueError("insufficient room for the next reflection segment")
        distance = rng.uniform(MIN_PATH_SEGMENT, maximum)
        bounce = point_at(current, direction, distance)
        if not _inside(
            bounce,
            config.BOUNCE_MARGIN,
            config.FIELD_MAX - config.BOUNCE_MARGIN + config.FIELD_MIN,
        ):
            raise ValueError("constructed reflection point left the bounce-safe field")
        if path_segments and not _path_clearance_ok(current, bounce, path_segments):
            raise ValueError("constructed path self-approaches or crosses")
        path_segments.append((current, bounce))
        cumulative += distance
        tangent_angle, outgoing = _select_tangent(
            rng,
            bounce,
            direction,
            precision_degrees,
            final_bounce=reflection_index == reflection_count - 1,
            outcome=outcome,
            cumulative_before_terminal=cumulative,
        )
        mirror = _mirror_from_center(
            f"mirror-{reflection_index:02d}",
            bounce,
            tangent_angle,
            path_order=reflection_index,
        )
        if any(
            segment_segment_distance(
                mirror.endpoint_a,
                mirror.endpoint_b,
                previous.endpoint_a,
                previous.endpoint_b,
            )
            < 8.0
            for previous in path_mirrors
        ):
            raise ValueError("constructed mirrors overlap")
        for prior_start, prior_end in path_segments[:-1]:
            if (
                segment_segment_distance(
                    mirror.endpoint_a, mirror.endpoint_b, prior_start, prior_end
                )
                < 7.0
            ):
                raise ValueError("a mirror crosses an earlier ray segment")
        path_mirrors.append(mirror)
        current = bounce
        direction = outgoing

    return emitter, path_mirrors, path_segments, current, direction


def _object_clearance(
    center: Point,
    radius: float,
    path_segments: Sequence[tuple[Point, Point]],
    mirrors: Sequence[Mirror],
    absorbers: Sequence[Absorber],
    emitter: Emitter,
) -> bool:
    if norm(subtract(center, emitter.origin)) < radius + 25.0:
        return False
    if any(
        point_segment_distance(center, start, end) < radius + 10.0
        for start, end in path_segments
    ):
        return False
    if any(
        point_segment_distance(center, mirror.endpoint_a, mirror.endpoint_b)
        < radius + 9.0
        for mirror in mirrors
    ):
        return False
    for absorber in absorbers:
        absorber_center = Point(
            (absorber.minimum.x + absorber.maximum.x) / 2.0,
            (absorber.minimum.y + absorber.maximum.y) / 2.0,
        )
        absorber_radius = (
            math.hypot(
                absorber.maximum.x - absorber.minimum.x,
                absorber.maximum.y - absorber.minimum.y,
            )
            / 2.0
        )
        if norm(subtract(center, absorber_center)) < radius + absorber_radius + 6.0:
            return False
    return True


def _place_off_path_target(
    rng: DeterministicRNG,
    path_segments: Sequence[tuple[Point, Point]],
    mirrors: Sequence[Mirror],
    absorbers: Sequence[Absorber],
    emitter: Emitter,
) -> Target:
    for _ in range(256):
        center = Point(
            rng.uniform(config.TERMINAL_MARGIN + 2.0, config.FIELD_MAX - 12.0),
            rng.uniform(config.TERMINAL_MARGIN + 2.0, config.FIELD_MAX - 12.0),
        )
        if _object_clearance(
            center,
            config.TARGET_RADIUS,
            path_segments,
            mirrors,
            absorbers,
            emitter,
        ):
            return Target(center, config.TARGET_RADIUS)
    raise ValueError("unable to place a non-interfering negative target")


def _place_distractor_mirrors(
    rng: DeterministicRNG,
    desired_count: int,
    precision_degrees: float,
    path_segments: Sequence[tuple[Point, Point]],
    mirrors: list[Mirror],
    emitter: Emitter,
) -> None:
    attempts = 0
    count = round(180.0 / precision_degrees)
    while len(mirrors) < desired_count and attempts < 2048:
        attempts += 1
        center = Point(
            rng.uniform(config.BOUNCE_MARGIN, config.FIELD_MAX - 19.0),
            rng.uniform(config.BOUNCE_MARGIN, config.FIELD_MAX - 19.0),
        )
        angle = rng.integer(0, count - 1) * precision_degrees
        mirror = _mirror_from_center(
            f"mirror-{len(mirrors):02d}", center, angle, path_order=None
        )
        if norm(subtract(center, emitter.origin)) < 28.0:
            continue
        if any(
            point_segment_distance(center, start, end) < 16.0
            for start, end in path_segments
        ):
            continue
        if any(
            segment_segment_distance(
                mirror.endpoint_a,
                mirror.endpoint_b,
                prior.endpoint_a,
                prior.endpoint_b,
            )
            < 10.0
            for prior in mirrors
        ):
            continue
        mirrors.append(mirror)
    if len(mirrors) != desired_count:
        raise ValueError("unable to place all distractor mirrors")


def _place_distractor_absorbers(
    rng: DeterministicRNG,
    desired_count: int,
    path_segments: Sequence[tuple[Point, Point]],
    mirrors: Sequence[Mirror],
    absorbers: list[Absorber],
    emitter: Emitter,
) -> None:
    attempts = 0
    while len(absorbers) < desired_count and attempts < 1024:
        attempts += 1
        width = rng.uniform(14.0, 22.0)
        height = rng.uniform(14.0, 22.0)
        center = Point(
            rng.uniform(config.FIELD_MIN + width, config.FIELD_MAX - width),
            rng.uniform(config.FIELD_MIN + height, config.FIELD_MAX - height),
        )
        radius = math.hypot(width, height) / 2.0
        if not _object_clearance(
            center, radius, path_segments, mirrors, absorbers, emitter
        ):
            continue
        absorbers.append(
            Absorber(
                object_id=f"absorber-{len(absorbers):02d}",
                minimum=Point(center.x - width / 2.0, center.y - height / 2.0),
                maximum=Point(center.x + width / 2.0, center.y + height / 2.0),
                terminal=False,
            )
        )
    if len(absorbers) != desired_count:
        raise ValueError("unable to place all distractor absorbers")


def _construct_candidate_attempt(candidate_index: int, attempt: int) -> Scene:
    stratum = config.candidate_stratum(candidate_index)
    seed = config.candidate_seed(candidate_index)
    rng = DeterministicRNG(f"task306:{seed}:attempt:{attempt}")
    emitter, path_mirrors, path_segments, terminal_start, terminal_direction = (
        _construct_path(
            rng,
            stratum.reflection_count,
            stratum.angle_precision_degrees,
            stratum.outcome,
        )
    )
    mirrors = list(path_mirrors)
    _place_distractor_mirrors(
        rng,
        stratum.mirror_count,
        stratum.angle_precision_degrees,
        path_segments,
        mirrors,
        emitter,
    )

    absorbers: list[Absorber] = []
    if stratum.outcome in {"target", "absorber"}:
        boundary_clearance = ray_boundary_intersection(
            terminal_start, terminal_direction
        )
        maximum = min(76.0, boundary_clearance - 22.0)
        if maximum < 38.0:
            raise ValueError("insufficient room for the terminal object")
        terminal_center_distance = rng.uniform(38.0, maximum)
        terminal_center = point_at(
            terminal_start, terminal_direction, terminal_center_distance
        )
        terminal_path_end = terminal_center
        path_segments.append((terminal_start, terminal_path_end))
        if stratum.outcome == "target":
            target = Target(terminal_center, config.TARGET_RADIUS)
        else:
            half = rng.uniform(7.0, 10.0)
            absorbers.append(
                Absorber(
                    object_id="absorber-00",
                    minimum=Point(terminal_center.x - half, terminal_center.y - half),
                    maximum=Point(terminal_center.x + half, terminal_center.y + half),
                    terminal=True,
                )
            )
            target = _place_off_path_target(
                rng, path_segments, mirrors, absorbers, emitter
            )
    else:
        boundary_distance = ray_boundary_intersection(
            terminal_start, terminal_direction
        )
        terminal_path_end = point_at(
            terminal_start, terminal_direction, boundary_distance
        )
        path_segments.append((terminal_start, terminal_path_end))
        target = _place_off_path_target(rng, path_segments, mirrors, absorbers, emitter)

    desired_absorber_count = 2 if stratum.outcome == "absorber" else 1 + (seed % 2)
    _place_distractor_absorbers(
        rng,
        desired_absorber_count,
        path_segments,
        mirrors,
        absorbers,
        emitter,
    )
    solution = trace_ray(emitter, mirrors, absorbers, target)
    scene = Scene(
        candidate_index=candidate_index,
        candidate_id=config.candidate_id(candidate_index),
        seed=seed,
        construction_attempt=attempt,
        outcome=stratum.outcome,
        requested_reflection_count=stratum.reflection_count,
        mirror_count=stratum.mirror_count,
        angle_precision_degrees=stratum.angle_precision_degrees,
        emitter=emitter,
        mirrors=tuple(mirrors),
        absorbers=tuple(absorbers),
        target=target,
        solution=solution,
    )
    validate_scene(scene)
    return scene


def construct_scene(candidate_index: int) -> Scene:
    failures: list[str] = []
    for attempt in range(MAX_CONSTRUCTION_ATTEMPTS):
        try:
            return _construct_candidate_attempt(candidate_index, attempt)
        except ValueError as exc:
            if len(failures) < 3:
                failures.append(str(exc))
    raise ValueError(
        f"candidate {candidate_index} failed {MAX_CONSTRUCTION_ATTEMPTS} deterministic "
        f"construction attempts; first failures: {failures}"
    )


def validate_scene(scene: Scene) -> None:
    stratum = config.candidate_stratum(scene.candidate_index)
    if scene.seed != config.candidate_seed(scene.candidate_index):
        raise ValueError("scene seed does not match candidate index")
    if scene.candidate_id != config.candidate_id(scene.candidate_index):
        raise ValueError("scene candidate ID does not match canonical mapping")
    if (
        scene.outcome != stratum.outcome
        or scene.requested_reflection_count != stratum.reflection_count
        or scene.mirror_count != stratum.mirror_count
        or scene.angle_precision_degrees != stratum.angle_precision_degrees
    ):
        raise ValueError("scene difficulty stratum drift")
    if len(scene.mirrors) != scene.mirror_count:
        raise ValueError("scene mirror count drift")
    if not config.MIN_MIRRORS <= len(scene.mirrors) <= config.MAX_MIRRORS:
        raise ValueError("scene mirror count is outside the frozen range")
    if scene.solution.reflection_count != scene.requested_reflection_count:
        raise ValueError(
            "analytical ray trace did not realize the requested reflections"
        )
    if scene.solution.termination != scene.outcome:
        raise ValueError("analytical ray trace reached the wrong terminal outcome")
    if scene.solution.hit_target != (scene.outcome == "target"):
        raise ValueError("target-hit result disagrees with the outcome stratum")
    if scene.solution.total_length > config.MAX_VISIBLE_DISTANCE - 2.0:
        raise ValueError("ray does not finish within the frozen video duration")
    if scene.solution.segments[0].length < 30.0:
        raise ValueError("emitter first segment is immediately blocked")
    if not (
        config.FIELD_MIN + scene.target.radius
        <= scene.target.center.x
        <= config.FIELD_MAX - scene.target.radius
        and config.FIELD_MIN + scene.target.radius
        <= scene.target.center.y
        <= config.FIELD_MAX - scene.target.radius
    ):
        raise ValueError("target leaves the scene boundary")
    expected_mirror_ids = [
        f"mirror-{index:02d}" for index in range(scene.requested_reflection_count)
    ]
    observed_mirror_ids = [
        segment.object_id
        for segment in scene.solution.segments
        if segment.event == "reflection"
    ]
    if observed_mirror_ids != expected_mirror_ids:
        raise ValueError("ray hit a distractor mirror or skipped a path mirror")
    for segment in scene.solution.segments:
        if segment.event == "reflection" and (
            segment.reflection_angle_error_degrees is None
            or segment.reflection_angle_error_degrees > 1e-7
        ):
            raise ValueError("reflection law error exceeds tolerance")
    for mirror in scene.mirrors:
        quotient = mirror.tangent_angle_degrees / scene.angle_precision_degrees
        if abs(quotient - round(quotient)) > 1e-8:
            raise ValueError("mirror angle violates the assigned precision grid")
        if not (
            _inside(mirror.endpoint_a, config.FIELD_MIN, config.FIELD_MAX)
            and _inside(mirror.endpoint_b, config.FIELD_MIN, config.FIELD_MAX)
        ):
            raise ValueError("mirror endpoint leaves the scene")
    for index, first in enumerate(scene.mirrors):
        for second in scene.mirrors[index + 1 :]:
            if (
                segment_segment_distance(
                    first.endpoint_a,
                    first.endpoint_b,
                    second.endpoint_a,
                    second.endpoint_b,
                )
                < 7.5
            ):
                raise ValueError("mirrors overlap or are visually ambiguous")
    traced_again = trace_ray(
        scene.emitter, scene.mirrors, scene.absorbers, scene.target
    )
    if traced_again.as_json() != scene.solution.as_json():
        raise ValueError("ray trace is not deterministic")
