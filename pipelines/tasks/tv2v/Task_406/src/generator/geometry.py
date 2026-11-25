"""Layer-aware polygon folding and closed-form punch propagation."""

from __future__ import annotations

import math

import numpy as np

from . import config
from .models import FlatHole, FoldRecord, Fragment, PunchRecord, Scene

EPSILON = 1e-10


def polygon_signed_area(polygon: np.ndarray) -> float:
    x = polygon[:, 0]
    y = polygon[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def polygon_area(polygon: np.ndarray) -> float:
    return abs(polygon_signed_area(polygon))


def _deduplicate_polygon(polygon: np.ndarray) -> np.ndarray:
    points: list[np.ndarray] = []
    for point in polygon:
        if not points or float(np.linalg.norm(point - points[-1])) > EPSILON:
            points.append(point)
    if len(points) > 1 and float(np.linalg.norm(points[0] - points[-1])) <= EPSILON:
        points.pop()
    if len(points) < 3:
        return np.empty((0, 2), dtype=np.float64)
    result = np.asarray(points, dtype=np.float64)
    if polygon_area(result) <= EPSILON:
        return np.empty((0, 2), dtype=np.float64)
    return result


def clip_halfplane(
    polygon: np.ndarray,
    normal: np.ndarray,
    offset: float,
    *,
    keep_positive: bool,
) -> np.ndarray:
    """Clip one convex polygon by n dot x >= c or n dot x <= c."""

    if len(polygon) < 3:
        return np.empty((0, 2), dtype=np.float64)

    def signed(point: np.ndarray) -> float:
        value = float(np.dot(normal, point) - offset)
        return value if keep_positive else -value

    output: list[np.ndarray] = []
    previous = polygon[-1]
    previous_distance = signed(previous)
    previous_inside = previous_distance >= -EPSILON
    for current in polygon:
        current_distance = signed(current)
        current_inside = current_distance >= -EPSILON
        if current_inside != previous_inside:
            denominator = previous_distance - current_distance
            if abs(denominator) <= EPSILON:
                raise ValueError("polygon clipping encountered an unstable parallel edge")
            fraction = previous_distance / denominator
            output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current.copy())
        previous = current
        previous_distance = current_distance
        previous_inside = current_inside
    return _deduplicate_polygon(np.asarray(output, dtype=np.float64))


def apply_transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [np.asarray(points, dtype=np.float64), np.ones((len(points), 1), dtype=np.float64)],
        axis=1,
    )
    return (matrix @ homogeneous.T).T[:, :2]


def transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    return apply_transform(matrix, np.asarray(point, dtype=np.float64)[None, :])[0]


def reflection_matrix(normal: np.ndarray, offset: float) -> np.ndarray:
    unit = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(unit))
    if abs(norm - 1.0) > 1e-9:
        raise ValueError("reflection normal must be unit length")
    linear = np.eye(2, dtype=np.float64) - 2.0 * np.outer(unit, unit)
    translation = 2.0 * offset * unit
    result = np.eye(3, dtype=np.float64)
    result[:2, :2] = linear
    result[:2, 2] = translation
    return result


def point_in_convex_polygon(
    point: np.ndarray,
    polygon: np.ndarray,
    tolerance: float = 1e-9,
) -> bool:
    if len(polygon) < 3:
        return False
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = np.asarray(point, dtype=np.float64) - polygon
    cross = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
    return bool(np.all(cross >= -tolerance) or np.all(cross <= tolerance))


def point_to_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    delta = end - start
    denominator = float(np.dot(delta, delta))
    if denominator <= EPSILON:
        return float(np.linalg.norm(point - start))
    fraction = float(np.dot(point - start, delta) / denominator)
    fraction = min(1.0, max(0.0, fraction))
    return float(np.linalg.norm(point - (start + fraction * delta)))


def point_to_polygon_edges(point: np.ndarray, polygon: np.ndarray) -> float:
    return min(
        point_to_segment_distance(point, polygon[index], polygon[(index + 1) % len(polygon)])
        for index in range(len(polygon))
    )


def polygon_bbox(polygon: np.ndarray) -> tuple[float, float, float, float]:
    return (
        float(np.min(polygon[:, 0])),
        float(np.min(polygon[:, 1])),
        float(np.max(polygon[:, 0])),
        float(np.max(polygon[:, 1])),
    )


def _make_fold_geometry(
    pre_footprint: np.ndarray,
    directive: config.FoldDirective,
    fold_index: int,
) -> tuple[np.ndarray, float, np.ndarray, str, int]:
    xmin, ymin, xmax, ymax = polygon_bbox(pre_footprint)
    width = xmax - xmin
    height = ymax - ymin
    moving_sign = directive.moving_sign
    if directive.kind == "horizontal":
        normal = np.asarray((0.0, 1.0), dtype=np.float64)
        offset = (ymin + ymax) / 2.0
        segment = np.asarray(((xmin, offset), (xmax, offset)), dtype=np.float64)
        mode = "axis_bisector"
    elif directive.kind == "vertical":
        normal = np.asarray((1.0, 0.0), dtype=np.float64)
        offset = (xmin + xmax) / 2.0
        segment = np.asarray(((offset, ymin), (offset, ymax)), dtype=np.float64)
        mode = "axis_bisector"
    elif directive.kind == "diagonal" and directive.diagonal_mode == "full_bisector":
        if abs(width - height) > 1e-8:
            raise ValueError("full diagonal fold requires a square footprint")
        if directive.diagonal_variant == 0:
            normal = np.asarray((1.0, -1.0), dtype=np.float64) / math.sqrt(2.0)
            offset = float(np.dot(normal, np.asarray((xmin, ymin))))
            segment = np.asarray(((xmin, ymin), (xmax, ymax)), dtype=np.float64)
        else:
            normal = np.asarray((1.0, 1.0), dtype=np.float64) / math.sqrt(2.0)
            offset = float(np.dot(normal, np.asarray((xmin, ymax))))
            segment = np.asarray(((xmin, ymax), (xmax, ymin)), dtype=np.float64)
        mode = "full_bisector"
    elif directive.kind == "diagonal" and directive.diagonal_mode == "corner_flap":
        corners = (
            (xmin, ymin, 1.0, 1.0),
            (xmax, ymin, -1.0, 1.0),
            (xmax, ymax, -1.0, -1.0),
            (xmin, ymax, 1.0, -1.0),
        )
        variant = int(directive.diagonal_variant or 0)
        corner_x, corner_y, inward_x, inward_y = corners[variant]
        flap_depth = 0.49 * min(width, height)
        normal = np.asarray((inward_x, inward_y), dtype=np.float64) / math.sqrt(2.0)
        offset = float(
            np.dot(normal, np.asarray((corner_x, corner_y))) + flap_depth / math.sqrt(2.0)
        )
        segment = np.asarray(
            (
                (corner_x + inward_x * flap_depth, corner_y),
                (corner_x, corner_y + inward_y * flap_depth),
            ),
            dtype=np.float64,
        )
        moving_sign = -1
        mode = "corner_flap"
    else:
        raise ValueError(f"unsupported fold directive at index {fold_index}: {directive}")
    return normal, offset, segment, mode, moving_sign


def _child_fragment(
    parent: Fragment,
    current_polygon: np.ndarray,
    *,
    moving: bool,
    reflection: np.ndarray,
) -> Fragment:
    current_transform = parent.transforms[-1]
    original_polygon = apply_transform(np.linalg.inv(current_transform), current_polygon)
    next_transform = reflection @ current_transform if moving else current_transform.copy()
    return Fragment(
        path=parent.path + ("M" if moving else "S"),
        original_polygon=original_polygon,
        transforms=[matrix.copy() for matrix in parent.transforms] + [next_transform],
        orientations=list(parent.orientations) + [parent.orientations[-1] ^ int(moving)],
        orders=list(parent.orders) + [-1],
    )


def _fold_fragments(
    fragments: list[Fragment],
    pre_footprint: np.ndarray,
    directive: config.FoldDirective,
    fold_index: int,
) -> tuple[list[Fragment], np.ndarray, FoldRecord]:
    normal, offset, segment, mode, moving_sign = _make_fold_geometry(
        pre_footprint, directive, fold_index
    )
    reflection = reflection_matrix(normal, offset)
    moving_normal = normal * moving_sign
    moving_offset = offset * moving_sign
    post_footprint = clip_halfplane(
        pre_footprint,
        moving_normal,
        moving_offset,
        keep_positive=False,
    )
    if len(post_footprint) < 3:
        raise ValueError("fold collapsed the visible paper footprint")

    stationary_children: list[Fragment] = []
    moving_children: list[Fragment] = []
    for parent in sorted(fragments, key=lambda item: item.orders[-1]):
        current_polygon = apply_transform(parent.transforms[-1], parent.original_polygon)
        stationary_polygon = clip_halfplane(
            current_polygon,
            moving_normal,
            moving_offset,
            keep_positive=False,
        )
        moving_polygon = clip_halfplane(
            current_polygon,
            moving_normal,
            moving_offset,
            keep_positive=True,
        )
        if len(stationary_polygon) >= 3:
            stationary_children.append(
                _child_fragment(
                    parent,
                    stationary_polygon,
                    moving=False,
                    reflection=reflection,
                )
            )
        if len(moving_polygon) >= 3:
            moving_children.append(
                _child_fragment(
                    parent,
                    moving_polygon,
                    moving=True,
                    reflection=reflection,
                )
            )

    children = stationary_children + list(reversed(moving_children))
    if not stationary_children or not moving_children:
        raise ValueError("fold must contain both stationary and moving paper")
    for order, child in enumerate(children):
        child.orders[-1] = order

    for child in moving_children:
        reflected_polygon = apply_transform(child.transforms[-1], child.original_polygon)
        for point in reflected_polygon:
            if not point_in_convex_polygon(point, post_footprint, tolerance=2e-8):
                raise ValueError("moving flap reflected outside the stationary paper footprint")

    record = FoldRecord(
        fold_index=fold_index,
        kind=directive.kind,
        mode=mode,
        moving_sign=moving_sign,
        normal=normal,
        offset=offset,
        crease_segment=segment,
        reflection_matrix=reflection,
        pre_footprint=pre_footprint.copy(),
        post_footprint=post_footprint.copy(),
        pre_visible_area=polygon_area(pre_footprint),
        post_visible_area=polygon_area(post_footprint),
    )
    return children, post_footprint, record


def _coverage_at(point: np.ndarray, fragments: list[Fragment]) -> list[Fragment]:
    covered: list[Fragment] = []
    for fragment in fragments:
        polygon = apply_transform(fragment.transforms[-1], fragment.original_polygon)
        if point_in_convex_polygon(point, polygon, tolerance=2e-9):
            covered.append(fragment)
    return sorted(covered, key=lambda item: item.orders[-1])


def _select_punch_points(
    plan: config.CandidatePlan,
    fragments: list[Fragment],
    folded_footprint: np.ndarray,
) -> list[np.ndarray]:
    xmin, ymin, xmax, ymax = polygon_bbox(folded_footprint)
    expected_layers = 1 << plan.fold_count
    points: list[np.ndarray] = []
    edge_clearance = max(config.MIN_CREASE_CLEARANCE, config.HOLE_RADIUS * 1.35)
    separation = config.HOLE_RADIUS * 3.0
    for punch_index in range(plan.punch_count):
        selected: np.ndarray | None = None
        for attempt in range(8192):
            x = xmin + (xmax - xmin) * config.stable_unit(
                plan.seed, f"punch:{punch_index}:attempt:{attempt}:x"
            )
            y = ymin + (ymax - ymin) * config.stable_unit(
                plan.seed, f"punch:{punch_index}:attempt:{attempt}:y"
            )
            point = np.asarray((x, y), dtype=np.float64)
            if not point_in_convex_polygon(point, folded_footprint, tolerance=1e-10):
                continue
            coverage = _coverage_at(point, fragments)
            if len(coverage) != expected_layers:
                continue
            if any(
                point_to_polygon_edges(
                    point,
                    apply_transform(fragment.transforms[-1], fragment.original_polygon),
                )
                < edge_clearance
                for fragment in coverage
            ):
                continue
            if any(float(np.linalg.norm(point - existing)) < separation for existing in points):
                continue
            selected = point
            break
        if selected is None:
            raise ValueError(
                f"unable to place punch {punch_index} with full layer coverage and clearance"
            )
        points.append(selected)
    return points


def construct_scene(candidate_index: int) -> Scene:
    plan = config.candidate_plan(candidate_index)
    identity = np.eye(3, dtype=np.float64)
    fragments = [
        Fragment(
            path="",
            original_polygon=np.asarray(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                dtype=np.float64,
            ),
            transforms=[identity],
            orientations=[0],
            orders=[0],
        )
    ]
    footprint = fragments[0].original_polygon.copy()
    folds: list[FoldRecord] = []
    for fold_index, directive in enumerate(plan.folds):
        fragments, footprint, fold = _fold_fragments(
            fragments,
            footprint,
            directive,
            fold_index,
        )
        folds.append(fold)

    punch_points = _select_punch_points(plan, fragments, footprint)
    punches: list[PunchRecord] = []
    flat_holes: list[FlatHole] = []
    for punch_index, point in enumerate(punch_points):
        bottom_to_top = _coverage_at(point, fragments)
        top_to_bottom = list(reversed(bottom_to_top))
        if plan.penetration_mode == "all_layers":
            penetration_depth = len(top_to_bottom)
        else:
            penetration_depth = 1 + config.stable_int(
                plan.seed,
                f"punch:{punch_index}:partial-depth",
                len(top_to_bottom) - 1,
            )
        penetrated = top_to_bottom[:penetration_depth]
        punches.append(
            PunchRecord(
                punch_index=punch_index,
                folded_xy=point.copy(),
                total_layer_count=len(top_to_bottom),
                penetrated_layer_count=penetration_depth,
                penetration_mode=plan.penetration_mode,
                penetrated_layer_paths_top_to_bottom=tuple(item.path for item in penetrated),
            )
        )
        for layer_rank_top, fragment in enumerate(penetrated, start=1):
            original = transform_point(np.linalg.inv(fragment.transforms[-1]), point)
            flat_holes.append(
                FlatHole(
                    punch_index=punch_index,
                    layer_path=fragment.path,
                    layer_rank_top=layer_rank_top,
                    original_xy=original,
                    folded_xy=point.copy(),
                )
            )

    scene = Scene(
        plan=plan,
        fragments=tuple(fragments),
        folds=tuple(folds),
        punches=tuple(punches),
        flat_holes=tuple(flat_holes),
        folded_footprint=footprint.copy(),
        expected_max_layer_count=1 << plan.fold_count,
    )
    validate_scene(scene)
    return scene


def _has_matching_point(point: np.ndarray, points: list[np.ndarray], tolerance: float) -> bool:
    return any(float(np.linalg.norm(point - candidate)) <= tolerance for candidate in points)


def validate_scene(scene: Scene) -> None:
    plan = scene.plan
    if len(scene.folds) != plan.fold_count:
        raise ValueError("fold record count does not match candidate plan")
    if len(scene.fragments) != 1 << plan.fold_count:
        raise ValueError("every valid fold must double the atomic fragment count")
    if len(scene.punches) != plan.punch_count:
        raise ValueError("punch record count does not match candidate plan")
    if polygon_area(scene.folded_footprint) <= config.MIN_FOLDED_VISIBLE_AREA:
        raise ValueError("folded paper footprint is degenerate")
    if abs(sum(polygon_area(item.original_polygon) for item in scene.fragments) - 1.0) > 1e-8:
        raise ValueError("atomic original polygons do not partition the unit square")

    final_orders = sorted(item.orders[-1] for item in scene.fragments)
    if final_orders != list(range(len(scene.fragments))):
        raise ValueError("final layer order is not a permutation")
    for fragment in scene.fragments:
        expected_history = plan.fold_count + 1
        if not (
            len(fragment.transforms)
            == len(fragment.orientations)
            == len(fragment.orders)
            == expected_history
        ):
            raise ValueError("fragment history length is inconsistent")
        if polygon_area(fragment.original_polygon) <= EPSILON:
            raise ValueError("atomic fragment polygon is degenerate")
        for matrix in fragment.transforms:
            determinant = float(np.linalg.det(matrix[:2, :2]))
            if abs(abs(determinant) - 1.0) > 1e-8:
                raise ValueError("fragment transform is not a rigid reflection composition")

    fragment_by_path = {item.path: item for item in scene.fragments}
    if len(fragment_by_path) != len(scene.fragments):
        raise ValueError("fragment layer paths must be unique")
    if len(scene.flat_holes) != sum(item.penetrated_layer_count for item in scene.punches):
        raise ValueError("flat hole count does not equal the sum of penetrated layers")

    seen_flat: list[np.ndarray] = []
    for punch in scene.punches:
        coverage = _coverage_at(punch.folded_xy, list(scene.fragments))
        if len(coverage) != scene.expected_max_layer_count:
            raise ValueError("punch does not lie in the maximum-overlap folded region")
        if not 1 <= punch.penetrated_layer_count <= punch.total_layer_count:
            raise ValueError("invalid punch penetration depth")
        if plan.penetration_mode == "partial_layers" and not (
            punch.penetrated_layer_count < punch.total_layer_count
        ):
            raise ValueError("partial-layer punch must leave at least one layer unpunched")
        top_paths = tuple(item.path for item in reversed(coverage))
        if punch.penetrated_layer_paths_top_to_bottom != top_paths[: punch.penetrated_layer_count]:
            raise ValueError("penetrated layer paths disagree with analytical stack order")

    for hole in scene.flat_holes:
        fragment = fragment_by_path[hole.layer_path]
        reconstructed = transform_point(fragment.transforms[-1], hole.original_xy)
        if float(np.linalg.norm(reconstructed - hole.folded_xy)) > 1e-8:
            raise ValueError("closed-form inverse hole does not map back to the punch")
        if not point_in_convex_polygon(hole.original_xy, fragment.original_polygon, tolerance=1e-8):
            raise ValueError("flat hole lies outside its original atomic layer")
        if np.any(hole.original_xy < -1e-8) or np.any(hole.original_xy > 1.0 + 1e-8):
            raise ValueError("flat hole lies outside the fully unfolded sheet")
        if _has_matching_point(hole.original_xy, seen_flat, tolerance=1e-7):
            raise ValueError("two penetrated layers produced an ambiguous duplicate flat hole")
        seen_flat.append(hole.original_xy)

    if plan.penetration_mode == "all_layers":
        for fold_index, fold in enumerate(scene.folds):
            stage_points = [
                transform_point(
                    fragment_by_path[hole.layer_path].transforms[fold_index],
                    hole.original_xy,
                )
                for hole in scene.flat_holes
            ]
            for point in stage_points:
                reflected = transform_point(fold.reflection_matrix, point)
                if not _has_matching_point(reflected, stage_points, tolerance=2e-7):
                    raise ValueError(
                        "all-layer analytical hole set is not symmetric at an unfolding step"
                    )
