"""Deterministic occupied-pot / visible-plant continuity measurements for Task 37."""

from __future__ import annotations

from collections import deque
from io import BytesIO
import itertools
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps


ANALYSIS_WIDTH = 512
ANALYSIS_HEIGHT = 288
COMPONENT_DILATION_RADIUS = 2
MIN_COMPONENT_PIXELS = 40
HORIZONTAL_MARGIN = 20
VERTICAL_MARGIN = 12
MIN_INPUT_GREEN_HITS = 8
MIN_TARGET_GREEN_HITS = 8
MIN_TARGET_GREEN_RETENTION = 0.20
FIXED_CENTER_RADIUS = 18
FIXED_CROWN_SEARCH_RADIUS_X = 30
FIXED_CROWN_SEARCH_RADIUS_Y = 24
FIXED_CROWN_RADIUS = 4
MIN_FIXED_CROWN_INPUT_GREEN_HITS = 8
MIN_FIXED_CROWN_TARGET_GREEN_HITS = 4
MAX_FIXED_PLANT_COMPONENT_ASPECT_RATIO = 4.0
MIN_PLANT_HITS_FOR_OCCLUDED_MARKER = 20
OCCUPANCY_CELL_SIZE = 80
CONTINUITY_SCHEMA = "task37-pot-slot-continuity/4"
PROFILE_MATCH_RADIUS = {
    "aberystwyth-individual-pot": 12,
    "commons-continuous-fixed-camera": 0,
    "commons-recorded-photo-fixed-camera": 0,
    "hoyer-fixed-pot-tray": 12,
    "inrae-dense-multicell-tray": 40,
    "horti-fixed-field-zone": 64,
    "mendeley-annotated-petri-dish": 0,
}
PROFILE_ANCHOR_METHOD = {
    "aberystwyth-individual-pot": (
        "aberystwyth-rendered-crop-visible-cell-input-crown-lock"
    ),
    "commons-continuous-fixed-camera": "single-versioned-video-fixed-crop-ordinals",
    "commons-recorded-photo-fixed-camera": (
        "single-versioned-video-distinct-real-photo-observation-ordinals"
    ),
    "hoyer-fixed-pot-tray": (
        "hoyer-marker-fitted-rendered-crop-visible-cell-input-crown-lock"
    ),
    "inrae-dense-multicell-tray": "visible-region-components",
    "horti-fixed-field-zone": "visible-region-components",
    "mendeley-annotated-petri-dish": (
        "fixed-petri-dish-stable-per-seed-annotation-order"
    ),
}
ABERYSTWYTH_POT_CENTERS = tuple(
    (x, y)
    for y in (36, 108, 180, 252)
    for x in (51, 153, 256, 358, 461)
)


def profile_for_release(release_id: str) -> str:
    if release_id.startswith("aberystwyth-"):
        return "aberystwyth-individual-pot"
    if release_id.startswith("hoyer-"):
        return "hoyer-fixed-pot-tray"
    if release_id.startswith("inrae-"):
        return "inrae-dense-multicell-tray"
    if release_id.startswith("horti-"):
        return "horti-fixed-field-zone"
    if release_id == "commons-lima-bean-germination-6d-v1":
        return "commons-recorded-photo-fixed-camera"
    if release_id.startswith("commons-"):
        return "commons-continuous-fixed-camera"
    if release_id == "mendeley-germpred-v2":
        return "mendeley-annotated-petri-dish"
    raise ValueError(f"unsupported continuity release: {release_id}")


def _rgb_bytes_from_image(image: Image.Image) -> bytes:
    return image.convert("RGB").resize(
        (ANALYSIS_WIDTH, ANALYSIS_HEIGHT), Image.Resampling.BOX
    ).tobytes()


def _rgb_bytes(path: Path) -> bytes:
    with Image.open(path) as image:
        return _rgb_bytes_from_image(image)


def rgb_bytes_from_encoded(data: bytes) -> bytes:
    """Decode an exact source object for offline candidate auditing."""
    with Image.open(BytesIO(data)) as image:
        return _rgb_bytes_from_image(image)


def _green_mask(pixels: bytes) -> bytearray:
    expected = ANALYSIS_WIDTH * ANALYSIS_HEIGHT * 3
    if len(pixels) != expected:
        raise ValueError("unexpected continuity RGB decode length")
    mask = bytearray(ANALYSIS_WIDTH * ANALYSIS_HEIGHT)
    for index in range(ANALYSIS_WIDTH * ANALYSIS_HEIGHT):
        red, green, blue = pixels[3 * index : 3 * index + 3]
        if (
            green > 35
            and 2 * green - red - blue > 18
            and green > red * 1.04
            and green > blue * 1.04
        ):
            mask[index] = 1
    return mask


def _bright_marker_components(pixels: bytes) -> list[dict[str, float | int]]:
    """Find compact neutral-white Hoyer pot-corner markers.

    Hoyer tray occupancy is not constant: pots can be removed between captures.
    The white corner markers are independent of leaf color and recover the actual
    per-camera grid rather than assuming five evenly spaced image columns.
    """
    mask = bytearray(ANALYSIS_WIDTH * ANALYSIS_HEIGHT)
    for index in range(ANALYSIS_WIDTH * ANALYSIS_HEIGHT):
        red, green, blue = pixels[3 * index : 3 * index + 3]
        if min(red, green, blue) > 165 and max(red, green, blue) - min(
            red, green, blue
        ) < 45:
            mask[index] = 1
    seen = bytearray(ANALYSIS_WIDTH * ANALYSIS_HEIGHT)
    result: list[dict[str, float | int]] = []
    for seed, value in enumerate(mask):
        if not value or seen[seed]:
            continue
        queue = deque([seed])
        seen[seed] = 1
        points: list[int] = []
        while queue:
            index = queue.popleft()
            points.append(index)
            y, x = divmod(index, ANALYSIS_WIDTH)
            for neighbor in (
                index - 1,
                index + 1,
                index - ANALYSIS_WIDTH,
                index + ANALYSIS_WIDTH,
            ):
                if (
                    neighbor < 0
                    or neighbor >= ANALYSIS_WIDTH * ANALYSIS_HEIGHT
                    or seen[neighbor]
                    or not mask[neighbor]
                ):
                    continue
                neighbor_y, neighbor_x = divmod(neighbor, ANALYSIS_WIDTH)
                if abs(neighbor_y - y) + abs(neighbor_x - x) != 1:
                    continue
                seen[neighbor] = 1
                queue.append(neighbor)
        xs = [index % ANALYSIS_WIDTH for index in points]
        ys = [index // ANALYSIS_WIDTH for index in points]
        width = max(xs) - min(xs) + 1
        height = max(ys) - min(ys) + 1
        if (
            20 <= len(points) <= 150
            and 4 <= width <= 16
            and 3 <= height <= 16
        ):
            result.append(
                {
                    "pixels": len(points),
                    "cx": sum(xs) / len(xs),
                    "cy": sum(ys) / len(ys),
                }
            )
    return result


def _axis_clusters(values: list[float], tolerance: float = 9.0) -> list[dict[str, Any]]:
    groups: list[list[float]] = []
    for value in sorted(values):
        if not groups or value - sum(groups[-1]) / len(groups[-1]) > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [
        {"center": sum(group) / len(group), "count": len(group)} for group in groups
    ]


def _regular_axis(
    clusters: list[dict[str, Any]], *, count: int, minimum_pitch: float, maximum_pitch: float
) -> tuple[float, ...]:
    best: tuple[tuple[float, float], tuple[float, ...]] | None = None
    for chosen in itertools.combinations(clusters, count):
        centers = tuple(float(item["center"]) for item in chosen)
        pitches = [centers[index + 1] - centers[index] for index in range(count - 1)]
        mean_pitch = sum(pitches) / len(pitches)
        if not minimum_pitch <= mean_pitch <= maximum_pitch:
            continue
        maximum_error = max(abs(pitch - mean_pitch) for pitch in pitches)
        if maximum_error > 8.0:
            continue
        score = (sum(int(item["count"]) for item in chosen), -maximum_error)
        if best is None or score > best[0]:
            best = (score, centers)
    if best is None:
        raise ValueError("cannot recover a regular Hoyer pot-marker axis")
    return best[1]


def _hoyer_grid(
    input_pixels: bytes, target_pixels: bytes
) -> tuple[
    tuple[tuple[float, float], ...],
    list[dict[str, float | int]],
    list[dict[str, float | int]],
    bool,
]:
    input_markers = _bright_marker_components(input_pixels)
    target_markers = _bright_marker_components(target_pixels)
    markers = input_markers + target_markers
    try:
        x_starts = _regular_axis(
            _axis_clusters([float(marker["cx"]) for marker in markers]),
            count=5,
            minimum_pitch=80.0,
            maximum_pitch=105.0,
        )
        y_starts = _regular_axis(
            _axis_clusters([float(marker["cy"]) for marker in markers]),
            count=4,
            minimum_pitch=60.0,
            maximum_pitch=85.0,
        )
        x_pitch = (x_starts[-1] - x_starts[0]) / 4
        y_pitch = (y_starts[-1] - y_starts[0]) / 3
        centers = tuple(
            (x_start + x_pitch / 2, y_start + y_pitch / 2)
            for y_start in y_starts
            for x_start in x_starts
        )
        return centers, input_markers, target_markers, True
    except ValueError:
        input_mask = _green_mask(input_pixels)
        target_mask = _green_mask(target_pixels)
        input_integral = _integral_mask(input_mask)
        best: tuple[int, tuple[int, int, int, int]] | None = None

        def consider(x0: int, x_pitch: int, y0: int, y_pitch: int) -> None:
            nonlocal best
            parameters = (x0, x_pitch, y0, y_pitch)
            score = sum(
                min(
                    100,
                    _integral_hits(
                        input_integral,
                        x0 + column * x_pitch,
                        y0 + row * y_pitch,
                        12,
                    ),
                )
                for row in range(4)
                for column in range(5)
            )
            candidate = (score, parameters)
            if best is None or candidate > best:
                best = candidate

        # Markerless Hoyer releases still use the same fixed 5x4 tray. Fit that
        # grid from the final Input alone so Target disappearance cannot move the
        # anchors. A coarse pass followed by an exact local refinement preserves
        # deterministic geometry without the former 21,483-grid exhaustive loop.
        for x0 in range(55, 86, 5):
            for x_pitch in range(88, 95, 2):
                for y0 in range(32, 43, 5):
                    for y_pitch in range(68, 77, 2):
                        consider(x0, x_pitch, y0, y_pitch)
        if best is None:
            raise ValueError("cannot recover a Hoyer 5x4 pot grid")
        _, (coarse_x0, coarse_x_pitch, coarse_y0, coarse_y_pitch) = best
        best = None
        for x0 in range(max(55, coarse_x0 - 4), min(85, coarse_x0 + 4) + 1):
            for x_pitch in range(
                max(88, coarse_x_pitch - 2), min(94, coarse_x_pitch + 2) + 1
            ):
                for y0 in range(max(32, coarse_y0 - 4), min(42, coarse_y0 + 4) + 1):
                    for y_pitch in range(
                        max(68, coarse_y_pitch - 2),
                        min(76, coarse_y_pitch + 2) + 1,
                    ):
                        consider(x0, x_pitch, y0, y_pitch)
        if best is None:
            raise ValueError("cannot refine a Hoyer 5x4 pot grid")
        _, (x0, x_pitch, y0, y_pitch) = best
        centers = tuple(
            (x0 + column * x_pitch, y0 + row * y_pitch)
            for row in range(4)
            for column in range(5)
        )
        return centers, input_markers, target_markers, False


def _marker_present(
    markers: list[dict[str, float | int]], center: tuple[float, float]
) -> bool:
    x, y = center
    return any(
        (float(marker["cx"]) - x) ** 2 + (float(marker["cy"]) - y) ** 2 <= 9**2
        for marker in markers
    )


def _dilate(mask: bytearray, radius: int) -> bytearray:
    if radius < 0:
        raise ValueError("dilation radius must be non-negative")
    if radius == 0:
        return bytearray(mask)
    padded = Image.new(
        "L",
        (ANALYSIS_WIDTH + 2 * radius, ANALYSIS_HEIGHT + 2 * radius),
        0,
    )
    padded.paste(Image.frombytes("L", (ANALYSIS_WIDTH, ANALYSIS_HEIGHT), bytes(mask)), (radius, radius))
    expanded = padded.filter(ImageFilter.MaxFilter(2 * radius + 1)).crop(
        (radius, radius, radius + ANALYSIS_WIDTH, radius + ANALYSIS_HEIGHT)
    )
    return bytearray(expanded.tobytes())


def _components(
    mask: bytearray,
    *,
    include_edges: bool = False,
    minimum_pixels: int = MIN_COMPONENT_PIXELS,
) -> list[dict[str, Any]]:
    expanded = _dilate(mask, COMPONENT_DILATION_RADIUS)
    seen = bytearray(ANALYSIS_WIDTH * ANALYSIS_HEIGHT)
    result: list[dict[str, Any]] = []
    for seed, value in enumerate(expanded):
        if not value or seen[seed]:
            continue
        queue = deque([seed])
        seen[seed] = 1
        original: list[int] = []
        while queue:
            index = queue.popleft()
            if mask[index]:
                original.append(index)
            y, x = divmod(index, ANALYSIS_WIDTH)
            for neighbor in (
                index - 1,
                index + 1,
                index - ANALYSIS_WIDTH,
                index + ANALYSIS_WIDTH,
            ):
                if (
                    neighbor < 0
                    or neighbor >= ANALYSIS_WIDTH * ANALYSIS_HEIGHT
                    or seen[neighbor]
                    or not expanded[neighbor]
                ):
                    continue
                neighbor_y, neighbor_x = divmod(neighbor, ANALYSIS_WIDTH)
                if abs(neighbor_y - y) + abs(neighbor_x - x) != 1:
                    continue
                seen[neighbor] = 1
                queue.append(neighbor)
        if len(original) < minimum_pixels:
            continue
        xs = [index % ANALYSIS_WIDTH for index in original]
        ys = [index // ANALYSIS_WIDTH for index in original]
        width = max(xs) - min(xs) + 1
        height = max(ys) - min(ys) + 1
        if (
            not include_edges
            and (
                min(xs) < HORIZONTAL_MARGIN
                or max(xs) > ANALYSIS_WIDTH - HORIZONTAL_MARGIN - 1
                or min(ys) < VERTICAL_MARGIN
                or max(ys) > ANALYSIS_HEIGHT - VERTICAL_MARGIN - 1
            )
        ):
            continue
        result.append(
            {
                "pixels": len(original),
                "cx": sum(xs) / len(xs),
                "cy": sum(ys) / len(ys),
                "width": width,
                "height": height,
            }
        )
    return result


def _patch_hits(mask: bytearray, cx: float, cy: float, radius: int) -> int:
    x0 = max(0, round(cx) - radius)
    x1 = min(ANALYSIS_WIDTH, round(cx) + radius + 1)
    y0 = max(0, round(cy) - radius)
    y1 = min(ANALYSIS_HEIGHT, round(cy) + radius + 1)
    return sum(
        mask[y * ANALYSIS_WIDTH + x]
        for y in range(y0, y1)
        for x in range(x0, x1)
    )


def _input_crown_anchor(
    mask: bytearray,
    center: tuple[float, float],
    *,
    slot: int,
) -> dict[str, Any] | None:
    """Lock one early plant to its Input crown, not its later spreading leaves.

    A wide fixed-pot patch is useful for finding a small off-centre seedling but
    is unsafe for identity matching: a neighbouring mature canopy can later
    enter that patch after the original plant was removed.  The median green
    coordinate in the Input pot localises the seedling crown; Target must retain
    green evidence in the much smaller region around that exact coordinate.
    """
    center_x, center_y = center
    x0 = max(0, round(center_x) - FIXED_CROWN_SEARCH_RADIUS_X)
    x1 = min(ANALYSIS_WIDTH, round(center_x) + FIXED_CROWN_SEARCH_RADIUS_X + 1)
    y0 = max(0, round(center_y) - FIXED_CROWN_SEARCH_RADIUS_Y)
    y1 = min(ANALYSIS_HEIGHT, round(center_y) + FIXED_CROWN_SEARCH_RADIUS_Y + 1)
    points = [
        (x, y)
        for y in range(y0, y1)
        for x in range(x0, x1)
        if mask[y * ANALYSIS_WIDTH + x]
    ]
    if len(points) < MIN_INPUT_GREEN_HITS:
        return None
    xs = sorted(point[0] for point in points)
    ys = sorted(point[1] for point in points)
    crown_x = xs[len(xs) // 2]
    crown_y = ys[len(ys) // 2]
    crown_hits = _patch_hits(mask, crown_x, crown_y, FIXED_CROWN_RADIUS)
    if crown_hits < MIN_FIXED_CROWN_INPUT_GREEN_HITS:
        return None
    return {
        "pixels": crown_hits,
        "cx": crown_x,
        "cy": crown_y,
        "slot": slot,
        "pot_center": [round(center_x, 4), round(center_y, 4)],
        "input_search_green_hits": len(points),
        "input_crown_green_hits": crown_hits,
    }


def _integral_mask(mask: bytearray) -> list[int]:
    width = ANALYSIS_WIDTH + 1
    result = [0] * (width * (ANALYSIS_HEIGHT + 1))
    for y in range(ANALYSIS_HEIGHT):
        row_sum = 0
        source_offset = y * ANALYSIS_WIDTH
        target_offset = (y + 1) * width
        prior_offset = y * width
        for x in range(ANALYSIS_WIDTH):
            row_sum += mask[source_offset + x]
            result[target_offset + x + 1] = result[prior_offset + x + 1] + row_sum
    return result


def _integral_hits(integral: list[int], cx: float, cy: float, radius: int) -> int:
    width = ANALYSIS_WIDTH + 1
    x0 = max(0, round(cx) - radius)
    x1 = min(ANALYSIS_WIDTH, round(cx) + radius + 1)
    y0 = max(0, round(cy) - radius)
    y1 = min(ANALYSIS_HEIGHT, round(cy) + radius + 1)
    return (
        integral[y1 * width + x1]
        - integral[y0 * width + x1]
        - integral[y1 * width + x0]
        + integral[y0 * width + x0]
    )


def _occupancy_anchors(components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for component in components:
        key = (
            int(component["cx"]) // OCCUPANCY_CELL_SIZE,
            int(component["cy"]) // OCCUPANCY_CELL_SIZE,
        )
        groups.setdefault(key, []).append(component)
    anchors = []
    for key in sorted(groups):
        group = groups[key]
        pixels = sum(component["pixels"] for component in group)
        anchors.append(
            {
                "pixels": pixels,
                "cx": sum(component["cx"] * component["pixels"] for component in group)
                / pixels,
                "cy": sum(component["cy"] * component["pixels"] for component in group)
                / pixels,
            }
        )
    return anchors


def _validated_crop_box(crop_box: list[int] | None) -> list[int]:
    if crop_box is None:
        return [0, 0, ANALYSIS_WIDTH, ANALYSIS_HEIGHT]
    if (
        not isinstance(crop_box, list)
        or len(crop_box) != 4
        or not all(isinstance(value, int) for value in crop_box)
        or not (0 <= crop_box[0] < crop_box[2] <= ANALYSIS_WIDTH)
        or not (0 <= crop_box[1] < crop_box[3] <= ANALYSIS_HEIGHT)
    ):
        raise ValueError("fixed-pot continuity crop box is invalid")
    return list(crop_box)


def _rendered_crop_rgb(
    pixels: bytes, crop_box: list[int] | None
) -> tuple[bytes, float, float, int, int]:
    box = _validated_crop_box(crop_box)
    image = Image.frombytes("RGB", (ANALYSIS_WIDTH, ANALYSIS_HEIGHT), pixels)
    cropped = image.crop(tuple(box))
    contained = ImageOps.contain(
        cropped,
        (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
        Image.Resampling.BOX,
    )
    offset_x = (ANALYSIS_WIDTH - contained.width) // 2
    offset_y = (ANALYSIS_HEIGHT - contained.height) // 2
    rendered = Image.new("RGB", (ANALYSIS_WIDTH, ANALYSIS_HEIGHT), "black")
    rendered.paste(contained, (offset_x, offset_y))
    return (
        rendered.tobytes(),
        contained.width / cropped.width,
        contained.height / cropped.height,
        offset_x,
        offset_y,
    )


def _axis_cell_edges(values: list[float], limit: int) -> list[float]:
    ordered = sorted(set(values))
    if len(ordered) < 2:
        raise ValueError("fixed-pot grid axis is incomplete")
    return [0.0] + [
        (ordered[index] + ordered[index + 1]) / 2
        for index in range(len(ordered) - 1)
    ] + [float(limit)]


def _rendered_grid_geometry(
    centers: tuple[tuple[float, float], ...],
    crop_box: list[int] | None,
) -> tuple[
    set[int],
    tuple[tuple[float, float], ...],
    dict[int, tuple[float, float, float, float]],
]:
    if len(centers) != 20:
        raise ValueError("fixed-pot continuity requires a 5x4 grid")
    box = _validated_crop_box(crop_box)
    x0, y0, x1, y1 = box
    crop_width = x1 - x0
    crop_height = y1 - y0
    scale = min(ANALYSIS_WIDTH / crop_width, ANALYSIS_HEIGHT / crop_height)
    rendered_width = round(crop_width * scale)
    rendered_height = round(crop_height * scale)
    offset_x = (ANALYSIS_WIDTH - rendered_width) // 2
    offset_y = (ANALYSIS_HEIGHT - rendered_height) // 2
    scale_x = rendered_width / crop_width
    scale_y = rendered_height / crop_height
    x_values = sorted(set(center[0] for center in centers))
    y_values = sorted(set(center[1] for center in centers))
    if len(x_values) != 5 or len(y_values) != 4:
        raise ValueError("fixed-pot continuity grid dimensions are invalid")
    x_edges = _axis_cell_edges(x_values, ANALYSIS_WIDTH)
    y_edges = _axis_cell_edges(y_values, ANALYSIS_HEIGHT)
    transformed_centers = tuple(
        (
            offset_x + (center_x - x0) * scale_x,
            offset_y + (center_y - y0) * scale_y,
        )
        for center_x, center_y in centers
    )
    selected_slots: set[int] = set()
    rendered_cells: dict[int, tuple[float, float, float, float]] = {}
    for index in range(20):
        row = index // 5
        column = index % 5
        source_left = max(x_edges[column], x0)
        source_top = max(y_edges[row], y0)
        source_right = min(x_edges[column + 1], x1)
        source_bottom = min(y_edges[row + 1], y1)
        if source_left >= source_right or source_top >= source_bottom:
            continue
        selected_slots.add(index)
        rendered_cells[index] = (
            offset_x + (source_left - x0) * scale_x,
            offset_y + (source_top - y0) * scale_y,
            offset_x + (source_right - x0) * scale_x,
            offset_y + (source_bottom - y0) * scale_y,
        )
    return selected_slots, transformed_centers, rendered_cells


def _fixed_grid_anchors(
    mask: bytearray,
    *,
    selected_slots: set[int],
    transformed_centers: tuple[tuple[float, float], ...],
    rendered_cells: dict[int, tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    components = [
        component
        for component in _components(
            mask,
            include_edges=True,
            minimum_pixels=MIN_INPUT_GREEN_HITS,
        )
        if component["width"] >= 2
        and component["height"] >= 2
        and max(
            component["width"] / component["height"],
            component["height"] / component["width"],
        )
        <= MAX_FIXED_PLANT_COMPONENT_ASPECT_RATIO
    ]
    anchors: list[dict[str, Any]] = []
    for slot in sorted(selected_slots):
        left, top, right, bottom = rendered_cells[slot]
        candidates = [
            component
            for component in components
            if left <= float(component["cx"]) < right
            and top <= float(component["cy"]) < bottom
        ]
        if not candidates:
            continue
        center_x, center_y = transformed_centers[slot]
        visible_center_x = min(max(center_x, left), right)
        visible_center_y = min(max(center_y, top), bottom)
        component = min(
            candidates,
            key=lambda item: (
                (float(item["cx"]) - visible_center_x) ** 2
                + (float(item["cy"]) - visible_center_y) ** 2,
                -int(item["pixels"]),
                float(item["cy"]),
                float(item["cx"]),
            ),
        )
        crown_x = float(component["cx"])
        crown_y = float(component["cy"])
        crown_hits = _patch_hits(mask, crown_x, crown_y, FIXED_CROWN_RADIUS)
        if crown_hits < MIN_FIXED_CROWN_INPUT_GREEN_HITS:
            continue
        anchors.append(
            {
                "pixels": crown_hits,
                "cx": crown_x,
                "cy": crown_y,
                "slot": slot,
                "pot_center": [round(center_x, 4), round(center_y, 4)],
                "input_component_pixels": int(component["pixels"]),
                "input_component_width": int(component["width"]),
                "input_component_height": int(component["height"]),
                "input_crown_green_hits": crown_hits,
            }
        )
    return anchors


def measure_rgb_continuity(
    input_rgb: bytes,
    target_rgb: bytes,
    *,
    profile: str,
    crop_box: list[int] | None = None,
) -> dict[str, Any]:
    """Require container layout and every final-Input plant anchor to persist."""
    if profile not in PROFILE_MATCH_RADIUS:
        raise ValueError(f"unsupported continuity profile: {profile}")
    match_radius = PROFILE_MATCH_RADIUS[profile]
    input_mask = _green_mask(input_rgb)
    target_mask = _green_mask(target_rgb)
    anchor_method = PROFILE_ANCHOR_METHOD[profile]
    layout_mismatches: list[dict[str, Any]] = []
    grid_definition: dict[str, Any] | None = None
    if profile == "hoyer-fixed-pot-tray":
        centers, input_markers, target_markers, marker_layout_available = _hoyer_grid(
            input_rgb, target_rgb
        )
        x_pitch = sum(centers[index + 1][0] - centers[index][0] for index in range(4)) / 4
        y_pitch = sum(centers[index + 5][1] - centers[index][1] for index in range(15)) / 15
        corner_centers = tuple(
            (center[0] - x_pitch / 2, center[1] - y_pitch / 2)
            for center in centers
        )
        input_hits = [
            _patch_hits(input_mask, x, y, FIXED_CENTER_RADIUS) for x, y in centers
        ]
        target_hits = [
            _patch_hits(target_mask, x, y, FIXED_CENTER_RADIUS) for x, y in centers
        ]
        input_layout = (
            [
                _marker_present(input_markers, corner)
                or hits >= MIN_PLANT_HITS_FOR_OCCLUDED_MARKER
                for corner, hits in zip(corner_centers, input_hits)
            ]
            if marker_layout_available
            else [True] * 20
        )
        target_layout = (
            [
                _marker_present(target_markers, corner)
                or hits >= MIN_PLANT_HITS_FOR_OCCLUDED_MARKER
                for corner, hits in zip(corner_centers, target_hits)
            ]
            if marker_layout_available
            else [True] * 20
        )
        input_rgb, _, _, _, _ = _rendered_crop_rgb(input_rgb, crop_box)
        target_rgb, _, _, _, _ = _rendered_crop_rgb(target_rgb, crop_box)
        input_mask = _green_mask(input_rgb)
        target_mask = _green_mask(target_rgb)
        selected_slots, transformed_centers, rendered_cells = _rendered_grid_geometry(
            centers, crop_box
        )
        input_layout = [
            present if index in selected_slots else False
            for index, present in enumerate(input_layout)
        ]
        target_layout = [
            present if index in selected_slots else False
            for index, present in enumerate(target_layout)
        ]
        layout_mismatches = [
            {
                "slot": index,
                "row": index // 5,
                "column": index % 5,
                "input_present": input_layout[index],
                "target_present": target_layout[index],
                "input_green_hits": input_hits[index],
                "target_green_hits": target_hits[index],
            }
            for index in selected_slots
            if input_layout[index] != target_layout[index]
        ]
        anchors = _fixed_grid_anchors(
            input_mask,
            selected_slots=selected_slots,
            transformed_centers=transformed_centers,
            rendered_cells=rendered_cells,
        )
        anchor_by_slot = {int(anchor["slot"]): anchor for anchor in anchors}
        input_plant_layout = [index in anchor_by_slot for index in range(20)]
        target_plant_layout = [
            index in anchor_by_slot
            and _patch_hits(
                target_mask,
                float(anchor_by_slot[index]["cx"]),
                float(anchor_by_slot[index]["cy"]),
                FIXED_CROWN_RADIUS,
            )
            >= max(
                MIN_FIXED_CROWN_TARGET_GREEN_HITS,
                math.ceil(
                    float(anchor_by_slot[index]["pixels"])
                    * MIN_TARGET_GREEN_RETENTION
                ),
            )
            for index in range(20)
        ]
        grid_definition = {
            "centers": [
                [round(x, 4), round(y, 4)] for x, y in transformed_centers
            ],
            "input_pot_layout": input_layout,
            "target_pot_layout": target_layout,
            "input_pot_count": sum(input_layout),
            "target_pot_count": sum(target_layout),
            "input_plant_layout": input_plant_layout,
            "target_plant_layout": target_plant_layout,
            "input_plant_count": sum(input_plant_layout),
            "target_plant_count": sum(target_plant_layout),
            "marker_layout_available": marker_layout_available,
        }
    elif profile == "aberystwyth-individual-pot":
        input_rgb, _, _, _, _ = _rendered_crop_rgb(input_rgb, crop_box)
        target_rgb, _, _, _, _ = _rendered_crop_rgb(target_rgb, crop_box)
        input_mask = _green_mask(input_rgb)
        target_mask = _green_mask(target_rgb)
        selected_slots, transformed_centers, rendered_cells = _rendered_grid_geometry(
            ABERYSTWYTH_POT_CENTERS, crop_box
        )
        anchors = _fixed_grid_anchors(
            input_mask,
            selected_slots=selected_slots,
            transformed_centers=transformed_centers,
            rendered_cells=rendered_cells,
        )
        anchor_by_slot = {int(anchor["slot"]): anchor for anchor in anchors}
        visible_layout = [index in selected_slots for index in range(20)]
        input_plant_layout = [index in anchor_by_slot for index in range(20)]
        target_plant_layout = [
            index in anchor_by_slot
            and _patch_hits(
                target_mask,
                float(anchor_by_slot[index]["cx"]),
                float(anchor_by_slot[index]["cy"]),
                FIXED_CROWN_RADIUS,
            )
            >= max(
                MIN_FIXED_CROWN_TARGET_GREEN_HITS,
                math.ceil(
                    float(anchor_by_slot[index]["pixels"])
                    * MIN_TARGET_GREEN_RETENTION
                ),
            )
            for index in range(20)
        ]
        grid_definition = {
            "centers": [
                [round(x, 4), round(y, 4)] for x, y in transformed_centers
            ],
            "input_pot_layout": visible_layout,
            "target_pot_layout": visible_layout,
            "input_pot_count": sum(visible_layout),
            "target_pot_count": sum(visible_layout),
            "input_plant_layout": input_plant_layout,
            "target_plant_layout": target_plant_layout,
            "input_plant_count": sum(input_plant_layout),
            "target_plant_count": sum(target_plant_layout),
        }
    else:
        anchors = _occupancy_anchors(_components(input_mask))
    unmatched: list[dict[str, Any]] = []
    for anchor in anchors:
        target_hits = _patch_hits(
            target_mask,
            anchor["cx"],
            anchor["cy"],
            FIXED_CROWN_RADIUS
            if profile in {"hoyer-fixed-pot-tray", "aberystwyth-individual-pot"}
            else match_radius,
        )
        required = (
            max(
                MIN_FIXED_CROWN_TARGET_GREEN_HITS,
                math.ceil(float(anchor["pixels"]) * MIN_TARGET_GREEN_RETENTION),
            )
            if profile
            in {"hoyer-fixed-pot-tray", "aberystwyth-individual-pot"}
            else MIN_TARGET_GREEN_HITS
        )
        if target_hits < required:
            unmatched.append(
                {
                    **anchor,
                    "target_green_hits": target_hits,
                    "minimum_target_green_hits": required,
                }
            )
    status = "PASS" if anchors and not layout_mismatches and not unmatched else "FAIL"
    return {
        "schema": CONTINUITY_SCHEMA,
        "analysis_width": ANALYSIS_WIDTH,
        "analysis_height": ANALYSIS_HEIGHT,
        "profile": profile,
        "anchor_method": anchor_method,
        "match_radius": (
            FIXED_CROWN_RADIUS
            if profile in {"hoyer-fixed-pot-tray", "aberystwyth-individual-pot"}
            else match_radius
        ),
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
        "input_occupied_region_count": len(anchors),
        "matched_input_region_count": len(anchors) - len(unmatched),
        "unmatched_input_region_count": len(unmatched),
        "pot_layout_mismatch_count": len(layout_mismatches),
        "pot_layout_mismatches": layout_mismatches,
        "unmatched_input_regions": unmatched,
        "grid_definition": grid_definition,
        "status": status,
    }


def measure_pot_slot_continuity(
    input_path: Path,
    target_path: Path,
    *,
    profile: str,
    crop_box: list[int] | None = None,
) -> dict[str, Any]:
    return measure_rgb_continuity(
        _rgb_bytes(input_path),
        _rgb_bytes(target_path),
        profile=profile,
        crop_box=crop_box,
    )


def measure_encoded_continuity(
    input_data: bytes,
    target_data: bytes,
    *,
    profile: str,
    crop_box: list[int] | None = None,
) -> dict[str, Any]:
    input_rgb = rgb_bytes_from_encoded(input_data)
    target_rgb = rgb_bytes_from_encoded(target_data)
    if profile in {"hoyer-fixed-pot-tray", "aberystwyth-individual-pot"}:
        return measure_rgb_continuity(
            input_rgb,
            target_rgb,
            profile=profile,
            crop_box=crop_box,
        )
    input_rgb, _, _, _, _ = _rendered_crop_rgb(input_rgb, crop_box)
    target_rgb, _, _, _, _ = _rendered_crop_rgb(target_rgb, crop_box)
    return measure_rgb_continuity(
        input_rgb,
        target_rgb,
        profile=profile,
    )
