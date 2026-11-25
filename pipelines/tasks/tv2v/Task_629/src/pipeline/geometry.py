"""Render causal AV2 actor motion state in a calibrated ring-camera view."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

ACTOR_CATEGORIES = frozenset(
    {
        "ANIMAL", "ARTICULATED_BUS", "BICYCLE", "BICYCLIST", "BOX_TRUCK",
        "BUS", "DOG", "LARGE_VEHICLE", "MOTORCYCLE", "MOTORCYCLIST",
        "OFFICIAL_SIGNALER", "PEDESTRIAN", "RAILED_VEHICLE", "REGULAR_VEHICLE",
        "SCHOOL_BUS", "STROLLER", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER",
        "WHEELCHAIR", "WHEELED_DEVICE", "WHEELED_RIDER",
    }
)
EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
SIGNS = np.array(
    [(1, 1, 1), (1, -1, 1), (1, -1, -1), (1, 1, -1),
     (-1, 1, 1), (-1, -1, 1), (-1, -1, -1), (-1, 1, -1)],
    dtype=np.float64,
)
MIN_VISIBLE_TRAIL_PIXELS = 8.0
TRAIL_HALO_THICKNESS = 16
TRAIL_COLOR_THICKNESS = 10
TRAIL_MARKER_RADIUS = 7


class LabelCapacityExceeded(ValueError):
    """The frame cannot show every actor card without hiding its motion cues."""


def rotation(row: dict) -> np.ndarray:
    quaternion = np.array([row[key] for key in ("qw", "qx", "qy", "qz")], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def translation(row: dict) -> np.ndarray:
    return np.array([row[key] for key in ("tx_m", "ty_m", "tz_m")], dtype=np.float64)


def center_city(annotation: dict, annotation_pose: dict) -> np.ndarray:
    return translation(annotation) @ rotation(annotation_pose).T + translation(annotation_pose)


def city_to_camera(points_city: np.ndarray, image_pose: dict, sensor_pose: dict) -> np.ndarray:
    points_ego = (points_city - translation(image_pose)) @ rotation(image_pose)
    return (points_ego - translation(sensor_pose)) @ rotation(sensor_pose)


def cuboid_camera_vertices(
    annotation: dict, annotation_pose: dict, image_pose: dict, sensor_pose: dict
) -> np.ndarray:
    dimensions = np.array(
        [annotation[key] for key in ("length_m", "width_m", "height_m")],
        dtype=np.float64,
    )
    vertices_ego = SIGNS * dimensions / 2 @ rotation(annotation).T + translation(annotation)
    vertices_city = vertices_ego @ rotation(annotation_pose).T + translation(annotation_pose)
    return city_to_camera(vertices_city, image_pose, sensor_pose)


def project_point(point_camera: np.ndarray, intrinsics: dict, near_m: float = 0.1) -> tuple[int, int] | None:
    x, y, z = point_camera
    if not np.isfinite(point_camera).all() or z < near_m:
        return None
    return (
        round(intrinsics["fx_px"] * x / z + intrinsics["cx_px"]),
        round(intrinsics["fy_px"] * y / z + intrinsics["cy_px"]),
    )


def cuboid_intersects_image(
    vertices_camera: np.ndarray, intrinsics: dict, width: int, height: int
) -> bool:
    for first_index, second_index in EDGES:
        first = vertices_camera[first_index].copy()
        second = vertices_camera[second_index].copy()
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            continue
        if first[2] < 0.1 and second[2] < 0.1:
            continue
        if first[2] < 0.1:
            first += (second - first) * ((0.1 - first[2]) / (second[2] - first[2]))
        elif second[2] < 0.1:
            second += (first - second) * ((0.1 - second[2]) / (first[2] - second[2]))
        start = project_point(first, intrinsics)
        end = project_point(second, intrinsics)
        if start is not None and end is not None:
            hit, _, _ = cv2.clipLine((0, 0, width, height), start, end)
            if hit:
                return True
    return False


PALETTE_BGR = ((255, 255, 0), (0, 165, 255), (255, 0, 255),
               (0, 255, 0), (0, 255, 255), (255, 128, 128))


def identity_bgr(ordinal: int) -> tuple[int, int, int]:
    """Observable first-appearance order, not hidden source UUID bits."""
    return PALETTE_BGR[(ordinal - 1) % len(PALETTE_BGR)]


def ego_speed_mps(poses: dict[int, dict], timestamp: int) -> float | None:
    preceding = sorted(t for t in poses if t <= timestamp)
    if len(preceding) < 2:
        return None
    latest = preceding[-1]
    # Average over up to 0.2 s to avoid differencing adjacent high-rate pose noise.
    earlier = [t for t in preceding[:-1] if latest - t <= 200_000_000]
    if not earlier:
        return None
    first = earlier[0]
    return float(np.linalg.norm(translation(poses[latest]) - translation(poses[first]))
                 / ((latest - first) / 1e9))


def draw_ego_hud(frame: np.ndarray, speed: float | None) -> np.ndarray:
    result = frame.copy()
    height, width = result.shape[:2]
    text = 'EGO SPEED: N/A' if speed is None else f'EGO SPEED: {speed * 3.6:.1f} km/h'
    cv2.rectangle(result, (12, height - 78), (min(width - 12, 590), height - 12), (20,20,20), -1)
    cv2.putText(result, text, (28, height - 33), cv2.FONT_HERSHEY_SIMPLEX,
                1.15, (255,255,255), 2, cv2.LINE_AA)
    return result


class ClipState:
    """Per-clip, past-only identity and visible-history state."""

    def __init__(self):
        self.frame_index = -1
        self.identities: dict[str, int] = {}
        self.history: defaultdict[str, list[dict]] = defaultdict(list)


def visible_actors(annotations, annotation_pose, image_pose, sensor_pose, intrinsics, width, height):
    """Camera intersection plus conservative near-actor occlusion proxy (not segmentation)."""
    projected = []
    for annotation in annotations:
        if annotation['category'] not in ACTOR_CATEGORIES:
            continue
        vertices = cuboid_camera_vertices(annotation, annotation_pose, image_pose, sensor_pose)
        if not cuboid_intersects_image(vertices, intrinsics, width, height):
            continue
        center = center_city(annotation, annotation_pose)
        camera_center = city_to_camera(center, image_pose, sensor_pose)
        pixel = project_point(camera_center, intrinsics)
        if pixel is None or not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            continue
        corners = [project_point(v, intrinsics) for v in vertices]
        corners = [p for p in corners if p is not None]
        box = (max(0, min(p[0] for p in corners)), max(0, min(p[1] for p in corners)),
               min(width-1, max(p[0] for p in corners)), min(height-1, max(p[1] for p in corners)))
        projected.append(dict(annotation=annotation, center=center, pixel=pixel,
                              depth=float(camera_center[2]), box=box))
    accepted = []
    hidden = 0
    for item in sorted(projected, key=lambda x: x['depth']):
        a,b,c,d = item['box']
        area = max(1, (c-a)*(d-b))
        occluded = False
        for nearer in accepted:
            e,f,g,h = nearer['box']
            intersection = max(0, min(c,g)-max(a,e))*max(0,min(d,h)-max(b,f))
            if (nearer['depth'] + 1 < item['depth'] and intersection / area >= .8
                    and e <= item['pixel'][0] <= g and f <= item['pixel'][1] <= h):
                occluded = True
                break
        if occluded:
            hidden += 1
        else:
            accepted.append(item)
    # No UUID tie-break: visually coincident ties retain source order and are documented as ambiguous.
    return sorted(accepted, key=lambda x: (x['pixel'][0], x['pixel'][1], x['depth'])), hidden


def _clipped_segment(
    image: np.ndarray, first: tuple[int, int], second: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    height, width = image.shape[:2]
    hit, start, end = cv2.clipLine((0, 0, width, height), first, second)
    if not hit or np.hypot(end[0] - start[0], end[1] - start[1]) < 1.0:
        return None
    return start, end


def _clip_and_draw(
    image: np.ndarray, first: tuple[int, int], second: tuple[int, int],
    color: tuple[int, int, int], thickness: int,
) -> bool:
    segment = _clipped_segment(image, first, second)
    if segment is None:
        return False
    cv2.line(image, segment[0], segment[1], color, thickness, cv2.LINE_AA)
    return True


def _draw_trail(
    image: np.ndarray,
    causal_rows: list[dict],
    projected_history: list[tuple[int, int] | None],
    color: tuple[int, int, int],
) -> bool:
    """Draw only a genuinely visible causal path, with a high-contrast breadcrumb style."""
    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    marker_points: list[tuple[int, int]] = []
    visible_length = 0.0
    for first_row, second_row, first, second in zip(
        causal_rows,
        causal_rows[1:],
        projected_history,
        projected_history[1:],
    ):
        gap_ns = int(second_row["timestamp_ns"]) - int(first_row["timestamp_ns"])
        if ('frame_index' in first_row and
                second_row['frame_index'] != first_row['frame_index'] + 1):
            continue
        if first is None or second is None or not 0 < gap_ns <= 250_000_000:
            continue
        segment = _clipped_segment(image, first, second)
        if segment is None:
            continue
        segments.append(segment)
        for point in (first, second):
            if point not in marker_points:
                marker_points.append(point)
        visible_length += float(
            np.hypot(segment[1][0] - segment[0][0], segment[1][1] - segment[0][1])
        )
    if visible_length < MIN_VISIBLE_TRAIL_PIXELS:
        return False

    for start, end in segments:
        cv2.line(image, start, end, (0, 0, 0), TRAIL_HALO_THICKNESS, cv2.LINE_AA)
        cv2.line(image, start, end, color, TRAIL_COLOR_THICKNESS, cv2.LINE_AA)
    height, width = image.shape[:2]
    for point in marker_points:
        if point == projected_history[-1] or not (0 <= point[0] < width and 0 <= point[1] < height):
            continue
        cv2.circle(image, point, TRAIL_MARKER_RADIUS + 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, point, TRAIL_MARKER_RADIUS, color, -1, cv2.LINE_AA)
        cv2.circle(image, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
    return True


def _draw_labels(image: np.ndarray, labels: list[dict]) -> list[tuple[int, int, int, int]]:
    """Separate large, non-overlapping actor cards from the true spatial trails."""
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.15
    card_width, card_height, gap = 370, 92, 10
    # Split by x rank, then preserve vertical order to reduce leader crossings.
    ordered = sorted(labels, key=lambda item: (item['anchor'][0], item['id']))
    capacity = (height - 240) // (card_height + gap)
    columns = max(2, int(np.ceil(len(ordered)/capacity)))
    if columns * (card_width + 12) > width:
        raise LabelCapacityExceeded('actor labels exceed readable frame capacity')
    groups = np.array_split(np.arange(len(ordered)), columns)
    placements = []
    for column, indices in enumerate(groups):
        group = [ordered[int(index)] for index in indices]
        right = column >= columns / 2
        group.sort(key=lambda item: (item['anchor'][1], item['id']))
        left = (width-(columns-column)*(card_width+12)) if right else 12+column*(card_width+12)
        positions = []
        for top in range(130, height-card_height-90, card_height+gap):
            if any(left-18 <= point[0] <= left+card_width+18 and top-18 <= point[1] <= top+card_height+18
                   for actor in labels for point in actor['protected']):
                continue
            positions.append(top)
        if len(positions) < len(group):
            raise LabelCapacityExceeded('not enough readable card space without covering actors or history')
        for item, top in zip(group, positions):
            edge = (left if right else left+card_width, top+card_height//2)
            cv2.line(image, item['anchor'], edge, (80, 80, 80), 2, cv2.LINE_AA)
            placements.append((item, left, top))
    for item, left, top in placements:
        cv2.rectangle(image, (left,top), (left+card_width,top+card_height), (20,20,20), -1)
        cv2.rectangle(image, (left,top), (left+7,top+card_height), item['color'], -1)
        cv2.putText(image, item['id']+'  '+item['speed'], (left+16,top+34), font, scale, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(image, item['state'], (left+16,top+74), font, scale, (235,235,235), 2, cv2.LINE_AA)
        center = (left+335,top+65)
        cv2.putText(image, 'HDG', (left+260,top+74), font, 0.6, (225,225,225), 1, cv2.LINE_AA)
        direction = item['heading']
        if direction is not None and np.linalg.norm(direction) >= 1:
            unit = direction/np.linalg.norm(direction)
            start = tuple(np.rint(np.array(center)-unit*23).astype(int))
            end = tuple(np.rint(np.array(center)+unit*23).astype(int))
            cv2.arrowedLine(image, start, end, (255,255,255), 4, cv2.LINE_AA, tipLength=0.35)
        else:
            cv2.putText(image, 'N/A', (left+308,top+74), font, 0.7, (255,255,255), 2, cv2.LINE_AA)
    return [(left, top, left+card_width, top+card_height) for _,left,top in placements]


def _draw_legend(image: np.ndarray) -> None:
    cv2.rectangle(image, (12,12), (image.shape[1]-12,108), (20,20,20), -1)
    for text, y in (
        ('ID + color = actor | trail = ground-relative history since entry', 48),
        ('Ring = NOW | WHITE HDG arrow = facing | gray line = label link', 88),
    ):
        cv2.putText(image, text, (28,y), cv2.FONT_HERSHEY_SIMPLEX, 1.02, (255,255,255), 2, cv2.LINE_AA)


def draw_motion_state(
    frame: np.ndarray,
    current_annotations: list[dict],
    tracks: dict[str, list[dict]],
    poses: dict[int, dict],
    annotation_timestamp_ns: int,
    image_pose: dict,
    sensor_pose: dict,
    intrinsics: dict,
    clip_state: ClipState,
    stop_threshold_mps: float = 0.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Draw only causal states at or before the current annotation timestamp."""
    target = frame.copy()
    height, width = frame.shape[:2]
    counts: defaultdict[str, int] = defaultdict(int)
    labels: list[dict] = []
    centers = []
    clip_state.frame_index += 1
    annotation_pose = poses[annotation_timestamp_ns]
    actors, hidden = visible_actors(current_annotations, annotation_pose, image_pose,
                                    sensor_pose, intrinsics, width, height)
    counts['occluded'] = hidden
    for item in actors:
        annotation, current_city, current_pixel = item['annotation'], item['center'], item['pixel']
        uuid = annotation['track_uuid']
        if uuid not in clip_state.identities:
            clip_state.identities[uuid] = len(clip_state.identities) + 1
        ordinal = clip_state.identities[uuid]
        causal_rows = clip_state.history[uuid]
        causal_rows.append(dict(timestamp_ns=annotation_timestamp_ns, center=current_city,
                                frame_index=clip_state.frame_index))
        history_city = np.array([row['center'] for row in causal_rows])
        color = identity_bgr(ordinal)
        projected_history: list[tuple[int, int] | None] = []
        if len(history_city):
            history_camera = city_to_camera(history_city, image_pose, sensor_pose)
            projected_history = [project_point(point, intrinsics) for point in history_camera]
            if _draw_trail(target, causal_rows, projected_history, color):
                counts["trailed"] += 1

        previous = causal_rows[-2] if len(causal_rows) >= 2 else None
        speed_mps: float | None = None
        if previous is not None:
            previous_ts = int(previous["timestamp_ns"])
            elapsed = (annotation_timestamp_ns - previous_ts) / 1_000_000_000
            if 0 < elapsed <= 0.25 and previous['frame_index'] == clip_state.frame_index - 1:
                previous_city = previous['center']
                speed_mps = float(np.linalg.norm(current_city - previous_city) / elapsed)

        heading_ego = np.array([1.0, 0.0, 0.0]) @ rotation(annotation).T
        heading_city = heading_ego @ rotation(annotation_pose).T
        arrow_length = min(4.0, max(1.5, float(annotation["length_m"]) / 2))
        heading_end_city = current_city + heading_city * arrow_length
        heading_end = project_point(city_to_camera(heading_end_city, image_pose, sensor_pose), intrinsics)
        direction = None if heading_end is None else np.array(heading_end)-np.array(current_pixel)
        short_id = f'{ordinal:02d}'
        centers.append((current_pixel, color, short_id))
        if speed_mps is None:
            speed_text = "N/A"
            state = "UNKNOWN"
        else:
            speed_text = f"~{speed_mps:.1f}m/s"
            state = "STOPPED" if speed_mps < stop_threshold_mps else "MOVING"
            counts["speed"] += 1
        labels.append({'anchor':current_pixel,'id':short_id,'speed':speed_text,
                       'protected':[current_pixel]+[point for point in projected_history if point is not None],
                       'state':state,'color':color,'heading':direction})
        counts["visible"] += 1
    card_boxes = _draw_labels(target, labels)
    for pixel, color, short_id in centers:
        cv2.circle(target, pixel, 13, (0,0,0), 5, cv2.LINE_AA)
        cv2.circle(target, pixel, 10, color, 4, cv2.LINE_AA)
        cv2.circle(target, pixel, 3, (255,255,255), -1, cv2.LINE_AA)
    # Number badges disambiguate reused palette colors and overlapping paths.
    badge_boxes = []
    for pixel, color, short_id in centers:
        placed = False
        for radius in range(22, 527, 42):
            for dx,dy in ((radius,-radius),(-radius-48,-radius),(radius,radius),(-radius-48,radius),
                          (-24,-radius-32),(-24,radius),(radius,-16),(-radius-48,-16)):
                x,y = pixel[0]+dx, pixel[1]+dy
                box = (x,y,x+48,y+32)
                if not (12 <= x and x+48 < width-12 and 112 <= y and y+32 < height-90):
                    continue
                if any(not(box[2]<a or c<box[0] or box[3]<b or d<box[1]) for a,b,c,d in badge_boxes):
                    continue
                if any(x-4 <= p[0] <= x+52 and y-4 <= p[1] <= y+36 for p,_,_ in centers):
                    continue
                if any(not(box[2]<a or c<box[0] or box[3]<b or d<box[1]) for a,b,c,d in card_boxes):
                    continue
                cv2.line(target,pixel,(x+24,y+16),(100,100,100),1,cv2.LINE_AA)
                cv2.rectangle(target,(x,y),(x+48,y+32),(0,0,0),-1)
                cv2.putText(target,short_id,(x+3,y+25),cv2.FONT_HERSHEY_SIMPLEX,.85,color,2,cv2.LINE_AA)
                badge_boxes.append(box)
                placed = True
                break
            if placed:
                break
        if not placed:
            raise LabelCapacityExceeded('no non-overlapping actor ID badge space')
    _draw_legend(target)
    # Target overlays must never alter the conditioning HUD already present in Input.
    target[height-78:height-11, 12:min(width-12,590)+1] = frame[height-78:height-11, 12:min(width-12,590)+1]
    return target, {key: int(counts[key]) for key in ("visible", "speed", "trailed", "occluded")}
