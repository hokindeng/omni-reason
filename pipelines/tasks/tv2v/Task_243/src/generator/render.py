"""Deterministic path planner, first-person ray caster, and online map renderer."""

from __future__ import annotations

import heapq
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import Polygon, Scene, Segment


WIDTH, HEIGHT, FPS = 640, 360, 12
FOV = math.radians(78)
GRID_MM = 100.0
CAMERA_HEIGHT_MM = 1550.0
MAX_FRAMES = 300
MIN_FRAMES = 120
SCAN_FRAMES = 24
OBSERVED_FLOOR_COLOR = (112, 151, 105)


@dataclass(frozen=True)
class Transform:
    minimum: np.ndarray
    scale: float
    offset: np.ndarray

    def points(self, xy: np.ndarray) -> np.ndarray:
        value = (np.asarray(xy) - self.minimum) * self.scale + self.offset
        value[..., 1] = HEIGHT - 1 - value[..., 1]
        return np.rint(value).astype(np.int32)


def _bounds(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    all_points = np.concatenate([room.vertices for room in scene.rooms], axis=0)
    return all_points.min(axis=0), all_points.max(axis=0)


def transform_for(scene: Scene, margin: int = 18) -> Transform:
    minimum, maximum = _bounds(scene)
    span = maximum - minimum
    if np.any(span < 100):
        raise ValueError("scene floor-plan extent is degenerate")
    scale = min((WIDTH - 2 * margin) / span[0], (HEIGHT - 2 * margin) / span[1])
    drawn = span * scale
    offset = np.array([(WIDTH - drawn[0]) / 2, (HEIGHT - drawn[1]) / 2])
    return Transform(minimum, float(scale), offset)


def _grid(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    minimum, maximum = _bounds(scene)
    pad = 300.0
    origin = minimum - pad
    size = np.ceil((maximum - minimum + 2 * pad) / GRID_MM).astype(int) + 1
    if np.prod(size) > 2_000_000:
        raise ValueError("scene navigation grid exceeds safety bound")
    mask = np.zeros((int(size[1]), int(size[0])), np.uint8)
    to_grid = lambda points: np.rint((np.asarray(points) - origin) / GRID_MM).astype(np.int32)
    for room in scene.rooms:
        cv2.fillPoly(mask, [to_grid(room.vertices)], 255)
    for wall in scene.walls:
        a, b = to_grid(np.vstack([wall.start, wall.end]))
        cv2.line(mask, tuple(a), tuple(b), 0, 3, cv2.LINE_8)
    for door in scene.doors:
        a, b = to_grid(np.vstack([door.start, door.end]))
        cv2.line(mask, tuple(a), tuple(b), 255, 5, cv2.LINE_8)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    for door in scene.doors:
        a, b = to_grid(np.vstack([door.start, door.end]))
        cv2.line(mask, tuple(a), tuple(b), 255, 3, cv2.LINE_8)
    return mask, origin


def _nearest_free(mask: np.ndarray, point: tuple[int, int]) -> tuple[int, int]:
    x0, y0 = point
    for radius in range(0, 40):
        candidates = []
        for y in range(max(0, y0 - radius), min(mask.shape[0], y0 + radius + 1)):
            for x in range(max(0, x0 - radius), min(mask.shape[1], x0 + radius + 1)):
                if max(abs(x - x0), abs(y - y0)) == radius and mask[y, x]:
                    candidates.append((x, y))
        if candidates:
            return min(candidates, key=lambda p: ((p[0]-x0)**2 + (p[1]-y0)**2, p[1], p[0]))
    raise ValueError("no traversable point near room centroid")


def _astar(mask: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    if start == goal:
        return [start]
    moves = ((1,0,1.0), (-1,0,1.0), (0,1,1.0), (0,-1,1.0),
             (1,1,math.sqrt(2)), (1,-1,math.sqrt(2)), (-1,1,math.sqrt(2)), (-1,-1,math.sqrt(2)))
    queue = [(0.0, 0.0, start)]
    previous: dict[tuple[int,int], tuple[int,int]] = {}
    cost = {start: 0.0}
    while queue:
        _, current_cost, current = heapq.heappop(queue)
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return path[::-1]
        if current_cost != cost.get(current):
            continue
        for dx, dy, step in moves:
            nxt = (current[0] + dx, current[1] + dy)
            if not (0 <= nxt[0] < mask.shape[1] and 0 <= nxt[1] < mask.shape[0] and mask[nxt[1], nxt[0]]):
                continue
            if dx and dy and (not mask[current[1], nxt[0]] or not mask[nxt[1], current[0]]):
                continue
            candidate = current_cost + step
            if candidate < cost.get(nxt, math.inf):
                cost[nxt], previous[nxt] = candidate, current
                heuristic = math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                heapq.heappush(queue, (candidate + heuristic, candidate, nxt))
    return None


def plan_path(scene: Scene) -> np.ndarray:
    mask, origin = _grid(scene)
    centroids = []
    for room in scene.rooms:
        center = room.vertices.mean(axis=0)
        grid_point = tuple(np.rint((center - origin) / GRID_MM).astype(int))
        centroids.append((room.semantic_id, _nearest_free(mask, grid_point)))
    unvisited = dict(centroids)
    current_id = min(unvisited)
    current = unvisited.pop(current_id)
    route = [current]
    while unvisited:
        options = []
        for room_id, goal in sorted(unvisited.items()):
            path = _astar(mask, current, goal)
            if path is not None:
                options.append((len(path), room_id, path))
        if not options:
            break
        _, room_id, segment = min(options, key=lambda item: (item[0], item[1]))
        route.extend(segment[1:])
        current = route[-1]
        del unvisited[room_id]
    if unvisited:
        raise ValueError("declared rooms are not connected through traversable door openings")
    if len(route) < 2:
        # Give single-room scenes a deterministic diagonal sweep.
        ys, xs = np.where(mask > 0)
        candidates = sorted(zip(xs.tolist(), ys.tolist()))
        if len(candidates) < 2:
            raise ValueError("scene has no usable navigation path")
        route = [candidates[len(candidates)//4], candidates[3*len(candidates)//4]]
        path = _astar(mask, route[0], route[1])
        if path is None:
            raise ValueError("single-room navigation path is disconnected")
        route = path
    points = origin + np.asarray(route, dtype=float) * GRID_MM
    keep = [0]
    for index in range(1, len(points)-1):
        before, after = points[index] - points[index-1], points[index+1] - points[index]
        if not np.allclose(before / max(np.linalg.norm(before), 1), after / max(np.linalg.norm(after), 1)):
            keep.append(index)
    keep.append(len(points)-1)
    points = points[keep]
    distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    frame_count = int(np.clip(math.ceil(distance[-1] / 85.0) + 2 * SCAN_FRAMES, MIN_FRAMES, MAX_FRAMES))
    samples = np.linspace(0, distance[-1], frame_count - 2 * SCAN_FRAMES)
    moving = np.column_stack([np.interp(samples, distance, points[:, axis]) for axis in range(2)])
    return np.vstack([
        np.repeat(moving[:1], SCAN_FRAMES, axis=0),
        moving,
        np.repeat(moving[-1:], SCAN_FRAMES, axis=0),
    ])


def headings(path: np.ndarray) -> np.ndarray:
    edge_delta = np.diff(path, axis=0)
    moving_edges = np.flatnonzero(np.linalg.norm(edge_delta, axis=1) > 1e-6)
    if len(moving_edges) == 0:
        raise ValueError("camera path has no translational movement")
    edge_angles = np.unwrap(np.arctan2(edge_delta[moving_edges, 1], edge_delta[moving_edges, 0]))
    interpolated = np.interp(np.arange(len(edge_delta)), moving_edges, edge_angles)
    raw = np.concatenate([interpolated, interpolated[-1:]])
    kernel = np.ones(9) / 9
    padded = np.pad(raw, (4,4), mode="edge")
    result = np.convolve(padded, kernel, mode="valid")
    first_moving_frame = int(moving_edges[0] + 1)
    last_moving_frame = int(moving_edges[-1] + 1)
    # A deterministic 180-degree look-around precedes translation and follows
    # arrival. It ends/starts aligned with travel, so there is no heading jump.
    result[:first_moving_frame] = np.linspace(
        result[first_moving_frame] - math.pi,
        result[first_moving_frame],
        first_moving_frame,
    )
    suffix_count = len(result) - last_moving_frame - 1
    if suffix_count > 0:
        result[last_moving_frame + 1:] = np.linspace(
            result[last_moving_frame],
            result[last_moving_frame] + math.pi,
            suffix_count + 1,
        )[1:]
    return result


def _ray_hits(origin: np.ndarray, angles: np.ndarray, segments: tuple[Segment, ...]) -> tuple[np.ndarray, np.ndarray]:
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    a = np.asarray([item.start for item in segments], dtype=float)
    vectors = np.asarray([item.end - item.start for item in segments], dtype=float)
    q = a[None, :, :] - origin[None, None, :]
    r = directions[:, None, :]
    s = vectors[None, :, :]
    cross_rs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    cross_qs = q[..., 0] * s[..., 1] - q[..., 1] * s[..., 0]
    cross_qr = q[..., 0] * r[..., 1] - q[..., 1] * r[..., 0]
    valid_denominator = np.abs(cross_rs) > 1e-8
    t = np.where(valid_denominator, cross_qs / np.where(valid_denominator, cross_rs, 1), np.inf)
    u = np.where(valid_denominator, cross_qr / np.where(valid_denominator, cross_rs, 1), np.inf)
    valid = (t > 1) & (u >= -1e-7) & (u <= 1 + 1e-7)
    distances = np.where(valid, t, np.inf)
    indices = np.argmin(distances, axis=1)
    nearest = distances[np.arange(len(angles)), indices]
    if not np.isfinite(nearest).all():
        raise ValueError("camera ray escaped the closed floor-plan geometry")
    return nearest, indices


def _door_is_open(scene: Scene, door: Segment) -> bool:
    midpoint = (door.start + door.end) / 2
    for wall in scene.walls:
        vector = wall.end - wall.start
        ratio = float(np.clip(np.dot(midpoint - wall.start, vector) / max(np.dot(vector, vector), 1), 0, 1))
        if float(np.linalg.norm(midpoint - (wall.start + ratio * vector))) <= 120:
            return False
    return True


def _door_leaf(door: Segment) -> Segment:
    vector = door.end - door.start
    perpendicular = np.array([-vector[1], vector[0]], dtype=float)
    perpendicular /= max(float(np.linalg.norm(perpendicular)), 1.0)
    leaf_end = door.start + perpendicular * float(np.linalg.norm(vector)) * 0.82
    return Segment(door.start.copy(), leaf_end, "door", door.z_min, door.z_max)


def _render_segments(scene: Scene) -> tuple[Segment, ...]:
    leaves = tuple(_door_leaf(door) for door in scene.doors if _door_is_open(scene, door))
    return (*scene.walls, *leaves)


def _feature_at(point: np.ndarray, features: tuple[Segment, ...]) -> Segment | None:
    best: tuple[float, Segment | None] = (math.inf, None)
    for feature in features:
        vector = feature.end - feature.start
        ratio = float(np.clip(np.dot(point - feature.start, vector) / max(np.dot(vector, vector), 1), 0, 1))
        distance = float(np.linalg.norm(point - (feature.start + ratio * vector)))
        if distance < best[0]:
            best = (distance, feature)
    return best[1] if best[0] <= 180 else None


def view_angles(heading: float, width: int) -> np.ndarray:
    """Return world-space ray angles ordered from screen-left to screen-right."""
    if width < 2:
        raise ValueError("view width must contain at least two rays")
    # World +y is counter-clockwise from heading and therefore appears on the
    # left side of a conventional first-person view. Keep this ordering shared
    # by rendering and map observation so the two views cannot be mirrored.
    return heading + np.linspace(FOV / 2, -FOV / 2, width)


def render_input(scene: Scene, position: np.ndarray, heading: float) -> tuple[np.ndarray, np.ndarray]:
    angles = view_angles(heading, WIDTH)
    render_segments = _render_segments(scene)
    semantic_features = (
        *scene.doors,
        *scene.windows,
        *(segment for segment in render_segments if segment.kind in {"door", "window"}),
    )
    distances, indices = _ray_hits(position, angles, render_segments)
    corrected = distances * np.cos(angles - heading)
    focal = WIDTH / (2 * math.tan(FOV/2))
    top = np.clip(np.rint(HEIGHT/2 - (scene.wall_height_mm-CAMERA_HEIGHT_MM)*focal/corrected), 0, HEIGHT-1).astype(int)
    bottom = np.clip(np.rint(HEIGHT/2 + CAMERA_HEIGHT_MM*focal/corrected), 0, HEIGHT-1).astype(int)
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    frame[:HEIGHT//2] = (202, 195, 185)
    for y in range(HEIGHT//2, HEIGHT):
        shade = int(105 - 35 * (y-HEIGHT/2)/(HEIGHT/2))
        frame[y] = (shade, shade+8, shade+12)
    palette = {"wall": np.array([174, 184, 194]), "door": np.array([72, 122, 172]), "window": np.array([205, 164, 78])}
    for x in range(WIDTH):
        hit = position + np.array([math.cos(angles[x]), math.sin(angles[x])]) * distances[x]
        shade = float(np.clip(1.15 - corrected[x]/14000, .45, 1.0))
        wall_color = np.clip(palette["wall"] * shade, 0, 255).astype(np.uint8)
        cv2.line(frame, (x, top[x]), (x, bottom[x]), tuple(int(v) for v in wall_color), 1)
        hit_segment = render_segments[int(indices[x])]
        feature = _feature_at(hit, semantic_features)
        if hit_segment.kind in {"door", "window"}:
            feature = hit_segment
        if feature is not None:
            feature_top = int(np.clip(round(HEIGHT/2 - (feature.z_max-CAMERA_HEIGHT_MM)*focal/corrected[x]), top[x], bottom[x]))
            feature_bottom = int(np.clip(round(HEIGHT/2 - (feature.z_min-CAMERA_HEIGHT_MM)*focal/corrected[x]), top[x], bottom[x]))
            feature_color = np.clip(palette[feature.kind] * shade, 0, 255).astype(np.uint8)
            cv2.line(frame, (x, feature_top), (x, feature_bottom), tuple(int(v) for v in feature_color), 1)
    # Stable visual conventions; no trajectory, depth, or geometry labels are overlaid.
    cv2.rectangle(frame, (0, 0), (WIDTH-1, HEIGHT-1), (20,20,20), 2)
    return frame, distances


def render_target(scene: Scene, transform: Transform, observed: np.ndarray) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), (34, 37, 42), np.uint8)
    layout = np.zeros_like(frame)
    for room in scene.rooms:
        cv2.fillPoly(layout, [transform.points(room.vertices)], OBSERVED_FLOOR_COLOR)
    frame[observed > 0] = layout[observed > 0]
    def segment_visible(segment: Segment) -> bool:
        samples = segment.start[None] + np.linspace(0,1,17)[:,None] * (segment.end-segment.start)[None]
        pixels = transform.points(samples)
        return any(0 <= x < WIDTH and 0 <= y < HEIGHT and observed[y,x] for x,y in pixels)
    for wall in scene.walls:
        if segment_visible(wall):
            a,b = transform.points(np.vstack([wall.start, wall.end]))
            cv2.line(frame, tuple(a), tuple(b), (238,238,235), 3, cv2.LINE_AA)
    for features, color, thickness in ((scene.doors,(65,170,235),5), (scene.windows,(235,188,75),5)):
        for feature in features:
            if segment_visible(feature):
                a,b = transform.points(np.vstack([feature.start, feature.end]))
                cv2.line(frame, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)
    return frame


def update_observed(mask: np.ndarray, transform: Transform, position: np.ndarray, heading: float, distances: np.ndarray) -> None:
    angles = view_angles(heading, len(distances))
    endpoints = position[None] + np.column_stack([np.cos(angles), np.sin(angles)]) * distances[:,None]
    polygon = np.vstack([position, endpoints, position])
    cv2.fillPoly(mask, [transform.points(polygon)], 255)


def encode_frames(frames_dir: Path, output: Path, ffmpeg: str) -> None:
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(FPS),
               "-i", str(frames_dir / "%06d.png"), "-c:v", "libx264", "-preset", "medium",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    subprocess.run(command, check=True)
