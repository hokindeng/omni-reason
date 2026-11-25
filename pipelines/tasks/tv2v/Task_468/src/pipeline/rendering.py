"""Task468 engineering contract; no I/O, source trust, or Gate B approval."""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from PIL import Image, ImageDraw

SIZE = (960, 540)
FPS = 25
WINDOW_FRAMES = 50
WINDOW_STRIDE_NUMERATOR = 25
WINDOW_STRIDE_DENOMINATOR = 2
WIDTH = 3
EPSILON = 1e-6
COLORS = {
    "boundary": (40, 210, 255), "halfway": (255, 235, 60),
    "circle": (245, 90, 205), "penalty": (80, 235, 90),
    "goal_area": (255, 160, 40), "goal": (190, 135, 255),
}
CLASS_GROUPS = {
    **{f"Side line {name}": "boundary" for name in ("top", "bottom", "left", "right")},
    "Middle line": "halfway",
    **{f"Circle {name}": "circle" for name in ("central", "left", "right")},
    **{f"Big rect. {side} {part}": "penalty"
       for side in ("left", "right") for part in ("top", "bottom", "main")},
    **{f"Small rect. {side} {part}": "goal_area"
       for side in ("left", "right") for part in ("top", "bottom", "main")},
    **{f"Goal {side} {part}": "goal"
       for side in ("left", "right") for part in ("crossbar", "post left", "post right")},
}
PROMPT = 'Reconstruct the pitch markings and goal frames in this soccer video as thin colored lines on a black background. Use cyan for the pitch boundaries, yellow for the halfway line, magenta for the center circle and penalty arcs, green for the penalty-area lines, orange for the goal-area lines, and purple for the goalposts and crossbars. Keep the original camera view and movement, and synchronize the line animation with the input. Continue the markings behind players while keeping the rest of the background black.'


class ContractError(ValueError):
    pass


def finite(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ContractError("coordinates must be finite numbers, not booleans or strings")
    return float(value)


def clip_segment(a, b):
    """Intersection with [0,1]^2, never independent endpoint clamping."""
    x, y, bx, by = (finite(value) for value in (*a, *b))
    dx, dy = bx-x, by-y
    lo, hi = 0.0, 1.0
    for denominator, numerator in ((-dx, x), (dx, 1-x), (-dy, y), (dy, 1-y)):
        if denominator == 0:
            if numerator < 0:
                return None
        else:
            t = numerator / denominator
            if denominator < 0:
                lo = max(lo, t)
            else:
                hi = min(hi, t)
            if lo > hi:
                return None
    if lo == hi or (dx == 0 and dy == 0):
        return None
    return ((x+lo*dx, y+lo*dy), (x+hi*dx, y+hi*dy))


def normalize_lines(lines):
    if not isinstance(lines, dict):
        raise ContractError("lines must be an object")
    for name in lines:
        if not isinstance(name, str) or name not in CLASS_GROUPS:
            raise ContractError("unknown official pitch-line class")
    result = []
    for name, points in sorted(lines.items()):
        if not isinstance(points, list) or len(points) < 2:
            raise ContractError("line chain requires at least two points")
        values = []
        for point in points:
            if not isinstance(point, dict) or not {"x", "y"} <= point.keys():
                raise ContractError("line point requires x and y")
            values.append((finite(point["x"]), finite(point["y"])))
        result.append((name, tuple(values)))
    return result


def frame_facts(lines):
    chains = normalize_lines(lines)
    visible, outside, segments = 0, 0, 0
    for _name, values in chains:
        outside += sum(not (-EPSILON <= x <= 1+EPSILON and -EPSILON <= y <= 1+EPSILON)
                       for x, y in values)
        count = sum(clip_segment(a, b) is not None for a, b in zip(values, values[1:]))
        visible += count > 0
        segments += count
    return {
        "visible_named_lines": visible, "visible_segments": segments,
        "outside_points": outside, "eligible": len(chains) >= 3 and visible >= 3,
    }


def render_frame(lines):
    result = Image.new("RGB", SIZE, (0, 0, 0))
    draw = ImageDraw.Draw(result)
    try:
        for name, values in normalize_lines(lines):
            color = COLORS[CLASS_GROUPS[name]]
            if all(-EPSILON <= x <= 1+EPSILON and -EPSILON <= y <= 1+EPSILON
                   for x, y in values):
                # Preserve the existing in-bounds polyline raster, including
                # Python's ties-to-even rounding and only sub-epsilon snapping.
                pixels = [(round(min(1, max(0, x))*959), round(min(1, max(0, y))*539))
                          for x, y in values]
                draw.line(pixels, fill=color, width=WIDTH)
            else:
                for a, b in zip(values, values[1:]):
                    clipped = clip_segment(a, b)
                    if clipped is not None:
                        draw.line([(round(x*959), round(y*539)) for x,y in clipped],
                                  fill=color, width=WIDTH)
    except BaseException:
        result.close()
        raise
    return result


def contract_digest():
    value = {
        "schema": "task468-line-raster/1-engineering", "size": SIZE, "fps": FPS,
        "window_frames": WINDOW_FRAMES, "window_stride_frames": [WINDOW_STRIDE_NUMERATOR, WINDOW_STRIDE_DENOMINATOR], "line_width": WIDTH,
        "background": [0, 0, 0], "classes": CLASS_GROUPS, "colors": COLORS,
        "rounding": "python-ties-to-even", "epsilon": EPSILON,
        "order": "lexicographic-official-line-class",
        "clipping": "unit-canvas-segment-intersection-retain-inbounds-polyline",
        "prompt": PROMPT,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
