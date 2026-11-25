"""Deterministic renderers for CLRS array, graph, and string traces."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import DETAILED_RENDERERS, FPS, HEIGHT, PROBE_SCHEMAS, WIDTH
from .source import TraceRecord

BG = (11, 18, 31)
PANEL = (23, 33, 51)
WHITE = (238, 244, 252)
MUTED = (145, 161, 183)
BLUE = (69, 143, 255)
CYAN = (39, 213, 255)
GOLD = (255, 196, 64)
GREEN = (75, 221, 143)
MAGENTA = (241, 104, 211)
RED = (255, 103, 112)

FONT = ImageFont.load_default(size=16)
SMALL = ImageFont.load_default(size=13)
TITLE = ImageFont.load_default(size=25)
BIG = ImageFont.load_default(size=20)


def _argmax(value: np.ndarray) -> int:
    return int(np.argmax(value))


def _base(record: TraceRecord, step: int | None) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    title = record.algorithm.replace("_", " ").upper()
    draw.text((34, 24), title, font=TITLE, fill=WHITE)
    draw.text((34, 58), "Official CLRS-30 train trajectory", font=SMALL, fill=MUTED)
    if step is None:
        status = "INITIAL STATE"
    else:
        status = f"HINT {step + 1:02d} / {record.length:02d}"
    box = draw.textbbox((0, 0), status, font=FONT)
    draw.rounded_rectangle((WIDTH - (box[2] - box[0]) - 60, 24, WIDTH - 30, 54), 8, fill=PANEL)
    draw.text((WIDTH - (box[2] - box[0]) - 45, 31), status, font=FONT, fill=CYAN)
    progress_left, progress_right = 34, WIDTH - 34
    draw.rounded_rectangle((progress_left, 78, progress_right, 90), 6, fill=PANEL)
    if step is not None:
        progress = (step + 1) / record.length
        filled_right = progress_left + max(12, int((progress_right - progress_left) * progress))
        draw.rounded_rectangle((progress_left, 78, filled_right, 90), 6, fill=BLUE)
        marker = min(progress_right - 3, filled_right)
        draw.rectangle((marker - 3, 76, marker + 3, 92), fill=GOLD)
    return image, draw


def predecessor_order(pointers: np.ndarray) -> np.ndarray:
    """Invert the official probing.array predecessor representation."""
    pointers = pointers.astype(int)
    roots = np.flatnonzero(pointers == np.arange(len(pointers)))
    if len(roots) != 1:
        raise ValueError("array predecessor probe must have exactly one root")
    order = [int(roots[0])]
    while len(order) < len(pointers):
        successors = [
            index for index, predecessor in enumerate(pointers)
            if predecessor == order[-1] and index not in order
        ]
        if len(successors) != 1:
            raise ValueError("array predecessor probe is not one linear order")
        order.append(successors[0])
    return np.asarray(order)


def _array_order(record: TraceRecord, step: int | None) -> tuple[np.ndarray, np.ndarray]:
    key = record.inputs["key"]
    if record.algorithm != "insertion_sort" or step is None:
        ids = np.arange(len(key))
        return key, ids
    # pred_h maps each original node ID to the preceding original node ID.
    ids = predecessor_order(record.hints["pred_h"][step])
    return key[ids], ids


def _draw_array(record: TraceRecord, step: int | None, reveal_output: bool) -> Image.Image:
    image, draw = _base(record, step)
    values, node_ids = _array_order(record, step)
    n = len(values)
    left, right = 44, WIDTH - 44
    cell_w = (right - left) / n
    top, bottom = 205, 335
    low = high = mid = current_i = current_j = result = None
    if step is not None:
        hints = record.hints
        if record.algorithm == "binary_search":
            low, high, mid = (_argmax(hints[name][step]) for name in ("low", "high", "mid"))
        else:
            i_node, j_node = (_argmax(hints[name][step]) for name in ("i", "j"))
            current_i = int(np.flatnonzero(node_ids == i_node)[0])
            current_j = int(np.flatnonzero(node_ids == j_node)[0])
    if record.algorithm == "binary_search":
        result = _argmax(record.outputs["return"]) if reveal_output else None
        target = float(np.asarray(record.inputs["target"]))
        draw.text(
            (44, 98),
            "GOAL: first index with value >= target (lower bound)",
            font=SMALL,
            fill=MUTED,
        )
        draw.text((44, 120), f"TARGET  {target:.3f}", font=BIG, fill=GOLD)
        if step is not None:
            draw.rounded_rectangle(
                (left + low * cell_w, top - 16, left + (high + 1) * cell_w, bottom + 16),
                10, fill=(20, 64, 112), outline=BLUE, width=2,
            )
    else:
        draw.text((44, 120), "INSERTION STATE FROM pred_h", font=BIG, fill=MUTED)

    for index, value in enumerate(values):
        x0 = left + index * cell_w + 2
        x1 = left + (index + 1) * cell_w - 2
        color = PANEL
        outline = (65, 81, 104)
        width = 1
        if record.algorithm == "binary_search" and step is not None:
            if index == mid:
                color, outline, width = (91, 68, 21), GOLD, 3
            elif index in (low, high):
                color, outline, width = (13, 78, 91), CYAN, 3
        elif record.algorithm == "insertion_sort" and step is not None:
            if index == current_j:
                color, outline, width = (91, 68, 21), GOLD, 3
            if index == current_i:
                color, outline, width = (13, 78, 91), CYAN, 3
        draw.rounded_rectangle((x0, top, x1, bottom), 7, fill=color, outline=outline, width=width)
        label = f"{float(value):.2f}"
        tw = draw.textbbox((0, 0), label, font=SMALL)[2]
        draw.text(((x0 + x1 - tw) / 2, top + 48), label, font=SMALL, fill=WHITE)
        idx = str(index)
        iw = draw.textbbox((0, 0), idx, font=SMALL)[2]
        draw.text(((x0 + x1 - iw) / 2, bottom + 23), idx, font=SMALL, fill=MUTED)

    if step is not None:
        if record.algorithm == "binary_search":
            draw.text((44, 405), f"low={low}     mid={mid}     high={high}", font=BIG, fill=WHITE)
            if reveal_output:
                draw.text((570, 405), f"LOWER-BOUND INDEX {result}", font=BIG, fill=GREEN)
        else:
            draw.text((44, 405), f"i node={i_node}     j node={j_node}", font=BIG, fill=WHITE)
            if reveal_output:
                draw.text((610, 405), "OFFICIAL pred OUTPUT", font=BIG, fill=GREEN)
    draw.text((44, 490), "gold = current/mid   cyan = insertion or bounds   green = final output", font=SMALL, fill=MUTED)
    return image


def _node_positions(n: int) -> list[tuple[float, float]]:
    cx, cy, rx, ry = 465, 290, 305, 178
    return [
        (cx + rx * math.cos(-math.pi / 2 + 2 * math.pi * i / n),
         cy + ry * math.sin(-math.pi / 2 + 2 * math.pi * i / n))
        for i in range(n)
    ]


def _draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float], color, width=2) -> None:
    x0, y0 = start
    x1, y1 = end
    angle = math.atan2(y1 - y0, x1 - x0)
    x0 += 19 * math.cos(angle); y0 += 19 * math.sin(angle)
    x1 -= 19 * math.cos(angle); y1 -= 19 * math.sin(angle)
    draw.line((x0, y0, x1, y1), fill=color, width=width)
    size = 8
    draw.polygon([
        (x1, y1),
        (x1 - size * math.cos(angle - .55), y1 - size * math.sin(angle - .55)),
        (x1 - size * math.cos(angle + .55), y1 - size * math.sin(angle + .55)),
    ], fill=color)


def _draw_graph(record: TraceRecord, step: int | None, reveal_output: bool) -> Image.Image:
    image, draw = _base(record, step)
    adjacency = record.inputs["adj"] > .5
    weights = record.inputs["A"]
    n = adjacency.shape[0]
    positions = _node_positions(n)
    source = _argmax(record.inputs["s"])
    reachable = queued = settled = np.zeros(n, dtype=bool)
    parents = np.arange(n)
    distances = np.zeros(n)
    current = None
    if step is not None:
        parents = record.hints["pi_h"][step].astype(int)
        if record.algorithm == "bfs":
            reachable = record.hints["reach_h"][step] > .5
        else:
            queued = record.hints["in_queue"][step] > .5
            settled = record.hints["mark"][step] > .5
            distances = record.hints["d"][step]
            current = _argmax(record.hints["u"][step])

    for i in range(n):
        for j in range(n):
            if i == j or not adjacency[i, j]:
                continue
            _draw_arrow(draw, positions[i], positions[j], (54, 68, 90), 1)
            if record.algorithm == "dijkstra" and (step is None or i == current):
                x = (positions[i][0] + positions[j][0]) / 2
                y = (positions[i][1] + positions[j][1]) / 2
                draw.text((x, y), f"{weights[i,j]:.2f}", font=SMALL, fill=MUTED)

    if step is not None:
        previous_parents = (
            record.hints["pi_h"][step - 1].astype(int)
            if step > 0 else np.arange(n)
        )
        for node, parent in enumerate(parents):
            if node != parent:
                changed = parent != previous_parents[node]
                if record.algorithm == "bfs":
                    color, width = GREEN, 3
                else:
                    color, width = (MAGENTA, 3) if changed else ((74, 123, 102), 1)
                _draw_arrow(draw, positions[parent], positions[node], color, width)

    for i, (x, y) in enumerate(positions):
        fill, outline = PANEL, (92, 108, 131)
        if i == source:
            fill, outline = (91, 68, 21), GOLD
        if record.algorithm == "bfs" and reachable[i]:
            fill, outline = (13, 78, 91), CYAN
        if record.algorithm == "dijkstra":
            if queued[i]: fill, outline = (13, 78, 91), CYAN
            if settled[i]: fill, outline = (21, 82, 57), GREEN
            if i == current: fill, outline = (91, 68, 21), GOLD
        draw.ellipse((x - 18, y - 18, x + 18, y + 18), fill=fill, outline=outline, width=3)
        label = str(i)
        tw = draw.textbbox((0, 0), label, font=FONT)[2]
        draw.text((x - tw / 2, y - 9), label, font=FONT, fill=WHITE)
        if record.algorithm == "dijkstra" and step is not None and (queued[i] or settled[i] or i == source):
            draw.text((x - 15, y + 21), f"d={distances[i]:.2f}", font=SMALL, fill=MAGENTA)

    legend = "gold source/current   cyan reached/queued   green settled/BFS parent   magenta distance parent"
    draw.text((34, 505), legend, font=SMALL, fill=MUTED)
    if reveal_output:
        draw.text((720, 70), "OFFICIAL pi OUTPUT", font=SMALL, fill=GREEN)
    return image


def _draw_string(record: TraceRecord, step: int | None, reveal_output: bool) -> Image.Image:
    image, draw = _base(record, step)
    split = int(np.argmax(record.inputs["string"] > .5))
    symbols = record.inputs["key"].argmax(-1)
    alphabet = "ABCD"
    text = [alphabet[int(v)] for v in symbols[:split]]
    pattern = [alphabet[int(v)] for v in symbols[split:]]
    cell = 48
    x0 = 65
    text_y, pattern_y = 190, 330
    phase = i = q = k = s = None
    q_reset = k_reset = False
    if step is not None:
        phase = int(record.hints["phase"][step])
        i = _argmax(record.hints["i"][step])
        q = _argmax(record.hints["q"][step]) - split
        k = _argmax(record.hints["k"][step]) - split
        s = _argmax(record.hints["s"][step])
        q_reset = bool(record.hints["q_reset"][step] > .5)
        k_reset = bool(record.hints["k_reset"][step] > .5)
    draw.text((34, 128), "TEXT", font=FONT, fill=MUTED)
    for idx, char in enumerate(text):
        x = x0 + idx * cell
        outline = GOLD if phase == 1 and idx == i else (65, 81, 104)
        draw.rounded_rectangle((x, text_y, x + 40, text_y + 46), 6, fill=PANEL, outline=outline, width=3 if outline == GOLD else 1)
        draw.text((x + 13, text_y + 11), char, font=BIG, fill=WHITE)
        draw.text((x + 15, text_y + 52), str(idx), font=SMALL, fill=MUTED)
    draw.text((34, 278), "PATTERN", font=FONT, fill=MUTED)
    offset = s * cell if phase == 1 and s is not None else 0
    for idx, char in enumerate(pattern):
        x = x0 + offset + idx * cell
        outline = CYAN if step is not None and idx == q else (65, 81, 104)
        if phase == 0 and idx == k: outline = GREEN
        draw.rounded_rectangle((x, pattern_y, x + 40, pattern_y + 46), 6, fill=PANEL, outline=outline, width=3 if outline != (65,81,104) else 1)
        draw.text((x + 13, pattern_y + 11), char, font=BIG, fill=WHITE)
        draw.text((x + 15, pattern_y + 52), str(idx), font=SMALL, fill=MUTED)
    if step is not None:
        phase_name = "PREFIX TABLE" if phase == 0 else "MATCH TEXT"
        draw.text((680, 118), phase_name, font=BIG, fill=GOLD if phase else GREEN)
        detail = f"i={i}  q={q}  k={k}  s={s}"
        draw.text((680, 150), detail, font=FONT, fill=WHITE)
        if q_reset or k_reset:
            draw.text((680, 177), "RESET", font=FONT, fill=MAGENTA)
        if reveal_output:
            match = _argmax(record.outputs["match"])
            draw.text((680, 445), f"MATCH START {match}", font=BIG, fill=GREEN)
    draw.text((34, 505), "gold = text i / prefix q   cyan = pattern q   green = prefix k   magenta = reset", font=SMALL, fill=MUTED)
    return image


def _probe_color(probe_type: str) -> tuple[int, int, int]:
    if probe_type in {"mask_one", "categorical"}:
        return GOLD
    if probe_type == "mask":
        return CYAN
    if probe_type in {"pointer", "should_be_permutation"}:
        return GREEN
    return MAGENTA


def _short_sequence(values: np.ndarray, limit: int = 10) -> str:
    flat = np.asarray(values).reshape(-1)
    shown = flat[:limit]
    rendered = []
    for value in shown:
        number = float(value)
        rendered.append(str(int(number)) if number.is_integer() else f"{number:.2f}")
    suffix = ", …" if len(flat) > limit else ""
    return "[" + ", ".join(rendered) + suffix + "]"


def _probe_summary(value: np.ndarray, probe_type: str) -> str:
    array = np.asarray(value)
    if probe_type == "mask_one":
        return f"active={int(np.argmax(array))}"
    if probe_type == "mask":
        active = np.argwhere(array > 0.5)
        if array.ndim <= 1:
            return "active=" + _short_sequence(active.reshape(-1), 8)
        return f"active={len(active)} shape={'x'.join(map(str, array.shape))}"
    if probe_type == "categorical":
        decoded = np.argmax(array, axis=-1) if array.ndim > 0 else array
        return "class=" + _short_sequence(decoded, 8)
    if probe_type in {"pointer", "should_be_permutation"}:
        return "links=" + _short_sequence(array.astype(int), 8)
    if array.ndim == 0:
        return f"value={float(array):.3f}"
    if array.ndim == 1:
        return "values=" + _short_sequence(array, 8)
    finite = array[np.isfinite(array)]
    if finite.size:
        return (
            f"shape={'x'.join(map(str, array.shape))} "
            f"min={float(finite.min()):.2f} max={float(finite.max()):.2f}"
        )
    return f"shape={'x'.join(map(str, array.shape))}"


def _draw_probe_column(
    draw: ImageDraw.ImageDraw,
    record: TraceRecord,
    title: str,
    names: tuple[str, ...],
    values: dict[str, np.ndarray] | None,
    bounds: tuple[int, int, int, int],
    hidden: str,
) -> None:
    left, top, right, bottom = bounds
    draw.rounded_rectangle(bounds, 10, fill=PANEL, outline=(55, 72, 96), width=1)
    draw.text((left + 14, top + 10), title, font=FONT, fill=WHITE)
    content_top = top + 40
    row_height = max(23, min(40, (bottom - content_top - 8) // max(1, len(names))))
    for row, name in enumerate(names):
        y = content_top + row * row_height
        if y + 20 > bottom:
            break
        stage, location, probe_type = record.spec[name]
        color = _probe_color(str(probe_type))
        draw.ellipse((left + 14, y + 3, left + 21, y + 10), fill=color)
        draw.text((left + 28, y), name, font=SMALL, fill=WHITE)
        type_label = f"{location}/{probe_type}"
        type_width = draw.textbbox((0, 0), type_label, font=SMALL)[2]
        if type_width < right - left - 120:
            draw.text((right - type_width - 12, y), type_label, font=SMALL, fill=MUTED)
        summary = hidden if values is None else _probe_summary(values[name], str(probe_type))
        available = max(8, (right - left - 36) // 7)
        draw.text((left + 28, y + 13), summary[:available], font=SMALL, fill=color)


def _draw_schema_trace(record: TraceRecord, step: int | None, reveal_output: bool) -> Image.Image:
    """Render every publisher probe without guessing algorithm semantics."""
    image, draw = _base(record, step)
    input_names, hint_names, output_names = PROBE_SCHEMAS[record.algorithm]
    hint_values = None if step is None else {
        name: record.hints[name][step] for name in hint_names
    }
    output_values = record.outputs if reveal_output else None
    draw.text(
        (34, 98),
        "SCHEMA-BOUND OFFICIAL PROBE VIEW · no inferred or generated states",
        font=SMALL,
        fill=MUTED,
    )
    _draw_probe_column(
        draw, record, "OFFICIAL INPUTS", input_names, record.inputs,
        (28, 116, 300, 474), "",
    )
    _draw_probe_column(
        draw, record, "CHRONOLOGICAL HINTS", hint_names, hint_values,
        (314, 116, 710, 474), "pending",
    )
    _draw_probe_column(
        draw, record, "OFFICIAL OUTPUTS", output_names, output_values,
        (724, 116, 932, 474), "revealed at final hint",
    )
    draw.text(
        (34, 505),
        "gold active/category   cyan masks   green pointers/permutations   magenta scalars",
        font=SMALL,
        fill=MUTED,
    )
    return image


def render_frame(
    record: TraceRecord,
    step: int | None,
    *,
    reveal_output: bool = False,
) -> Image.Image:
    if reveal_output and step != record.length - 1:
        raise ValueError("official output may be revealed only at the final hint state")
    if record.algorithm in {"insertion_sort", "binary_search"}:
        return _draw_array(record, step, reveal_output)
    if record.algorithm in {"bfs", "dijkstra"}:
        return _draw_graph(record, step, reveal_output)
    if record.algorithm == "kmp_matcher":
        return _draw_string(record, step, reveal_output)
    if record.algorithm in PROBE_SCHEMAS and record.algorithm not in DETAILED_RENDERERS:
        return _draw_schema_trace(record, step, reveal_output)
    raise ValueError(f"no renderer contract for {record.algorithm}")


def render_timeline(record: TraceRecord, frame_map: Iterable[dict[str, object]]) -> Iterator[Image.Image]:
    for frame in frame_map:
        kind = frame["kind"]
        if kind == "clean":
            yield render_frame(record, None)
        elif kind == "hint":
            yield render_frame(record, int(frame["display_hint"]))
        elif kind == "output":
            yield render_frame(record, record.length - 1, reveal_output=True)
        else:
            raise ValueError(f"unsupported frame-map kind: {kind}")


def render_probe_legend(record: TraceRecord, output: Path) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.text((34, 24), f"{record.algorithm.replace('_', ' ').upper()} · REFERENCE LEGEND", font=TITLE, fill=WHITE)
    draw.text((34, 61), "Probe meanings are publisher-bound; colors describe renderer roles.", font=SMALL, fill=MUTED)
    inputs, hints, outputs = PROBE_SCHEMAS[record.algorithm]
    _draw_probe_column(draw, record, "VISIBLE INPUT PROBES", inputs, record.inputs, (28, 104, 300, 452), "")
    hint_values = {name: record.hints[name][0] for name in hints}
    _draw_probe_column(draw, record, "STATE / TRANSITION PROBES", hints, hint_values, (314, 104, 710, 452), "")
    _draw_probe_column(draw, record, "TERMINAL OUTPUT PROBES", outputs, record.outputs, (724, 104, 932, 452), "")
    draw.text((34, 478), "gold active/category   cyan masks   green pointers/permutations/output   magenta scalars", font=SMALL, fill=MUTED)
    draw.text((34, 505), "Use the demo for dynamics, then continue the current Input values; never copy demo values.", font=SMALL, fill=WHITE)
    image.save(output, format="PNG", optimize=False)


def encode_video(frames: Iterable[Image.Image], output: Path, frame_count: int) -> None:
    import imageio_ffmpeg
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FPS), "-i", "-", "-frames:v", str(frame_count), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "1", "-g", str(frame_count), "-keyint_min", str(frame_count),
        "-sc_threshold", "0", "-movflags", "+faststart", "-video_track_timescale", "90000",
        "-map_metadata", "-1", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    count = 0
    try:
        for frame in frames:
            process.stdin.write(frame.convert("RGB").tobytes())
            count += 1
        process.stdin.close()
        code = process.wait()
    except Exception:
        process.kill(); process.wait(); raise
    if count != frame_count or code != 0:
        raise ValueError(f"video encoding failed: frames={count} exit={code}")
