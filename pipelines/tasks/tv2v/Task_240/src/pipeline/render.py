"""Deterministic, compact PlotQA evidence-trace renderer."""

from __future__ import annotations

import copy
import math
import subprocess
from pathlib import Path
from typing import Any, Iterable, Iterator

from PIL import Image, ImageDraw, ImageFont

from .config import FPS, FRAME_COUNT
from .source import Operand, ReasoningTrace

CYAN = (20, 207, 255, 255)
GOLD = (255, 199, 55, 255)
GREEN = (91, 232, 155, 255)
WHITE = (246, 250, 255, 255)
INK = (7, 14, 26, 225)


CALLOUT_FONT_SIZE = 26
FORMULA_FONT_SIZE = 38
SOURCE_TITLE_FONT_SIZE = 28
SOURCE_AXIS_FONT_SIZE = 26
SOURCE_TICK_FONT_SIZE = 22
SOURCE_LEGEND_FONT_SIZE = 24
READABILITY_MARGINS = (96, 48, 300, 64)  # left, top, right, bottom
SMALL = ImageFont.load_default(size=CALLOUT_FONT_SIZE)
FORMULA = ImageFont.load_default(size=FORMULA_FONT_SIZE)


def pad_even(image: Image.Image) -> Image.Image:
    width = image.width + image.width % 2
    height = image.height + image.height % 2
    if (width, height) == image.size:
        return image.convert("RGB")
    result = Image.new("RGB", (width, height), "white")
    result.paste(image.convert("RGB"), (0, 0))
    return result


def _is_bbox(value: Any) -> bool:
    return isinstance(value, dict) and all(
        key in value and isinstance(value[key], (int, float)) for key in ("x", "y", "w", "h")
    )


def _offset_annotation_bboxes(value: Any, dx: int, dy: int) -> None:
    if _is_bbox(value):
        value["x"] = float(value["x"]) + dx
        value["y"] = float(value["y"]) + dy
        return
    if isinstance(value, dict):
        for child in value.values():
            _offset_annotation_bboxes(child, dx, dy)
    elif isinstance(value, list):
        for child in value:
            _offset_annotation_bboxes(child, dx, dy)


def _font_for_width(text: str, desired_size: int, max_width: float | None) -> ImageFont.ImageFont:
    size = desired_size
    while size > 16:
        font = ImageFont.load_default(size=size)
        if max_width is None or font.getlength(text) <= max_width:
            return font
        size -= 1
    return ImageFont.load_default(size=size)


def _render_text_patch(
    text: str,
    font: ImageFont.ImageFont,
    vertical: bool,
) -> Image.Image:
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1), "white"))
    text_bbox = probe.textbbox((0, 0), text, font=font)
    width = max(1, text_bbox[2] - text_bbox[0])
    height = max(1, text_bbox[3] - text_bbox[1])
    patch = Image.new("RGB", (width + 8, height + 6), "white")
    draw = ImageDraw.Draw(patch)
    draw.text((4 - text_bbox[0], 3 - text_bbox[1]), text, font=font, fill=(55, 55, 55))
    return patch.rotate(90, expand=True, fillcolor="white") if vertical else patch


def _replace_text(
    image: Image.Image,
    text: str,
    bbox: dict[str, float],
    font_size: int,
    *,
    horizontal_anchor: str,
    vertical_anchor: str = "center",
    vertical: bool = False,
    max_width: float | None = None,
) -> dict[str, float]:
    font = _font_for_width(text, font_size, max_width if not vertical else None)
    patch = _render_text_patch(text, font, vertical)
    old_left = float(bbox["x"])
    old_top = float(bbox["y"])
    old_right = old_left + float(bbox["w"])
    old_bottom = old_top + float(bbox["h"])
    if horizontal_anchor == "left":
        x = old_left
    elif horizontal_anchor == "right":
        x = old_right - patch.width
    else:
        x = (old_left + old_right - patch.width) / 2
    if vertical_anchor == "top":
        y = old_top
    elif vertical_anchor == "bottom":
        y = old_bottom - patch.height
    else:
        y = (old_top + old_bottom - patch.height) / 2
    x = min(max(0, round(x)), image.width - patch.width)
    y = min(max(0, round(y)), image.height - patch.height)
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (
            max(0, math.floor(old_left - 2)),
            max(0, math.floor(old_top - 2)),
            min(image.width, math.ceil(old_right + 2)),
            min(image.height, math.ceil(old_bottom + 2)),
        ),
        fill="white",
    )
    draw.rectangle(
        (
            max(0, x - 2), max(0, y - 2),
            min(image.width, x + patch.width + 2),
            min(image.height, y + patch.height + 2),
        ),
        fill="white",
    )
    image.paste(patch, (x, y))
    return {"x": float(x), "y": float(y), "w": float(patch.width), "h": float(patch.height)}


def _erase_bbox(image: Image.Image, bbox: dict[str, float], pad: int = 3) -> None:
    ImageDraw.Draw(image).rectangle(
        (
            max(0, math.floor(float(bbox["x"]) - pad)),
            max(0, math.floor(float(bbox["y"]) - pad)),
            min(image.width, math.ceil(float(bbox["x"]) + float(bbox["w"]) + pad)),
            min(image.height, math.ceil(float(bbox["y"]) + float(bbox["h"]) + pad)),
        ),
        fill="white",
    )


def _relayout_legend(
    image: Image.Image,
    legend: dict[str, Any],
    plot: dict[str, float],
) -> None:
    items = legend.get("items", [])
    if not items:
        return
    previews: list[Image.Image] = []
    for item in items:
        preview_bbox = item.get("preview", {}).get("bbox")
        if not _is_bbox(preview_bbox):
            previews.append(Image.new("RGB", (20, 20), "white"))
            continue
        previews.append(image.crop(tuple(round(value) for value in _box(preview_bbox))))
        _erase_bbox(image, preview_bbox)
        label_bbox = item.get("label", {}).get("bbox")
        if _is_bbox(label_bbox):
            _erase_bbox(image, label_bbox)
    if _is_bbox(legend.get("bbox")):
        legend_bbox = legend["bbox"]
        plot_right = float(plot["x"]) + float(plot["w"])
        # Erase the old legend frame only outside the plot. Some PlotQA legend frames touch the
        # plot border exactly, so generic padding here would alter otherwise preserved plot pixels.
        legend_right = float(legend_bbox["x"]) + float(legend_bbox["w"])
        if legend_right >= plot_right:
            ImageDraw.Draw(image).rectangle(
                (
                    max(plot_right, float(legend_bbox["x"])),
                    float(legend_bbox["y"]),
                    legend_right,
                    float(legend_bbox["y"]) + float(legend_bbox["h"]),
                ),
                fill="white",
            )

    row_height = 30
    x = round(float(plot["x"]) + float(plot["w"]) + 18)
    original_y = float(legend.get("bbox", {}).get("y", plot["y"]))
    max_y = image.height - len(items) * row_height - 8
    y = round(min(max(float(plot["y"]), original_y), max_y))
    right_edge = x
    for index, (item, preview) in enumerate(zip(items, previews)):
        row_y = y + index * row_height
        preview_x = x
        preview_y = row_y + max(0, (row_height - preview.height) // 2)
        image.paste(preview, (preview_x, preview_y))
        item.setdefault("preview", {})["bbox"] = {
            "x": float(preview_x), "y": float(preview_y),
            "w": float(preview.width), "h": float(preview.height),
        }
        label = item.setdefault("label", {})
        text = str(label.get("text", item.get("model", "")))
        placeholder = {
            "x": float(preview_x + preview.width + 8),
            "y": float(row_y),
            "w": 1.0,
            "h": float(row_height),
        }
        label["bbox"] = _replace_text(
            image,
            text,
            placeholder,
            SOURCE_LEGEND_FONT_SIZE,
            horizontal_anchor="left",
            max_width=image.width - placeholder["x"] - 10,
        )
        right_edge = max(right_edge, round(label["bbox"]["x"] + label["bbox"]["w"]))
    legend["bbox"] = {
        "x": float(x - 8), "y": float(y - 4),
        "w": float(right_edge - x + 16), "h": float(len(items) * row_height + 8),
    }


def enlarge_source_typography(
    source: Image.Image,
    annotation: dict[str, Any],
) -> tuple[Image.Image, dict[str, Any]]:
    """Create a readable chart while preserving every source data-mark pixel.

    PlotQA supplies exact text and bounding boxes. The source image is shifted onto a larger white
    canvas, then annotated text boxes and their neighboring whitespace are redrawn at larger sizes.
    Model marks are never resampled, erased, or recomputed.
    """
    left, top, right, bottom = READABILITY_MARGINS
    readable = Image.new(
        "RGB", (source.width + left + right, source.height + top + bottom), "white"
    )
    readable.paste(source.convert("RGB"), (left, top))
    transformed = copy.deepcopy(annotation)
    _offset_annotation_bboxes(transformed, left, top)
    general = transformed.get("general_figure_info", {})
    plot = general.get("plot_info", {}).get("bbox", {})
    legend = general.get("legend", {})
    if plot:
        _relayout_legend(readable, legend, plot)
        # PlotQA title bboxes can be a few pixels narrower than their rasterized text. Clearing the
        # complete source title strip prevents residual glyphs while stopping before both the plot
        # and the first data mark (some high values extend a few pixels above the plot bbox).
        data_tops = [
            float(bbox["y"])
            for model in transformed.get("models", [])
            for bbox in model.get("bboxes", [])
            if _is_bbox(bbox)
        ]
        clear_end = min(
            math.floor(float(plot["y"])) - 1,
            math.floor(min(data_tops)) - 1 if data_tops else readable.height,
        )
        ImageDraw.Draw(readable).rectangle(
            (0, top, readable.width, max(top, clear_end)),
            fill="white",
        )

    title = general.get("title", {})
    if title.get("text") and _is_bbox(title.get("bbox")):
        _erase_bbox(readable, title["bbox"])
        title_slot = {
            "x": float(plot.get("x", title["bbox"]["x"])),
            "y": 5.0,
            "w": float(plot.get("w", title["bbox"]["w"])),
            "h": 34.0,
        }
        title["bbox"] = _replace_text(
            readable,
            str(title["text"]),
            title_slot,
            SOURCE_TITLE_FONT_SIZE,
            horizontal_anchor="center",
            max_width=float(plot.get("w", readable.width - 24)),
        )

    for axis_name in ("x_axis", "y_axis"):
        axis = general.get(axis_name, {})
        label = axis.get("label", {})
        if label.get("text") and _is_bbox(label.get("bbox")):
            vertical = float(label["bbox"]["h"]) > float(label["bbox"]["w"]) * 1.25
            label["bbox"] = _replace_text(
                readable,
                str(label["text"]),
                label["bbox"],
                SOURCE_AXIS_FONT_SIZE,
                horizontal_anchor="center",
                vertical=vertical,
            )

        major = axis.get("major_labels", {})
        values = major.get("values", [])
        boxes = major.get("bboxes", [])
        replacements: dict[tuple[str, float, float, float, float], dict[str, float]] = {}
        for index, (value, bbox) in enumerate(zip(values, boxes)):
            if not _is_bbox(bbox):
                continue
            key = (
                str(value), float(bbox["x"]), float(bbox["y"]),
                float(bbox["w"]), float(bbox["h"]),
            )
            if key not in replacements:
                vertical = float(bbox["h"]) > float(bbox["w"]) * 1.25
                anchor = "right" if axis_name == "y_axis" and not vertical else "center"
                max_width = None
                if axis_name == "y_axis" and plot and not vertical:
                    max_width = float(plot["x"]) - 10
                replacements[key] = _replace_text(
                    readable,
                    str(value),
                    bbox,
                    SOURCE_TICK_FONT_SIZE,
                    horizontal_anchor=anchor,
                    vertical_anchor="top" if axis_name == "x_axis" else "center",
                    vertical=vertical,
                    max_width=max_width,
                )
            boxes[index] = replacements[key].copy()

    return pad_even(readable), transformed


def _box(bbox: dict[str, float], pad: float = 0.0) -> tuple[float, float, float, float]:
    return (
        bbox["x"] - pad,
        bbox["y"] - pad,
        bbox["x"] + bbox["w"] + pad,
        bbox["y"] + bbox["h"] + pad,
    )


def _center(bbox: dict[str, float]) -> tuple[float, float]:
    return bbox["x"] + bbox["w"] / 2, bbox["y"] + bbox["h"] / 2


def _smooth(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _compact(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000_000:
        return f"{value / 1_000_000_000:.3g}B"
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.3g}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.3g}k"
    return f"{value:.4g}"


def _critical_boxes(annotation: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for model in annotation.get("models", []):
        boxes.extend(_box(bbox, 3) for bbox in model.get("bboxes", []))
    general = annotation.get("general_figure_info", {})
    for item in (general.get("title", {}), general.get("legend", {})):
        if item.get("bbox"):
            boxes.append(_box(item["bbox"], 3))
    for axis_name in ("x_axis", "y_axis"):
        axis = general.get(axis_name, {})
        if axis.get("label", {}).get("bbox"):
            boxes.append(_box(axis["label"]["bbox"], 3))
        boxes.extend(_box(bbox, 2) for bbox in axis.get("major_labels", {}).get("bboxes", []))
    return boxes


def _least_overlap(
    candidates: tuple[tuple[int, int, int, int], ...],
    critical: list[tuple[float, float, float, float]],
) -> tuple[int, int, int, int]:
    return min(candidates, key=lambda candidate: sum(_overlap_area(candidate, item) for item in critical))


def _overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def _formula_box(
    width: int,
    height: int,
    annotation: dict[str, Any],
    trace: ReasoningTrace,
) -> tuple[int, int, int, int]:
    lines = _formula_lines(trace.expression)
    text_width = max(FORMULA.getlength(line) for line in lines)
    card_width = min(width - 32, max(380, text_width + 48))
    card_height = 138 if len(lines) > 1 else 108
    candidates = (
        (16, 50, 16 + card_width, 50 + card_height),
        (width - card_width - 16, 50, width - 16, 50 + card_height),
        (16, height - card_height - 16, 16 + card_width, height - 16),
        (width - card_width - 16, height - card_height - 16, width - 16, height - 16),
    )
    critical = _critical_boxes(annotation)
    critical += [_box(item.bbox, 14) for item in trace.operands]
    critical += [_box(item.legend_bbox, 8) for item in trace.operands]
    return _least_overlap(candidates, critical)


def _formula_lines(expression: str) -> tuple[str, ...]:
    left, separator, answer = expression.partition(" -> ")
    if not separator:
        return (expression,)
    return (left, f"-> {answer}")


def _draw_operand(draw: ImageDraw.ImageDraw, operand: Operand, color: tuple[int, int, int, int]) -> None:
    bbox = _box(operand.bbox, 10)
    draw.rounded_rectangle(bbox, radius=10, outline=(0, 0, 0, 210), width=10)
    draw.rounded_rectangle(bbox, radius=10, outline=color, width=6)
    cx, cy = _center(operand.bbox)
    radius = 15
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=color, width=5)
    label = _compact(operand.value)
    text_box = draw.textbbox((0, 0), label, font=SMALL)
    label_width = text_box[2] - text_box[0] + 24
    label_height = text_box[3] - text_box[1] + 16
    x = min(max(4, cx + 18), draw._image.width - label_width - 4)
    y = min(max(52, cy - label_height - 12), draw._image.height - label_height - 4)
    draw.rounded_rectangle((x, y, x + label_width, y + label_height), radius=8, fill=INK)
    draw.text((x + 12, y + 7), label, font=SMALL, fill=WHITE)


def _draw_guides(draw: ImageDraw.ImageDraw, operand: Operand, annotation: dict[str, Any]) -> None:
    cx, cy = _center(operand.bbox)
    plot = annotation["general_figure_info"]["plot_info"]["bbox"]
    if annotation["type"] in {"hbar_categorical", "vbar_categorical"}:
        draw.line((cx, cy, cx, plot["y"] + plot["h"]), fill=(20, 207, 255, 190), width=4)
    else:
        draw.line((cx, cy, cx, plot["y"] + plot["h"]), fill=(20, 207, 255, 190), width=4)
        draw.line((plot["x"], cy, cx, cy), fill=(20, 207, 255, 190), width=4)


def render_frame(
    clean: Image.Image,
    frame_index: int,
    annotation: dict[str, Any],
    trace: ReasoningTrace,
) -> Image.Image:
    if frame_index < FPS:
        return clean.copy()
    overlay = Image.new("RGBA", clean.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    colors = (GOLD, GREEN, CYAN, (255, 119, 210, 255))
    model_order = list(dict.fromkeys(operand.model for operand in trace.operands))
    model_colors = {
        model: colors[index % len(colors)] for index, model in enumerate(model_order)
    }
    previous_by_model: dict[str, Operand] = {}
    for index, operand in enumerate(trace.operands):
        color = model_colors[operand.model]
        legend = _box(operand.legend_bbox, 5)
        pulse = 4 + int(2 * (1 + math.sin(frame_index * 0.45)))
        if operand.model not in previous_by_model:
            draw.rounded_rectangle(legend, radius=7, outline=color, width=pulse)
        travel_start = 22 + index * max(4, 22 // max(len(trace.operands), 1))
        travel_end = min(58, travel_start + 14)
        if operand.category_bbox and frame_index >= travel_start:
            draw.rounded_rectangle(_box(operand.category_bbox, 6), radius=7, outline=color, width=4)
        progress = _smooth((frame_index - travel_start) / max(1, travel_end - travel_start))
        if progress > 0:
            previous = previous_by_model.get(operand.model)
            x0, y0 = _center(previous.bbox if previous is not None else operand.legend_bbox)
            x1, y1 = _center(operand.bbox)
            x = x0 + (x1 - x0) * progress
            y = y0 + (y1 - y0) * progress
            draw.line((x0, y0, x, y), fill=color, width=5)
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline=(0, 0, 0, 220), width=3)
        if frame_index >= travel_end:
            _draw_operand(draw, operand, color)
            if frame_index >= 60:
                _draw_guides(draw, operand, annotation)
        previous_by_model[operand.model] = operand

    if frame_index >= 78:
        card = _formula_box(clean.width, clean.height, annotation, trace)
        draw.rounded_rectangle(card, radius=16, fill=(7, 14, 26, 238), outline=CYAN, width=4)
        draw.text((card[0] + 20, card[1] + 12), "Answer", font=SMALL, fill=CYAN)
        for line_index, line in enumerate(_formula_lines(trace.expression)):
            draw.text(
                (card[0] + 20, card[1] + 50 + line_index * 40),
                line,
                font=FORMULA,
                fill=WHITE,
            )
    return Image.alpha_composite(clean.convert("RGBA"), overlay).convert("RGB")


def target_frames(
    clean: Image.Image, annotation: dict[str, Any], trace: ReasoningTrace
) -> Iterator[Image.Image]:
    for frame_index in range(FRAME_COUNT):
        yield render_frame(clean, frame_index, annotation, trace)


def repeated_frames(clean: Image.Image) -> Iterator[Image.Image]:
    for _ in range(FRAME_COUNT):
        yield clean


def encode_video(frames: Iterable[Image.Image], size: tuple[int, int], output: Path) -> None:
    import imageio_ffmpeg

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
        "-framerate", str(FPS), "-i", "-", "-frames:v", str(FRAME_COUNT), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "1", "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT),
        "-sc_threshold", "0", "-movflags", "+faststart", "-video_track_timescale", "90000",
        "-map_metadata", "-1", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    count = 0
    try:
        for frame in frames:
            if frame.size != size:
                raise ValueError("renderer emitted a frame with unexpected geometry")
            process.stdin.write(frame.convert("RGB").tobytes())
            count += 1
        process.stdin.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if count != FRAME_COUNT or return_code != 0:
        raise ValueError(f"video encoding failed: frames={count} exit={return_code}")
