"""Deterministic native-frame VidOR scene-graph rendering and media I/O."""

from __future__ import annotations

import colorsys
import math
import re
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from .config import (
    MAX_CONCURRENT_RELATIONS,
    OVERLAY_MASK_GUARD_PIXELS,
    RELATION_TEXT_SCALE_RATIO,
    TEXT_SCALE_MULTIPLIER,
    VIDEO_CODEC,
    VIDEO_COLOR_RANGE,
    VIDEO_COLOR_SPACE,
    VIDEO_CRF,
    VIDEO_PIXEL_FORMAT,
)
from .source import Annotation, Relation, TrajectoryBox


@dataclass(frozen=True)
class RenderedFrame:
    target: np.ndarray
    guarded_mask: np.ndarray
    active_relation_keys: tuple[tuple[int, int, str, int, int], ...]
    rendered_tids: tuple[int, ...]


@dataclass(frozen=True)
class EncodingFacts:
    codec: str
    pixel_format: str
    width: int
    height: int
    fps: float
    has_audio: bool
    color_space: str | None
    color_range: str | None


def fps_fraction(fps: float) -> Fraction:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be finite and positive")
    return Fraction(str(fps)).limit_denominator(1_000_000)


def color_for_tid(tid: int) -> tuple[int, int, int]:
    """Return a bright, deterministic RGB identity color for one non-negative tid."""
    if tid < 0:
        raise ValueError("tid must be non-negative")
    hue = (tid * 0.6180339887498949 + 0.07) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 1.0)
    return (int(round(red * 255)), int(round(green * 255)), int(round(blue * 255)))


def _line_parameters(width: int, height: int) -> tuple[int, float, int, int]:
    minimum = min(width, height)
    line = max(1, min(4, int(round(minimum / 240))))
    legacy_font_scale = max(0.35, min(0.65, minimum / 600.0))
    font_scale = legacy_font_scale * TEXT_SCALE_MULTIPLIER
    legacy_text_thickness = 1 if minimum < 600 else 2
    text_thickness = max(
        1,
        int(round(legacy_text_thickness * TEXT_SCALE_MULTIPLIER)),
    )
    padding = max(2, int(round((line + 1) * TEXT_SCALE_MULTIPLIER)))
    return line, font_scale, text_thickness, padding


def _relation_label_text(relation: Relation) -> str:
    """Encode direction without an arrow: subject ID, predicate, then object ID."""
    return f"{relation.subject_tid}:{relation.predicate}:{relation.object_tid}"


@lru_cache(maxsize=16_384)
def _text_metrics(
    text: str,
    font_scale: float,
    text_thickness: int,
) -> tuple[tuple[int, int], int]:
    return cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_thickness,
    )


def _label_rectangle(
    text: str,
    anchor: tuple[int, int],
    width: int,
    height: int,
    font_scale: float,
    text_thickness: int,
    padding: int,
    *,
    centered: bool,
) -> tuple[int, int, int, int, tuple[int, int]]:
    (text_width, text_height), baseline = _text_metrics(
        text,
        font_scale,
        text_thickness,
    )
    box_width = text_width + padding * 2
    box_height = text_height + baseline + padding * 2
    left = anchor[0] - box_width // 2 if centered else anchor[0]
    top = anchor[1] - box_height // 2 if centered else anchor[1]
    left = max(0, min(max(0, width - box_width), left))
    top = max(0, min(max(0, height - box_height), top))
    right = min(width - 1, left + box_width - 1)
    bottom = min(height - 1, top + box_height - 1)
    origin = (left + padding, top + padding + text_height)
    return left, top, right, bottom, origin


def _draw_label(
    frame: np.ndarray,
    text: str,
    anchor: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float,
    text_thickness: int,
    padding: int,
    *,
    centered: bool,
) -> None:
    height, width = frame.shape[:2]
    left, top, right, bottom, origin = _label_rectangle(
        text,
        anchor,
        width,
        height,
        font_scale,
        text_thickness,
        padding,
        centered=centered,
    )
    cv2.rectangle(frame, (left, top), (right, bottom), (8, 10, 15), thickness=-1)
    cv2.rectangle(frame, (left, top), (right, bottom), color, thickness=1)
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        text_thickness,
        lineType=cv2.LINE_AA,
    )


def _label_size(
    text: str,
    font_scale: float,
    text_thickness: int,
    padding: int,
) -> tuple[int, int]:
    (text_width, text_height), baseline = _text_metrics(
        text,
        font_scale,
        text_thickness,
    )
    return (
        text_width + padding * 2,
        text_height + baseline + padding * 2,
    )


def _rectangles_intersect(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    *,
    gap: int = 0,
) -> bool:
    return not (
        first[2] + gap < second[0]
        or second[2] + gap < first[0]
        or first[3] + gap < second[1]
        or second[3] + gap < first[1]
    )


@dataclass(frozen=True)
class _PlacedLabel:
    text: str
    anchor: tuple[int, int]
    centered: bool
    color: tuple[int, int, int]
    rectangle: tuple[int, int, int, int]


class LabelLayoutError(ValueError):
    """The frozen labels cannot fit the native canvas without overlap."""


class _LabelPlacer:
    """Deterministically place labels without rectangle overlap."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.rectangles: list[tuple[int, int, int, int]] = []
        self.fallback_x = 0
        self.fallback_y = 0
        self.fallback_row_height = 0

    def _free(self, rectangle: tuple[int, int, int, int]) -> bool:
        return not any(
            _rectangles_intersect(rectangle, occupied, gap=1)
            for occupied in self.rectangles
        )

    def _reserve(self, rectangle: tuple[int, int, int, int]) -> None:
        if not self._free(rectangle):
            raise ValueError("Label placement attempted an overlapping rectangle")
        self.rectangles.append(rectangle)

    def _shelf_position(self, box_width: int, box_height: int) -> tuple[int, int]:
        if box_width > self.width or box_height > self.height:
            raise LabelLayoutError("Label cannot fit inside the native video frame")
        x = self.fallback_x
        y = self.fallback_y
        row_height = self.fallback_row_height
        while y + box_height <= self.height:
            if x + box_width > self.width:
                y += max(row_height, box_height) + 2
                x = 0
                row_height = 0
                continue
            candidate = (x, y, x + box_width - 1, y + box_height - 1)
            collisions = [
                occupied
                for occupied in self.rectangles
                if _rectangles_intersect(candidate, occupied, gap=1)
            ]
            if not collisions:
                self.fallback_x = x + box_width + 2
                self.fallback_y = y
                self.fallback_row_height = max(row_height, box_height)
                return x, y
            x = max(item[2] for item in collisions) + 2
        raise LabelLayoutError(
            "Native frame cannot hold all active non-overlapping labels"
        )

    def place(
        self,
        *,
        text: str,
        color: tuple[int, int, int],
        candidates: tuple[tuple[tuple[int, int], bool], ...],
        font_scale: float,
        text_thickness: int,
        padding: int,
        local_first: bool,
    ) -> _PlacedLabel:
        if local_first:
            for anchor, centered in candidates:
                left, top, right, bottom, _ = _label_rectangle(
                    text,
                    anchor,
                    self.width,
                    self.height,
                    font_scale,
                    text_thickness,
                    padding,
                    centered=centered,
                )
                rectangle = (left, top, right, bottom)
                if self._free(rectangle):
                    self._reserve(rectangle)
                    return _PlacedLabel(
                        text=text,
                        anchor=anchor,
                        centered=centered,
                        color=color,
                        rectangle=rectangle,
                    )
        box_width, box_height = _label_size(
            text,
            font_scale,
            text_thickness,
            padding,
        )
        anchor = self._shelf_position(box_width, box_height)
        left, top, right, bottom, _ = _label_rectangle(
            text,
            anchor,
            self.width,
            self.height,
            font_scale,
            text_thickness,
            padding,
            centered=False,
        )
        rectangle = (left, top, right, bottom)
        self._reserve(rectangle)
        return _PlacedLabel(
            text=text,
            anchor=anchor,
            centered=False,
            color=color,
            rectangle=rectangle,
        )


class FrameRenderer:
    """Sequential renderer that enforces VidOR's [begin_fid,end_fid) semantics."""

    def __init__(self, annotation: Annotation):
        self.annotation = annotation
        self.next_fid = 0
        self.active: dict[tuple[int, int, str, int, int], Relation] = {}
        self.starts: dict[int, list[Relation]] = {}
        self.ends: dict[int, list[Relation]] = {}
        for relation in annotation.relations:
            self.starts.setdefault(relation.begin_fid, []).append(relation)
            self.ends.setdefault(relation.end_fid, []).append(relation)
        self.category_by_tid = {
            item.tid: item.category for item in annotation.objects
        }
        line, object_font, text_thickness, padding = _line_parameters(
            annotation.width,
            annotation.height,
        )
        self.line_thickness = line
        self.object_font_scale = object_font
        self.object_text_thickness = text_thickness
        self.object_padding = padding
        event_fids = sorted(set(self.starts) | set(self.ends))
        active_for_layout: dict[tuple[int, int, str, int, int], Relation] = {}
        maximum_concurrency = 0
        for event_fid in event_fids:
            for relation in self.ends.get(event_fid, []):
                active_for_layout.pop(relation.key, None)
            for relation in self.starts.get(event_fid, []):
                active_for_layout[relation.key] = relation
            maximum_concurrency = max(maximum_concurrency, len(active_for_layout))
        self.maximum_concurrent_relations = maximum_concurrency
        if maximum_concurrency != annotation.maximum_concurrent_relations:
            raise ValueError("Relation concurrency sweep differs from parsed annotation")
        if maximum_concurrency > MAX_CONCURRENT_RELATIONS:
            raise ValueError("Annotation exceeds the frozen legibility admission limit")
        self.relation_padding = max(1, padding - 1)
        self.relation_font_scale = object_font * RELATION_TEXT_SCALE_RATIO
        self.relation_text_thickness = text_thickness

    def _begin_frame(
        self,
        fid: int,
    ) -> tuple[
        dict[int, TrajectoryBox],
        tuple[Relation, ...],
    ]:
        if fid != self.next_fid:
            raise ValueError(f"Renderer requires sequential frame {self.next_fid}; got {fid}")
        for relation in self.ends.get(fid, []):
            if self.active.pop(relation.key, None) is None:
                raise ValueError("Relation ended without being active")
        for relation in self.starts.get(fid, []):
            if relation.key in self.active:
                raise ValueError("Relation began while already active")
            self.active[relation.key] = relation
        boxes = {
            box.tid: box for box in self.annotation.trajectories[fid]
        }
        active = tuple(sorted(self.active.values(), key=lambda item: item.key))
        for relation in active:
            if relation.subject_tid not in boxes or relation.object_tid not in boxes:
                raise ValueError("Active relation is missing a subject/object trajectory box")
        return boxes, active

    def _place_frame_labels(
        self,
        boxes: dict[int, TrajectoryBox],
        active: tuple[Relation, ...],
    ) -> tuple[list[_PlacedLabel], list[_PlacedLabel]]:
        placer = _LabelPlacer(self.annotation.width, self.annotation.height)
        placed_relations = [
            placer.place(
                text=_relation_label_text(relation),
                color=color_for_tid(relation.subject_tid),
                candidates=(),
                font_scale=self.relation_font_scale,
                text_thickness=self.relation_text_thickness,
                padding=self.relation_padding,
                local_first=False,
            )
            for relation in active
        ]
        object_labels: list[_PlacedLabel] = []
        for tid in sorted(boxes):
            box = boxes[tid]
            color = color_for_tid(tid)
            label = f"{self.category_by_tid[tid]} #{tid}"
            label_width, label_height = _label_size(
                label,
                self.object_font_scale,
                self.object_text_thickness,
                self.object_padding,
            )
            center_x = int(round((box.xmin + box.xmax - 1) / 2.0))
            center_y = int(round((box.ymin + box.ymax - 1) / 2.0))
            candidates = (
                ((center_x, box.ymin - label_height // 2 - 2), True),
                ((center_x, box.ymax + label_height // 2 + 2), True),
                ((box.xmin - label_width // 2 - 2, center_y), True),
                ((box.xmax + label_width // 2 + 2, center_y), True),
                ((box.xmin, box.ymin - label_height - 1), False),
                ((box.xmin, box.ymax + 1), False),
            )
            object_labels.append(
                placer.place(
                    text=label,
                    color=color,
                    candidates=candidates,
                    font_scale=self.object_font_scale,
                    text_thickness=self.object_text_thickness,
                    padding=self.object_padding,
                    local_first=True,
                )
            )
        return placed_relations, object_labels

    def validate_label_layout(self) -> None:
        """Run the exact per-frame label placer without decoding or drawing media."""
        for fid in range(self.annotation.frame_count):
            boxes, active = self._begin_frame(fid)
            self._place_frame_labels(boxes, active)
            self.next_fid += 1
        self.finish()

    def render(self, frame: np.ndarray, fid: int) -> RenderedFrame:
        expected_shape = (self.annotation.height, self.annotation.width, 3)
        if frame.dtype != np.uint8 or frame.shape != expected_shape:
            raise ValueError(f"Source frame shape/dtype differs: {frame.shape}")
        boxes, active = self._begin_frame(fid)
        target = frame.copy()

        for tid in sorted(boxes):
            box = boxes[tid]
            color = color_for_tid(tid)
            top_left = (box.xmin, box.ymin)
            bottom_right = (box.xmax - 1, box.ymax - 1)
            cv2.rectangle(
                target,
                top_left,
                bottom_right,
                (0, 0, 0),
                self.line_thickness + 2,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                target,
                top_left,
                bottom_right,
                color,
                self.line_thickness,
                cv2.LINE_AA,
            )

        placed_relations, object_labels = self._place_frame_labels(boxes, active)

        for placed in placed_relations:
            _draw_label(
                target,
                placed.text,
                placed.anchor,
                placed.color,
                self.relation_font_scale,
                self.relation_text_thickness,
                self.relation_padding,
                centered=placed.centered,
            )
        for placed in object_labels:
            _draw_label(
                target,
                placed.text,
                placed.anchor,
                placed.color,
                self.object_font_scale,
                self.object_text_thickness,
                self.object_padding,
                centered=placed.centered,
            )

        changed = np.any(target != frame, axis=2).astype(np.uint8)
        if OVERLAY_MASK_GUARD_PIXELS:
            diameter = OVERLAY_MASK_GUARD_PIXELS * 2 + 1
            changed = cv2.dilate(
                changed,
                np.ones((diameter, diameter), dtype=np.uint8),
                iterations=1,
            )
        self.next_fid += 1
        return RenderedFrame(
            target=target,
            guarded_mask=changed.astype(bool),
            active_relation_keys=tuple(item.key for item in active),
            rendered_tids=tuple(sorted(boxes)),
        )

    def finish(self) -> None:
        if self.next_fid != self.annotation.frame_count:
            raise ValueError("Renderer did not consume every VidOR frame")
        for relation in self.ends.get(self.annotation.frame_count, []):
            self.active.pop(relation.key, None)
        if self.active:
            raise ValueError("Renderer retained a relation after frame_count")


def first_label_layout_failure(annotation: Annotation) -> tuple[int, str] | None:
    """Return the first exact native-frame placement failure, if one exists."""
    renderer = FrameRenderer(annotation)
    try:
        renderer.validate_label_layout()
    except LabelLayoutError as error:
        return renderer.next_fid, str(error)
    return None


class RGBFrameDecoder:
    def __init__(self, path: Path, *, width: int, height: int, expected_frames: int):
        self.path = path
        self.width = width
        self.height = height
        self.expected_frames = expected_frames

    def __iter__(self) -> Iterator[np.ndarray]:
        process = subprocess.Popen(
            [
                get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-noautorotate",
                "-i",
                str(self.path),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-vsync",
                "0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("FFmpeg decoder pipes are unavailable")
        frame_bytes = self.width * self.height * 3
        count = 0
        try:
            while True:
                payload = process.stdout.read(frame_bytes)
                if not payload:
                    break
                while len(payload) < frame_bytes:
                    block = process.stdout.read(frame_bytes - len(payload))
                    if not block:
                        raise RuntimeError("FFmpeg returned a partial RGB frame")
                    payload += block
                count += 1
                yield np.frombuffer(payload, dtype=np.uint8).reshape(
                    self.height,
                    self.width,
                    3,
                ).copy()
            process.stdout.close()
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            code = process.wait()
            process.stderr.close()
            if code != 0:
                raise RuntimeError(f"FFmpeg decode failed: {stderr[-2000:]}")
            if count != self.expected_frames:
                raise ValueError(
                    f"Decoded {count} frames; annotation declares {self.expected_frames}"
                )
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()
            if process.stderr is not None and not process.stderr.closed:
                process.stderr.close()


class LosslessVideoWriter:
    def __init__(self, path: Path, *, width: int, height: int, fps: float):
        self.path = path
        self.width = width
        self.height = height
        self.frames = 0
        rate = fps_fraction(fps)
        gop = max(1, int(round(float(rate) * 2)))
        self.process = subprocess.Popen(
            [
                get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                f"{rate.numerator}/{rate.denominator}",
                "-i",
                "-",
                "-map_metadata",
                "-1",
                "-an",
                "-vf",
                (
                    "scale=in_range=full:out_range=tv:out_color_matrix=bt709:"
                    "flags=accurate_rnd+full_chroma_int,format=yuv444p"
                ),
                "-c:v",
                VIDEO_CODEC,
                "-preset",
                "medium",
                "-crf",
                str(VIDEO_CRF),
                "-pix_fmt",
                VIDEO_PIXEL_FORMAT,
                "-color_range",
                VIDEO_COLOR_RANGE,
                "-colorspace",
                VIDEO_COLOR_SPACE,
                "-color_primaries",
                VIDEO_COLOR_SPACE,
                "-color_trc",
                VIDEO_COLOR_SPACE,
                "-threads",
                "1",
                "-x264-params",
                (
                    f"keyint={gop}:min-keyint={gop}:scenecut=0:"
                    "colorprim=bt709:transfer=bt709:colormatrix=bt709"
                ),
                "-movflags",
                "+faststart",
                "-video_track_timescale",
                "90000",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
            raise ValueError("Video writer frame shape/dtype mismatch")
        if self.process.stdin is None:
            raise RuntimeError("Video writer stdin is unavailable")
        self.process.stdin.write(frame.tobytes(order="C"))
        self.frames += 1

    def finish(self, expected_frames: int) -> None:
        if self.process.stdin is None or self.process.stderr is None:
            raise RuntimeError("Video writer pipes are unavailable")
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        code = self.process.wait()
        self.process.stderr.close()
        if code != 0:
            raise RuntimeError(f"FFmpeg encode failed: {stderr[-2000:]}")
        if self.frames != expected_frames or not self.path.is_file():
            raise RuntimeError(
                f"Video writer produced {self.frames} frames; expected {expected_frames}"
            )

    def terminate(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.stderr is not None and not self.process.stderr.closed:
            self.process.stderr.close()


def probe_encoding(path: Path) -> EncodingFacts:
    result = subprocess.run(
        [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            "0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    description = result.stderr.split("Stream mapping:", 1)[0]
    video_lines = [line for line in description.splitlines() if "Video:" in line]
    if len(video_lines) != 1:
        raise ValueError(f"Expected exactly one video stream: {path}")
    line = video_lines[0]
    codec = re.search(r"Video:\s*([^\s,(]+)", line)
    # Publisher videos are heterogeneous: profile-bearing codecs render as
    # ``h264 (High), yuv420p(...)`` while older profileless streams render as
    # ``vp6f, yuv420p, ...``. Anchor the pixel format after the complete codec
    # field instead of requiring a closing profile parenthesis.
    pixel_format = re.search(
        r"Video:\s*[^,]+,\s*([^\s,(]+)(?:\([^)]*\))?(?:,|\s)",
        line,
    )
    geometry = re.search(r"(?<![0-9])(\d{2,5})x(\d{2,5})(?![0-9])", line)
    frame_rate = re.search(r"([0-9]+(?:\.[0-9]+)?)\s+fps", line)
    if codec is None or pixel_format is None or geometry is None or frame_rate is None:
        raise ValueError(f"Could not parse encoded media facts: {line}")
    color_space = VIDEO_COLOR_SPACE if "bt709" in line else None
    color_range = VIDEO_COLOR_RANGE if "tv" in line else None
    return EncodingFacts(
        codec=codec.group(1),
        pixel_format=pixel_format.group(1),
        width=int(geometry.group(1)),
        height=int(geometry.group(2)),
        fps=float(frame_rate.group(1)),
        has_audio="Audio:" in description,
        color_space=color_space,
        color_range=color_range,
    )


def paired_decoded_frames(
    input_path: Path,
    target_path: Path,
    *,
    width: int,
    height: int,
    expected_frames: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    sentinel = object()
    input_frames = RGBFrameDecoder(
        input_path,
        width=width,
        height=height,
        expected_frames=expected_frames,
    )
    target_frames = RGBFrameDecoder(
        target_path,
        width=width,
        height=height,
        expected_frames=expected_frames,
    )
    for pair in zip_longest(input_frames, target_frames, fillvalue=sentinel):
        if pair[0] is sentinel or pair[1] is sentinel:
            raise ValueError("Input and Target decoded frame counts differ")
        yield pair  # type: ignore[misc]
