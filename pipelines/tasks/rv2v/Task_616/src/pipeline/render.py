"""Render same-size answer-free Reference and precise synchronized Target videos."""

from __future__ import annotations

import cv2
import numpy as np

from .cardiac import CardiacAnalysis
from .config import (
    EF_BANDS,
    INPUT_SIZE,
)

PANEL_LEFT = 8
PANEL_RIGHT = INPUT_SIZE - 8
PANEL_TOP = 276
PANEL_BOTTOM = INPUT_SIZE - 8
PANEL_TEXT_LEFT = 18
CURVE_LEFT = 238
CURVE_RIGHT = INPUT_SIZE - 18
CURVE_TOP = 322
CURVE_BOTTOM = INPUT_SIZE - 24


def coarse_ef_label(ef: float) -> str:
    for lower, upper, label in EF_BANDS:
        if lower <= ef < upper:
            return label
    raise ValueError(f"EF is outside supported range: {ef}")


def _put(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _begin_panel(frame: np.ndarray, title: str) -> None:
    tint = frame.copy()
    cv2.rectangle(
        tint,
        (PANEL_LEFT, PANEL_TOP),
        (PANEL_RIGHT, PANEL_BOTTOM),
        (18, 25, 36),
        -1,
    )
    cv2.addWeighted(tint, 0.88, frame, 0.12, 0.0, dst=frame)
    cv2.rectangle(
        frame,
        (PANEL_LEFT, PANEL_TOP),
        (PANEL_RIGHT, PANEL_BOTTOM),
        (61, 78, 101),
        2,
    )
    _put(
        frame,
        title,
        (PANEL_TEXT_LEFT, 304),
        scale=0.54,
        color=(164, 214, 255),
        thickness=2,
    )


def _draw_reference_fields(frame: np.ndarray) -> None:
    _begin_panel(frame, "CARDIAC CYCLE GUIDE")
    rows = (
        "PHASE: [CATEGORY]",
        "FRAME: [POSITION]",
        "FUNCTION: [BAND]",
        "EVENT: [UNSPECIFIED]",
    )
    for row, y in zip(rows, (334, 360, 386, 412)):
        _put(frame, row, (PANEL_TEXT_LEFT, y), scale=0.39, color=(222, 229, 238))
    cv2.rectangle(
        frame,
        (CURVE_LEFT, CURVE_TOP),
        (CURVE_RIGHT, CURVE_BOTTOM),
        (70, 82, 96),
        1,
    )
    _put(frame, "TREND FIELD", (CURVE_LEFT + 12, 350), scale=0.40, color=(188, 200, 214))
    _put(
        frame,
        "NOT PROVIDED",
        (CURVE_LEFT + 12, 382),
        scale=0.43,
        color=(255, 183, 94),
        thickness=2,
    )
    _put(frame, "NO VALUES", (CURVE_LEFT + 12, 412), scale=0.38, color=(188, 200, 214))


def build_input_frames(source_frames: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            cv2.resize(
                frame,
                (INPUT_SIZE, INPUT_SIZE),
                interpolation=cv2.INTER_CUBIC,
            )
            for frame in source_frames
        ]
    ).astype(np.uint8)


def build_reference_frames(source_frames: np.ndarray) -> np.ndarray:
    rendered = build_input_frames(source_frames)
    for frame in rendered:
        _draw_reference_fields(frame)
    return rendered


def _draw_curve(
    panel: np.ndarray,
    values: np.ndarray,
    frame_index: int,
    ed_frames: tuple[int, ...],
    es_frames: tuple[int, ...],
) -> None:
    left, right, top, bottom = CURVE_LEFT, CURVE_RIGHT, CURVE_TOP, CURVE_BOTTOM
    cv2.rectangle(panel, (left, top), (right, bottom), (70, 82, 96), 1)
    x = np.linspace(left + 2, right - 2, len(values))
    y = bottom - 2 - values * (bottom - top - 4)
    points = np.stack((x, y), axis=1).round().astype(np.int32)
    cv2.polylines(panel, [points], False, (82, 205, 230), 2, cv2.LINE_AA)
    for index in ed_frames:
        cv2.circle(panel, tuple(points[index]), 3, (88, 232, 144), -1, cv2.LINE_AA)
    for index in es_frames:
        cv2.circle(panel, tuple(points[index]), 3, (255, 112, 112), -1, cv2.LINE_AA)
    cv2.circle(panel, tuple(points[frame_index]), 6, (255, 224, 92), -1, cv2.LINE_AA)
    _put(panel, "LV VOLUME PROXY", (left + 5, top - 8), scale=0.36, color=(188, 200, 214))


def build_target_frames(
    source_frames: np.ndarray,
    masks: np.ndarray,
    analysis: CardiacAnalysis,
    ef: float,
) -> np.ndarray:
    if len(source_frames) != len(masks) or len(source_frames) != len(analysis.phases):
        raise ValueError("source, masks, and cardiac analysis length differ")
    rendered: list[np.ndarray] = []
    scale_x = INPUT_SIZE / source_frames.shape[2]
    scale_y = INPUT_SIZE / source_frames.shape[1]
    ef_text = f"{ef:.0f}%" if float(ef).is_integer() else f"{ef:.1f}%"
    for index, (source, mask, phase) in enumerate(zip(source_frames, masks, analysis.phases)):
        echo = cv2.resize(source, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        scaled = [
            np.rint(contour * np.array([scale_x, scale_y])).astype(np.int32)
            for contour in contours
        ]
        cv2.drawContours(echo, scaled, -1, (64, 236, 255), 2, cv2.LINE_AA)
        if index in analysis.ed_frames:
            _put(echo, "ED", (18, 42), scale=0.9, color=(88, 232, 144), thickness=2)
        elif index in analysis.es_frames:
            _put(echo, "ES", (18, 42), scale=0.9, color=(255, 112, 112), thickness=2)

        _begin_panel(echo, "CARDIAC CYCLE")
        _put(
            echo,
            f"PHASE: {phase.upper()}",
            (PANEL_TEXT_LEFT, 334),
            scale=0.39,
            color=(245, 247, 250),
            thickness=2,
        )
        _put(
            echo,
            f"FRAME: {index + 1:03d}/{len(source_frames):03d}",
            (PANEL_TEXT_LEFT, 360),
            scale=0.39,
            color=(188, 200, 214),
        )
        _put(
            echo,
            f"LVEF: {ef_text}",
            (PANEL_TEXT_LEFT, 386),
            scale=0.39,
            color=(255, 213, 96),
            thickness=2,
        )
        if index in analysis.ed_frames:
            marker = "ED"
        elif index in analysis.es_frames:
            marker = "ES"
        else:
            marker = "BETWEEN"
        _put(
            echo,
            f"EVENT: {marker}",
            (PANEL_TEXT_LEFT, 412),
            scale=0.39,
            color=(188, 200, 214),
        )
        _draw_curve(
            echo,
            analysis.normalized_volume,
            index,
            analysis.ed_frames,
            analysis.es_frames,
        )
        rendered.append(echo)
    return np.stack(rendered).astype(np.uint8)
