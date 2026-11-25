"""Deterministically render the answer-free Task 337 scoring rubric Reference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import REFERENCE_HEIGHT, REFERENCE_VERSION, REFERENCE_WIDTH


BACKGROUND = (24, 31, 43)
PANEL = (35, 46, 62)
TEXT = (240, 244, 248)
MUTED = (180, 192, 207)
BLUE = (235, 177, 70)
GREEN = (116, 210, 148)
ORANGE = (84, 171, 245)
RED = (95, 95, 238)


SCORE_ANCHORS = {
    2: (
        "BARELY COMPLETED / POOR",
        "Barely reaches the required end state, often only at the end.",
        "Severe inefficiency, repeated recovery, near-failure, or",
        "unstable placement. The outcome is only just sufficient to count",
        "as complete: a minimally valid successful example.",
    ),
    3: (
        "BARELY COMPLETED / POOR",
        "Clearly completes, but with major execution defects: multiple",
        "substantial corrections, prolonged hesitation, awkward or risky",
        "contact, or a poor final arrangement.",
    ),
    4: (
        "DEGRADED / ACCEPTABLE",
        "Completes with one major defect or several moderate defects:",
        "large overshoot, unnecessary regrasp, inefficient path, avoidable",
        "contact, or visibly weak control.",
    ),
    5: (
        "DEGRADED / ACCEPTABLE",
        "Completes without a major defect, but shows one moderate defect",
        "or several small corrections. Acceptable, yet noticeably less",
        "controlled or efficient than a good run.",
    ),
    6: (
        "GOOD / TRAINING-USABLE",
        "Clearly completes and is mostly controlled. Only minor corrections,",
        "brief hesitation, small unnecessary motion, or light",
        "non-consequential contact is visible.",
    ),
    7: (
        "GOOD / TRAINING-USABLE",
        "Clean and reliable completion with a stable, unambiguous final",
        "state. At most one minor non-essential inefficiency; no material",
        "defect affects the result.",
    ),
    8: (
        "EXCELLENT / EXEMPLARY",
        "Very clean, direct, controlled, and precise. Almost no unnecessary",
        "motion, hesitation, correction, or avoidable contact; the final",
        "state is clear and stable.",
    ),
    9: (
        "EXCELLENT / EXEMPLARY",
        "Exemplary near-ideal completion: economical, confident, precise,",
        "and fully controlled, with no meaningful visible defect or",
        "avoidable correction. Best-reference quality.",
    ),
}


def _text(
    canvas: np.ndarray,
    value: str,
    x: int,
    y: int,
    *,
    scale: float,
    color: tuple[int, int, int] = TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(
        canvas,
        value,
        (x, y),
        cv2.FONT_HERSHEY_DUPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def render_reference_card(destination: Path) -> None:
    canvas = np.full((REFERENCE_HEIGHT, REFERENCE_WIDTH, 3), BACKGROUND, dtype=np.uint8)
    _text(canvas, "ROBOT DEMONSTRATION COMPLETION QUALITY RUBRIC", 50, 68, scale=1.25, thickness=2)
    _text(canvas, f"REFERENCE VERSION: {REFERENCE_VERSION}", 52, 108, scale=0.58, color=MUTED)

    cv2.rectangle(canvas, (45, 135), (REFERENCE_WIDTH - 45, 335), PANEL, -1)
    _text(canvas, "STATUS GATE - DECIDE THE FINAL TASK OUTCOME FIRST", 70, 178, scale=0.78, color=BLUE, thickness=2)
    _text(canvas, "0  ROBOT FAILURE", 75, 220, scale=0.82, color=RED, thickness=2)
    _text(canvas, "Emergency stop, hard collision, controller/hardware fault, or another robot-side non-operational event. Quality N/A.", 390, 220, scale=0.58)
    _text(canvas, "1  TASK FAILURE", 75, 262, scale=0.82, color=ORANGE, thickness=2)
    _text(canvas, "Robot remains operational, but the named task's required final state is not achieved. Quality N/A.", 390, 262, scale=0.58)
    _text(canvas, "2-9  COMPLETED", 75, 304, scale=0.82, color=GREEN, thickness=2)
    _text(canvas, "Required final state is visibly achieved. Only then assign one quality score using the entire episode.", 390, 304, scale=0.58)

    left_x, right_x = 45, 975
    box_w, box_h = 900, 215
    top = 365
    for index, score in enumerate(range(2, 10)):
        column = 0 if index < 4 else 1
        row = index if index < 4 else index - 4
        x0 = left_x if column == 0 else right_x
        y0 = top + row * (box_h + 12)
        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), PANEL, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 12, y0 + box_h), GREEN if score >= 6 else ORANGE, -1)
        title, *lines = SCORE_ANCHORS[score]
        _text(canvas, str(score), x0 + 32, y0 + 64, scale=1.65, color=TEXT, thickness=3)
        _text(canvas, title, x0 + 120, y0 + 55, scale=0.85, color=BLUE, thickness=2)
        for line_index, line in enumerate(lines):
            _text(canvas, line, x0 + 34, y0 + 105 + line_index * 32, scale=0.64, color=TEXT, thickness=1)

    footer_y = 1306
    cv2.rectangle(canvas, (45, footer_y), (REFERENCE_WIDTH - 45, REFERENCE_HEIGHT - 42), PANEL, -1)
    _text(canvas, "BOUNDARY RULES", 70, footer_y + 43, scale=0.78, color=BLUE, thickness=2)
    _text(canvas, "Final state is the success gate: smooth motion cannot rescue failure; rough motion can still complete at a low score.", 340, footer_y + 38, scale=0.55)
    _text(canvas, "Rate the most serious material defect. Between adjacent scores, choose the LOWER score. Always use the full episode.", 340, footer_y + 80, scale=0.55)

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise RuntimeError(f"cannot write Reference rubric: {destination}")
