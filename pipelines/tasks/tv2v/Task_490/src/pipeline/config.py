"""Frozen configuration for Task 490."""

from __future__ import annotations


TASK_ID = "Task_490"
TASK_NAME = "industrial_procedure_keystep_timeline_overlay"
PIPELINE_NAME = "task490-industrial-procedure-keystep-timeline-overlay"
PIPELINE_VERSION = "0.2.1"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_490_industrial_procedure_keystep_timeline_overlay_data-pipeline/"
    "FraunhoferIPK_IndEgo/main"
)

PROMPT_TEMPLATE = (
    "Given this complete industrial procedure video, return the same complete "
    "video with the original scene, framing, timing, camera motion, and audio "
    "unchanged. Add only these deterministic overlays. During every annotated "
    "time interval, place the active step name at the top center as large bold "
    "white sans-serif text with a compact semi-transparent black square-corner "
    "rectangular "
    "background sized to the text; remove a leading numeric prefix such as "
    "'01_' and replace remaining underscores with spaces. During intervals "
    "with no annotated step, show no top text and no top background. At the "
    "bottom, add a 56-pixel-high horizontal timeline with 14-pixel left and "
    "right margins and a 12-pixel bottom margin. Represent each annotated "
    "interval by a solid, square-corner rectangular block whose width is "
    "proportional to its exact duration in the full video. Place the blocks "
    "inside a semi-transparent black square-corner timeline panel, with a "
    "4-pixel light-gray horizontal track behind them and a small white "
    "circular playhead at the current playback position. Use one fixed "
    "color per step name, reusing that color if the same step appears again, "
    "with this repeating palette in first-appearance order: blue #4E95FE, "
    "green #5ECF7D, orange #F7B75A, red #EC6B6B, purple #B97FF7, and teal "
    "#66C4CD. The bottom timeline contains no text, numbers, timestamps, "
    "legend, or labels; the timeline panel and colored blocks have square "
    "corners. Do not crop, trim, freeze, redraw, "
    "or otherwise alter the underlying video."
)

LABEL_MAX_SIZE = 108
LABEL_MIN_SIZE = 40
LABEL_PAD_X = 18
LABEL_PAD_Y = 10
LABEL_BOX_ALPHA = 144
LABEL_TOP_MARGIN = 8
LABEL_SIDE_MARGIN = 18
TIMELINE_HEIGHT = 56
TIMELINE_LEFT = 14
TIMELINE_RIGHT_MARGIN = 14
TIMELINE_BOTTOM_MARGIN = 12
