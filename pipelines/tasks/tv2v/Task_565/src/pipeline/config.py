"""Frozen Task_565 configuration."""

TASK_ID = "Task_565"
TASK_NAME = "reverse_stroke_order_redrawing"
PIPELINE_NAME = "task565-quickdraw-reverse-stroke-order-redrawing"
PIPELINE_VERSION = "0.4.0-stroke-aware-81-frame-resampling"

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/Task_565_reverse_stroke_order_redrawing_data-pipeline/"
    "google-quickdraw/"
)
RAW_URI_PREFIX = f"s3://{RAW_BUCKET}/{RAW_PREFIX}"
CENSUS_KEY = (
    "raw/taxonomy/Task_565_reverse_stroke_order_redrawing_data-pipeline/"
    "_inventory/source-census-"
    "56cd23f536c8801da534a0e41f5aa6cf599a069f6ccc60a148bb6d96f29cf95e.json"
)
CENSUS_URI = f"s3://{RAW_BUCKET}/{CENSUS_KEY}"
CENSUS_VERSION_ID = "I8..3afKg4ZRiWf7XabNJMIZIw6tHxlz"
CENSUS_SHA256 = "56cd23f536c8801da534a0e41f5aa6cf599a069f6ccc60a148bb6d96f29cf95e"
EXPECTED_CANDIDATE_COUNT = 43_537_443

CANVAS_SIZE = 512
PADDING = 40
LINE_THICKNESS = 6
FPS = 12
BLANK_LEAD_FRAMES = 6
DRAWING_FRAMES = 63
FINAL_HOLD_FRAMES = 12
FRAMES_PER_SAMPLE = BLANK_LEAD_FRAMES + DRAWING_FRAMES + FINAL_HOLD_FRAMES

PROMPT = (
    "Redraw the same sketch from a blank canvas by replaying its complete strokes in "
    "reverse order. Preserve the shape and drawing direction of each stroke, reveal "
    "the strokes progressively, and end with the same completed sketch."
)
