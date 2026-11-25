"""Canonical Task 244 constants."""

from __future__ import annotations

TASK_ID = "Task_244"
TASK_NAME = "face_manipulation_region_localization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.2"
SOURCE_DATASET = "FaceForensics++"

RAW_DIRECTORY = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
RAW_URI_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{RAW_DIRECTORY}/FaceForensics++"

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
METHOD_LABELS = {
    "Deepfakes": "Deepfakes",
    "Face2Face": "Face2Face",
    "FaceSwap": "FaceSwap",
    "NeuralTextures": "NeuralTextures",
}
SPLITS = ("train", "val", "test")
EXPECTED_SPLIT_PAIRS = {"train": 360, "val": 70, "test": 70}
EXPECTED_FULL_CANDIDATES = 4000

MASK_THRESHOLD = 128
OVERLAY_COLOR_RGB = (0, 255, 102)
OVERLAY_ALPHA = 0.35
CONTOUR_THICKNESS = 2
LABEL_MARGIN = 16
LABEL_FONT_SCALE_AT_720P = 1.1
LABEL_FONT_SCALE_MIN = 0.9
LABEL_FONT_SCALE_MAX = 1.6
LABEL_HORIZONTAL_PADDING = 16
LABEL_VERTICAL_PADDING = 14

PROMPT_TEMPLATE = (
    "Highlight every manipulated facial region with a translucent bright-green fill "
    "and outline, and label the manipulation method as {method}. Preserve all other "
    "visible content and timing."
)
