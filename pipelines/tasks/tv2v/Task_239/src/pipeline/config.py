"""Task-wide constants for Task 239."""

from __future__ import annotations

TASK_ID = "Task_239"
TASK_NAME = "document_layout_role_visualization"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}

PIPELINE_NAME = "task239-doclaynet-layout-role-visualization"
PIPELINE_VERSION = "0.3.0"

DATASET_NAME = "DocLayNet core 1.0.0"
DATASET_VERSION = "1.0.0"
UPSTREAM_CORE_URL = (
    "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/"
    "dax-doclaynet/1.0.0/DocLayNet_core.zip"
)
UPSTREAM_CORE_ETAG = "52242220284e12538949c5b06eb2777c-448"
UPSTREAM_CORE_BYTES = 30_012_083_650

WIDTH = 1024
HEIGHT = 1024
FPS = 12
BASE_HOLD_FRAMES = 12
ROLE_HOLD_FRAMES = 12
FINAL_HOLD_FRAMES = 24

CATEGORY_BY_ID = {
    1: "Caption",
    2: "Footnote",
    3: "Formula",
    4: "List-item",
    5: "Page-footer",
    6: "Page-header",
    7: "Picture",
    8: "Section-header",
    9: "Table",
    10: "Text",
    11: "Title",
}

# This is a semantic reveal order only. It is never represented as document
# reading order, and bbox order within a role is irrelevant to the Target.
ROLE_ORDER = (
    "Picture",
    "Table",
    "Formula",
    "Title",
    "Section-header",
    "List-item",
    "Text",
    "Caption",
    "Footnote",
    "Page-header",
    "Page-footer",
)

# OpenCV BGR colors, fixed at task level.
ROLE_COLORS = {
    "Caption": (0, 165, 255),
    "Footnote": (180, 80, 220),
    "Formula": (220, 0, 180),
    "List-item": (0, 210, 255),
    "Page-footer": (255, 220, 0),
    "Page-header": (255, 100, 20),
    "Picture": (60, 190, 60),
    "Section-header": (40, 80, 240),
    "Table": (180, 170, 20),
    "Text": (220, 90, 90),
    "Title": (20, 20, 230),
}

# Human-readable RGB names and exact hex values used by the per-sample Prompt.
# ROLE_COLORS stays in OpenCV BGR order for rendering.
ROLE_COLOR_DESCRIPTIONS = {
    "Caption": "orange (#FFA500)",
    "Footnote": "magenta (#DC50B4)",
    "Formula": "violet (#B400DC)",
    "List-item": "gold (#FFD200)",
    "Page-footer": "cyan (#00DCFF)",
    "Page-header": "blue (#1464FF)",
    "Picture": "green (#3CBE3C)",
    "Section-header": "red-orange (#F05028)",
    "Table": "teal (#14AAB4)",
    "Text": "blue-violet (#5A5ADC)",
    "Title": "red (#E61414)",
}
