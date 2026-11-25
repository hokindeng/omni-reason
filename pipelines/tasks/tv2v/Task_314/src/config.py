"""Frozen TV2V identities and rendering semantics for Task 314."""

from __future__ import annotations


TASK_ID = "Task_314"
TASK_NAME = "multi_object_bin_custody_and_occupancy_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"

DATASET = "MimicGen PickPlace_D0"
DATASET_REVISION = "33016f8a62c02334f929f2913af8fdd2a8a129e1"
SOURCE_PATH = "core/pick_place_d0.hdf5"
RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_314_multi_object_bin_custody_and_occupancy_visualization_data-pipeline/"
    "core/pick_place_d0.hdf5"
)
SOURCE_BYTES = 9_604_622_287
SOURCE_SHA256 = "8728b9d8f8a56a95fef88716be5eae593e638fb2f1322ce575f9712443a70c2c"

WINDOW_FRAMES = 81
FPS = 20.0
WIDTH = 512
HEIGHT = 512
FORMAL_VALIDATION_COUNT = 8

OBJECT_NAMES = ("milk", "cereal", "bread", "can")
IDENTITY_COLORS = {
    "milk": (232, 62, 140),
    "cereal": (46, 204, 113),
    "bread": (77, 124, 254),
    "can": (255, 107, 53),
}
HELD_CYAN_RGB = (0, 229, 255)
CORRECT_BIN_GOLD_RGB = (255, 196, 0)
VISIBLE_FILL_ALPHA = 0.30

STATUS_BAND_TOP = 428
STATUS_TEXT_Y = 441
TIMELINE_LEFT = 20
TIMELINE_RIGHT = 492
TIMELINE_TOP = 482
TIMELINE_BOTTOM = 496
PHASE_LABELS = {
    "TABLE_OR_FREE": "TABLE / FREE",
    "HELD": "HELD / TRANSPORT",
    "CORRECT_BIN": "CORRECT BIN",
}
PHASE_COLORS = {
    "TABLE_OR_FREE": (124, 132, 145),
    "HELD": (34, 211, 238),
    "CORRECT_BIN": (245, 185, 54),
}

PROMPT = (
    "Visualize multi-object custody and bin occupancy throughout the input video. "
    "Overlay a stable identity-colored semi-transparent visible mask and a solid "
    "same-color contour on each object, and use a dashed same-color amodal contour "
    "only where the object is occluded. Use cyan outer and contact cues when an "
    "object is held, and a gold visible contour plus its designated bin-rim cue "
    "when it is correctly placed. Add a semi-transparent black status band along "
    "the bottom of the frame. In large clear text, display the active object and "
    "its current phase using TABLE / FREE, HELD / TRANSPORT, or CORRECT BIN. Use "
    "ACTIVE OBJECT: NONE when no object has yet become active. Directly below the "
    "text, draw a thin elapsed-phase timeline: gray represents TABLE / FREE, cyan "
    "represents HELD / TRANSPORT, and gold represents CORRECT BIN. Keep future "
    "frames dark and unfilled, and use a white marker for the current frame. "
    "Preserve the original camera, motion, timing, frame count, object identities, "
    "colors, shapes, and all scene pixels outside the annotation and status "
    "supports. Add no reference-dependent style, next-action cue, future-state "
    "cue, arrow, or side panel."
)
