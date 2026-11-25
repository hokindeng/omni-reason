"""Frozen Task_356 RV2V source, Reference, prompt, rendering, and media contract."""

from __future__ import annotations


TASK_ID = "Task_356"
TASK_NAME = "action_genome_dynamic_human_object_relation_visualization"
PIPELINE_VERSION = "1.2.0"

DATASET = "Action Genome v1.0 / Charades"
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_356_action_genome_dynamic_human_object_relation_visualization_data-pipeline/"
)
RAW_URI = f"s3://{RAW_BUCKET}/{RAW_PREFIX}"
RAW_MANIFEST_URI = f"{RAW_URI}_control/2026-08-27/source-manifest.json"
RAW_MANIFEST_VERSION_ID = "SeudxSqx6ndmYHbFmdqF3d8aIsLY.QFm"
RAW_MANIFEST_SHA256 = "41783481465ae344d83417d80a3a8353ff755c85c7f4518b1ea0a18c1bcda46e"
RAW_PAYLOAD_OBJECT_COUNT = 11
RAW_PAYLOAD_BYTES = 16_641_181_302
RAW_CONTROL_OBJECTS = {
    "_control/2026-08-27/source-manifest.json": {
        "size": 14_991,
        "sha256": RAW_MANIFEST_SHA256,
        "version_id": RAW_MANIFEST_VERSION_ID,
    }
}

RAW_OBJECTS = {
    "source/charades/Charades_v1_480.zip": {
        "size": 16_339_546_533,
        "sha256": "6e8325ffe5d9247dc89cdb507f552927836b24c8565b691dee22e3828a8a73c7",
        "version_id": "ZjX0JuM.SFGbFgoVxQc999mrNaYBzez7",
    },
    "source/action_genome/v1.0/frame_list.txt": {
        "size": 6_064_422,
        "sha256": "399aaedac7abe1a117185bd8d57b325dcf7d6ee2289a1fbe49d0106798676860",
        "version_id": "KhXMZfDvGtIMVOTw.Oiyz9amoDBpxe4R",
    },
    "source/action_genome/v1.0/object_bbox_and_relationship.pkl": {
        "size": 135_848_907,
        "sha256": "3a1792f2ad4d5d60547fcdc9f54262844b90a1ace9e7a4fa56d031d3d0cb7960",
        "version_id": "di3nid1ETpf2Rh8DdFAqe6syemPQtmVr",
    },
    "source/action_genome/v1.0/object_classes.txt": {
        "size": 278,
        "sha256": "5823f021e6ae332917b8bcb77f71e1714e0e69f36ebad88e2d89384fccd9d0df",
        "version_id": "m2BHhCjOaMlErTxMkIQs1XDlICEurfL1",
    },
    "source/action_genome/v1.0/person_bbox.pkl": {
        "size": 156_185_639,
        "sha256": "4d0e186a69d95a89f4f4e38853c225dd8a93b045ec05ddb2c02a065b86fc89da",
        "version_id": "TOffGeoqVeMGHw9kwAa0koC5ko76LZf8",
    },
    "source/action_genome/v1.0/relationship_classes.txt": {
        "size": 252,
        "sha256": "5fe407d438e2d7a5132451a43775eaf30c39252b0bff1530a563b671e55dfcef",
        "version_id": "WHFsjOKPnMhX4NzgVHQNm3H50zZaShYZ",
    },
}

VIDEO_ARCHIVE_RELATIVE = "source/charades/Charades_v1_480.zip"
ANNOTATION_ROOT_RELATIVE = "source/action_genome/v1.0"
EXPECTED_VIDEO_ARCHIVE_MEMBERS = 9_848
EXPECTED_ANNOTATED_FRAMES = 288_782
EXPECTED_CANDIDATES = 9_601

REFERENCE_PATH = "reference/object_tracks.json"
REFERENCE_SCHEMA = "task356-object-tracks-reference/2"
PROMPT = (
    "Using reference/object_tracks.json to ground every Oxx identifier to its declared "
    "object class, display color, and frame-local bounding boxes, and to ground the "
    "official person bounding boxes, produce a frame-aligned relationship visualization "
    "video. Keep the Input video unchanged. In Target, draw every current official "
    "person box in white and every current Oxx object box in its declared display color "
    "with an Oxx class label. Place a separate top panel above the video and list every current "
    "official attention, spatial, and contact tuple using the exact Oxx identifiers and "
    "Action Genome relation names. Use person:relation:Oxx for attention and contact, "
    "and Oxx:relation:person for spatial relations. Do not invent or carry boxes or "
    "relations between frames, rename labels, or omit declared boxes or tuples."
)

OUTPUT_FPS = 12.0
RELATION_PANEL_HEIGHT = 320
VIDEO_CODEC = "libx264"
VIDEO_PIXEL_FORMAT = "yuv420p"
VIDEO_CRF = 18
VIDEO_PRESET = "medium"

TRACKING_METHOD = "class-constrained-motion-iou-dp-v1"
MAX_TRACK_GAP = 3
MAX_NORMALIZED_CENTER_DISTANCE = 0.35

PERSON_COLOR = (245, 245, 245)
HUD_BACKGROUND = (10, 14, 20, 218)
HUD_TEXT = (245, 247, 250)
HUD_MUTED = (190, 199, 210)
TRACK_COLORS = (
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (126, 211, 33),
    (255, 105, 180),
    (64, 224, 208),
    (255, 127, 80),
    (147, 112, 219),
)

GENERATION_AUDIT_SCHEMA = "task356-rv2v-generation-audit/1"
CANDIDATE_INVENTORY_SCHEMA = "task356-action-genome-candidate-inventory/1"
