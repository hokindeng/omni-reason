"""Frozen Task 315 identity, source, render, and encoding constants."""

TASK_ID = "Task_315"
TASK_NAME = "egocentric_amodal_object_pose_continuity_visualization"
PIPELINE_NAME = "task315-hot3d-object-pose-continuity"
PIPELINE_VERSION = "0.2.2"

PROMPT = (
    "Preserve the input video's original RGB scene, viewpoint, timing, and geometry. For every "
    "modeled object, overlay its projected 3D mesh in a stable object-specific color: show the "
    "complete amodal mesh as a thin, lower-opacity dashed wireframe and the currently visible "
    "modal portion as a thicker, higher-opacity solid wireframe. Attach fixed-scale metric 6-DoF "
    "pose axes to each object, with X in red, Y in green, and Z in blue. Keep each object's identity, "
    "color, mesh, and axes temporally consistent through occlusion, disappearance, and reappearance. "
    "Apply overlays only to modeled objects; do not annotate hands or other scene content. Output "
    "only the overlaid video without labels, legends, captions, identifiers, or any other added text."
)

DATASET_NAME = "HOT3D-Clips"
DATASET_REVISION = "30fe9674782f32e1e5edba98476b6ff4300132c5"
TOOLKIT_COMMIT = "146b34afef8c1a32adeef7e981c070109f225c87"
CLIP_DEFINITIONS_SHA256 = "b9b50b30934c548e55a0400ef076eeb25f937b574fe2b205c5dcaccb4e4ab610"
CLIP_SPLITS_SHA256 = "54067720be3645aff6e9d79dcba2bd8d1c6d3f91e1dfba2cfae42da9ec5f497c"
TRAIN_ARIA_CLIP_COUNT = 1516
TRAIN_ARIA_SEQUENCE_COUNT = 124
TRAIN_ARIA_PARTICIPANT_COUNT = 9
OBJECT_MODEL_COUNT = 33

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_315_egocentric_amodal_object_pose_continuity_visualization_data-pipeline/"
)
RGB_STREAM = "214-1"
SOURCE_FRAME_COUNT = 150
OUTPUT_FRAME_COUNT = 81
OUTPUT_FRAME_WINDOWS = (
    ("front", 0, OUTPUT_FRAME_COUNT),
    ("back", SOURCE_FRAME_COUNT - OUTPUT_FRAME_COUNT, SOURCE_FRAME_COUNT),
)
FPS = 30.0
IMAGE_WIDTH = 1408
IMAGE_HEIGHT = 1408

AXIS_LENGTH_METERS = 0.06
MAX_MESH_EDGES = 384
AMODAL_ALPHA = 0.48
MODAL_ALPHA = 0.88
AMODAL_LINE_WIDTH = 1
MODAL_LINE_WIDTH = 2

# Independent decoded-video audit thresholds. Geometry support keeps the
# original sensitive threshold, while the outside-support guard uses the
# separately calibrated bound for two independently encoded H.264 streams.
GEOMETRY_CHANGE_THRESHOLD = 12
OUTSIDE_CHANGE_THRESHOLD = 20

# Okabe-Ito colors, expressed as RGB. Identity assignment is stable per clip.
OBJECT_PALETTE_RGB = [
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
]
