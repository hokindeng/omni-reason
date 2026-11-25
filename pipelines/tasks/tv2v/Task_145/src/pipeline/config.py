"""Frozen Task_145 configuration."""

TASK_ID = "Task_145"
TASK_NAME = "indoor_3d_object_box_visualization"
PIPELINE_NAME = "task145-arkitscenes-3dod-projection"
PIPELINE_VERSION = "1.3.0-20s-segments-explicit-color-mapping"
FPS = 5
SEGMENT_SECONDS = 20
SEGMENT_FRAME_LIMIT = FPS * SEGMENT_SECONDS
NEAR_PLANE_METERS = 0.05
LINE_THICKNESS = 3
DEPTH_ABSOLUTE_TOLERANCE_METERS = 0.15
DEPTH_RELATIVE_TOLERANCE = 0.05
MIN_VISIBLE_EDGE_RATIO = 0.10
MIN_VISIBLE_EDGE_SAMPLES = 20
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_145_indoor_3d_object_box_visualization_data-pipeline/"
)
MANIFEST_URI = RAW_PREFIX + "audit/selected_1000_manifest.json"
PROMPT_INSTRUCTION = (
    "Project the annotated indoor objects' oriented 3D bounding boxes into every RGB frame. "
    "Preserve the boxes' perspective geometry as the camera moves. Render each official "
    "annotation object with the exact stable box color assigned below for the complete segment."
)

# RGB values frozen in Gate A. Further colors are generated deterministically.
PALETTE_RGB = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
]
