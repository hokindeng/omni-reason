from __future__ import annotations

import hashlib
import json

TASK_ID = "Task_414"
TASK_NAME = "event_camera_object_6d_pose_mask_overlay_visualization"
PIPELINE_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "1.1.0"
PROMPT = "Given event-camera frames that visualize brightness changes as sparse light and dark edges, contours, and corners rather than normal RGB images, render the publisher-provided object mask, 3D bounding box, and 6D pose over each frame without any in-frame text labels or legend. Use one fixed object-identity color for each mask and its matching 3D box across all frames: object 1 amber RGB(255,194,66), object 2 cyan RGB(62,207,255), object 3 pink RGB(255,99,146), object 4 light green RGB(155,235,120), and object 5 purple RGB(198,142,255). Independently draw the 6D pose axes as +X red RGB(255,70,70), +Y green RGB(80,235,105), and +Z blue RGB(70,145,255) in the fixed camera coordinate system, with a white origin dot outlined in black."
DOI = "10.6084/m9.figshare.28106717.v1"
ARTICLE_ID = 28106717
LICENSE = "CC BY 4.0"
RAW_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{PIPELINE_NAME}/"
FRAME_COUNT = 81
FPS = 30
WIDTH = 640
HEIGHT = 360
BBOX_TOLERANCE = 0.001
POSE_DETERMINANT_MIN = 0.75
POSE_DETERMINANT_MAX = 1.25
POSE_CONDITION_MAX = 2.0

OBJECT_COLORS = ((255, 194, 66), (62, 207, 255), (255, 99, 146), (155, 235, 120), (198, 142, 255))
AXIS_COLORS = ((255, 70, 70), (80, 235, 105), (70, 145, 255))
CUBOID_EDGES = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
RENDER_SPEC = {
    "schema": "task-414-renderer/1",
    "coordinate_system": "publisher camera coordinates; MAT pose is object-to-camera [R|t]; axes are +X red, +Y green, +Z blue",
    "box_source": "publisher MAT keypointprojections only",
    "mask_alpha": 0.30,
    "mask_boundary_width": 1,
    "box_line_width": 2,
    "axis_line_width": 3,
    "axis_length": "clip(median_cuboid_edge*0.55,0.025,0.080) camera-length units",
    "pose_validity": "publisher MAT pose rendered without normalization; require finite homogeneous object-to-camera block, positive camera Z, determinant in [0.75,1.25], and condition number <=2.0",
    "clipping": "Pillow canvas clips mask/line pixels at the 640x360 render boundary; non-finite projected endpoints are omitted",
    "text_policy": "no in-frame object labels, class labels, or legend",
    "object_identity_color_policy": [
        {"object_index": 1, "name": "amber", "rgb": OBJECT_COLORS[0], "applies_to": ["mask", "3d_box"]},
        {"object_index": 2, "name": "cyan", "rgb": OBJECT_COLORS[1], "applies_to": ["mask", "3d_box"]},
        {"object_index": 3, "name": "pink", "rgb": OBJECT_COLORS[2], "applies_to": ["mask", "3d_box"]},
        {"object_index": 4, "name": "light green", "rgb": OBJECT_COLORS[3], "applies_to": ["mask", "3d_box"]},
        {"object_index": 5, "name": "purple", "rgb": OBJECT_COLORS[4], "applies_to": ["mask", "3d_box"]},
    ],
    "axis_color_policy": [
        {"axis": "+X", "name": "red", "rgb": AXIS_COLORS[0]},
        {"axis": "+Y", "name": "green", "rgb": AXIS_COLORS[1]},
        {"axis": "+Z", "name": "blue", "rgb": AXIS_COLORS[2]},
    ],
    "axis_origin": {"fill_rgb": (255, 255, 255), "outline_rgb": (0, 0, 0)},
    "geometry": "aspect-preserving scale to 640x360 and symmetric black pad",
    "fps": FPS,
    "frames": FRAME_COUNT,
    "codec": "H.264 libx264 CRF20 medium yuv420p faststart, no audio",
    "colors": {"objects_rgb": OBJECT_COLORS, "axes_rgb": AXIS_COLORS},
}
RENDERER_DIGEST = hashlib.sha256(json.dumps(RENDER_SPEC, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

REASON_CODES = {
    "MISSING_CORE_MEMBER",
    "NONCONTIGUOUS_FRAME_IDS",
    "MASK_OBJECT_COUNT_MISMATCH",
    "MAT_KEYPOINT_BLOCK_MISMATCH",
    "MAT_POSE_BLOCK_MISMATCH",
    "MAT_CLASS_IDENTITY_MISMATCH",
    "POSE_COORDINATE_INVALID",
    "MASK_GEOMETRY_MISMATCH",
    "SOURCE_HASH_MISMATCH",
    "MEDIA_CONTRACT_FAILURE",
}
