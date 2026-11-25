"""Task_670 frozen identity; no external Reference conditioning."""
TASK_ID = "Task_670"
TASK_NAME = "textured_animation_to_skeletal_motion_visualization"
PIPELINE_VERSION = "1.1.0"
UNIML_REVISION = "b3fd305331dd02796c4f2f4fb171b10a17ffde5f"
RENDER_REVISION = "76acab940279960b1600d00aeeb253da5bcf5168"
MIN_FRAMES = 10
MAX_COMPLETE_RENDER_FRAMES = 200
MAX_SAMPLE_FRAMES = 150
SEGMENT_FRAMES = 81
MIN_TAIL_FRAMES = 40
SOURCE_DATASET = "UniML3D Objaverse and Objaverse-XL-Rigged-Animated-Renders"
PROMPT = "Convert the textured animated object into a skeletal motion visualization. Show its joints and connecting bones inside a white three-dimensional coordinate grid from a fixed elevated oblique viewpoint, looking diagonally downward from one side. Keep this skeleton-view camera fixed throughout the clip; it is independent of the RGB input camera, so the skeleton's projected orientation need not match the input image. Preserve the same articulated action, motion phase, frame rate, and complete selected timeline segment. Remove the textured surface and appearance; do not add an appearance reference.\n"
