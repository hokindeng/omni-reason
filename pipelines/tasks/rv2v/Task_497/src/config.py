"""Frozen Task_497 identity and source contract."""

TASK_ID = "Task_497"
TASK_NAME = "appearance_reference_guided_skeletal_animation"
PIPELINE_VERSION = "1.2.1"
UNIML_REPOSITORY = "Linzhan/UniML3D"
UNIML_REVISION = "b3fd305331dd02796c4f2f4fb171b10a17ffde5f"
RENDER_REPOSITORY = "Linzhan/Objaverse-XL-Rigged-Animated-Renders"
RENDER_REVISION = "76acab940279960b1600d00aeeb253da5bcf5168"
ASSET_REPOSITORY = "Linzhan/Objaverse-XL-Rigged-Animated"
ASSET_REVISION = "a2afbb4e49be307d6f8bccdfcd4ee0ccce6ea0aa"
UNIMATE_RENDERER_REPOSITORY = "https://github.com/Friedrich-M/UniMate.git"
UNIMATE_RENDERER_REVISION = "9f3076e1db482883edb6f6a37a67f521c3853278"
MOTION_DEPENDENCY_REPOSITORY = "https://github.com/inbar-2344/Motion.git"
MOTION_DEPENDENCY_REVISION = "ac236251f90e5ca37c444c53ad383fc85de6d833"
SOURCE_DATASET = "UniML3D Objaverse animation with publisher renders"
MIN_FRAMES = 10
LONG_CLIP_THRESHOLD = 200
LONG_CLIP_WINDOW_FRAMES = 81
LONG_CLIP_MIN_TAIL_FRAMES = 40
REFERENCE_VIEWS = ("v001", "v002", "v003")
TARGET_VIEW = "v000"
PROMPT_TEMPLATE = (
    "Use the complete pose-and-action timeline in the skeleton Input video to "
    "animate the character shown in the three static appearance References. The "
    "Input and requested Target intentionally use different camera viewpoints: "
    "the Input is a skeletal-motion render from its publisher camera, while the "
    "Target must use the publisher's front material-render camera (v000). Do not "
    "preserve, copy, or imitate the Input camera viewpoint. Preserve the Reference "
    "character's identity and materials, render it from the front Target view, and "
    "keep the provided Input frame count, frame rate, poses, and action timing "
    "exactly aligned. Motion description: {caption}\n"
)
