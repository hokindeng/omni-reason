"""Frozen Task_668 PhysInOne source and rendering contract."""

TASK_ID = "Task_668"
TASK_NAME = "physinone_rgb_instance_mask_overlay"
PIPELINE_VERSION = "0.4.0"

SOURCE_DATASET = "PhysInOne"
SOURCE_MAIN_REPOSITORY = "https://huggingface.co/datasets/vLAR/PhysInOne"
SOURCE_MAIN_REVISION = "11c70d15e9fe51af474815325952444108fa2492"
SOURCE_SHARD_REPOSITORY = "https://huggingface.co/datasets/PhysInOneP01/PhysInOneP01"
SOURCE_SHARD_REVISION = "822825bb6f8245efaebdc91746aa5c340bea352e"
SOURCE_LICENSE_STATUS = "publisher repository declares CC-BY-NC-4.0"

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_668_physinone_rgb_instance_mask_overlay_data-pipeline"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_668_physinone_rgb_instance_mask_overlay"
)

OUTPUT_CRF = 18
OUTPUT_THREADS = 1
MASK_ALPHA = 0.42
CONTOUR_WIDTH = 2
DYNAMIC_ID_MIN = 128
DYNAMIC_ID_MAX = 255

MASK_COLOR_NAMES = {
    128: "muted green",
    129: "turquoise",
    130: "pale mint green",
    131: "muted purple",
    132: "bright pink",
    133: "violet",
    134: "sand gold",
}

# Object names are grounded in each frozen scene's caption and checked against the visible RGB
# region enclosed by the corresponding segmentation label. They are used to make each delivered
# Prompt describe the actual scene instead of exposing the source encoding to the reviewer.
MASK_OBJECTS_BY_SCENE = {
    "MovingHitsMoving_MagnetRepel__bg044__GCnbfc_trajectory": {
        129: "white golf ball",
        130: "blue half of the farther magnet",
        131: "red half of the farther magnet",
        132: "blue half of the nearer magnet",
        133: "red half of the nearer magnet",
    },
    "MovingHitsMoving_SpringStretch__bg094__rnQK2T_trajectory": {
        130: "brown rectangular briefcase",
        131: "brown basketball",
        132: "coiled spring",
        133: "white connector block beside the spring",
        134: "square wall plate behind the spring",
    },
    "RollDownSlope_AccelConcaveSpin__bg090__rtP9A8_trajectory": {
        130: "wooden ramp",
        132: "orange bowl",
        133: "cardboard box supporting the ramp",
        134: "brown baseball",
    },
    "RotBoardInertia_CrankPush__bg035__FbqUIJ_trajectory": {
        128: "wooden barrel",
        129: "large crank wheel",
        130: "metal connecting rod",
        131: "rectangular orange pusher",
        132: "round crank hub",
        133: "cardboard box",
    },
    "VerticalFall_DoublePendulum__bg086__YsIM7z_trajectory": {
        128: "upper iron sphere",
        129: "lower iron sphere",
    },
    "VerticalFall_MagnetAttract__bg005__EiYOOe_trajectory": {
        129: "blue half of the farther magnet",
        130: "yellow half of the farther magnet",
        131: "blue half of the nearer magnet",
        132: "yellow half of the nearer magnet",
    },
    "VerticalFall_SpringStretch__bg080__KulFZ0_trajectory": {
        130: "large concave mirror",
        132: "small laser emitter",
    },
    "UniformSurfaceSpin__bg130__3jxB4F_trajectory": {
        129: "grey striped disk with a central hole",
    },
}

# These eight real P01 scenes are frozen for Gate B. They cover translation, collision, spring,
# pendulum, attraction/repulsion, rolling, and in-place rotation, plus both 60- and 90-frame
# durations. Every selected view passed complete RGB/seg decode and synchronization checks.
GATE_B_SCENES = (
    {
        "scene_id": "MovingHitsMoving_MagnetRepel__bg044__GCnbfc_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/MovingHitsMoving_MagnetRepel__bg044__GCnbfc_trajectory.zip",
        "archive_size_bytes": 169379640,
        "stratum": "collision-and-magnet-repulsion",
    },
    {
        "scene_id": "MovingHitsMoving_SpringStretch__bg094__rnQK2T_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/MovingHitsMoving_SpringStretch__bg094__rnQK2T_trajectory.zip",
        "archive_size_bytes": 172839373,
        "stratum": "collision-and-spring-short-60-frame",
    },
    {
        "scene_id": "RollDownSlope_AccelConcaveSpin__bg090__rtP9A8_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/RollDownSlope_AccelConcaveSpin__bg090__rtP9A8_trajectory.zip",
        "archive_size_bytes": 251967175,
        "stratum": "rolling-and-concave-spin",
    },
    {
        "scene_id": "RotBoardInertia_CrankPush__bg035__FbqUIJ_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/RotBoardInertia_CrankPush__bg035__FbqUIJ_trajectory.zip",
        "archive_size_bytes": 255527832,
        "stratum": "board-inertia-and-crank",
    },
    {
        "scene_id": "UniformSurfaceSpin__bg130__3jxB4F_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/SinglePhysics/UniformSurfaceSpin__bg130__3jxB4F_trajectory.zip",
        "archive_size_bytes": 274698911,
        "stratum": "in-place-rotation-low-centroid-motion",
    },
    {
        "scene_id": "VerticalFall_DoublePendulum__bg086__YsIM7z_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/VerticalFall_DoublePendulum__bg086__YsIM7z_trajectory.zip",
        "archive_size_bytes": 254514310,
        "stratum": "vertical-fall-and-pendulum",
    },
    {
        "scene_id": "VerticalFall_MagnetAttract__bg005__EiYOOe_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/VerticalFall_MagnetAttract__bg005__EiYOOe_trajectory.zip",
        "archive_size_bytes": 237361770,
        "stratum": "vertical-fall-and-magnet-attraction",
    },
    {
        "scene_id": "VerticalFall_SpringStretch__bg080__KulFZ0_trajectory",
        "camera": "CineCamera_0",
        "archive_path": "Train/DoublePhysics/VerticalFall_SpringStretch__bg080__KulFZ0_trajectory.zip",
        "archive_size_bytes": 261960513,
        "stratum": "vertical-fall-and-spring-short-60-frame",
    },
)
