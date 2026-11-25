"""Frozen Task 438 identity, source scope, and rendering parameters."""

TASK_ID = "Task_438"
TASK_NAME = "time_to_collision_risk_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.0.0"

SOURCE_DATASET = "Argoverse 2 Sensor Dataset"
SOURCE_BUCKET = "argoverse"
SOURCE_PREFIX = "datasets/av2/sensor"
SOURCE_SPLITS = ("train", "val")
SOURCE_LOG_COUNTS = {"train": 700, "val": 150}
EXPECTED_SOURCE_LOGS = 850
WINDOWS_PER_LOG = 3
EXCLUDED_CANDIDATE_LOGS = frozenset(
    {
        ("train", "fdc0f552-4976-36a6-8691-9a8c6a5ba389"),
        ("val", "20dd185d-b4eb-3024-a17a-b4e5d8b15b65"),
    }
)
EXPECTED_CANDIDATE_LOGS = EXPECTED_SOURCE_LOGS - len(EXCLUDED_CANDIDATE_LOGS)
EXPECTED_FULL_SAMPLES = EXPECTED_CANDIDATE_LOGS * WINDOWS_PER_LOG

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_438_time_to_collision_risk_visualization_data-pipeline/"
)
CAMERA_NAME = "ring_front_center"
FRAME_COUNT = 50
FPS = 10
OUTPUT_WIDTH = 544
OUTPUT_HEIGHT = 720
MAX_CAMERA_PAIR_OFFSET_NS = 50_000_000

TTC_HORIZON_SECONDS = 6.0
HIGH_RISK_SECONDS = 2.0
MEDIUM_RISK_SECONDS = 4.0
LOW_RISK_SECONDS = 6.0
EGO_FRONT_M = 3.8
EGO_REAR_M = 1.0
EGO_HALF_WIDTH_M = 1.1
CORRIDOR_HALF_WIDTH_M = 2.25
CORRIDOR_NEAR_M = 3.0
CORRIDOR_FAR_M = 50.0

VEHICLE_CATEGORIES = frozenset(
    {
        "REGULAR_VEHICLE",
        "LARGE_VEHICLE",
        "BUS",
        "BOX_TRUCK",
        "TRUCK",
        "TRUCK_CAB",
        "SCHOOL_BUS",
        "ARTICULATED_BUS",
        "VEHICULAR_TRAILER",
        "MESSAGE_BOARD_TRAILER",
    }
)
PEDESTRIAN_CATEGORIES = frozenset({"PEDESTRIAN"})
RENDER_CATEGORIES = VEHICLE_CATEGORIES | PEDESTRIAN_CATEGORIES
MIN_INTERIOR_LIDAR_POINTS = 5
MAX_RENDER_DISTANCE_M = 30.0
MIN_PROJECTED_WIDTH_PX = 10.0
MIN_PROJECTED_HEIGHT_PX = 24.0

RISK_COLORS = {
    "HIGH": (235, 55, 55),
    "MEDIUM": (255, 170, 35),
    "LOW": (255, 225, 70),
    "NONE": (85, 210, 125),
}

PROMPT = (
    "Preserve the complete front-center driving scene, frame order, viewpoint, and timing. "
    "Overlay the ego vehicle's forward collision corridor as a translucent cyan region. For "
    "every official Argoverse 2 vehicle or pedestrian cuboid that has at least five interior "
    "LiDAR points, is no farther than 30 meters from the ego origin, and projects to a box at "
    "least 10 pixels wide and 24 pixels high in the output, "
    "draw its projected 3D box and a label containing the actor type, estimated constant-velocity "
    "time to collision (TTC), and risk level. Use HIGH in red for TTC at most 2.0 seconds, MEDIUM "
    "in orange for TTC above 2.0 and at most 4.0 seconds, LOW in yellow for TTC above 4.0 and at "
    "most 6.0 seconds, and NONE in green when the predicted footprint does not intersect the ego "
    "footprint within 6.0 seconds. Draw a projected motion path for actors with a finite TTC. "
    "Place compact labels in non-overlapping left/right rails and connect each label to its actor, "
    "and add a compact legend. Return a frame-aligned "
    "544x720 H.264/yuv420p video at 10 fps with exactly 50 frames."
)
