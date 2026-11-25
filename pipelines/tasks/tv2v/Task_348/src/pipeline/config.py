from __future__ import annotations

TASK_ID = "Task_348"
TASK_NAME = "driving_actor_motion_state_trajectory_annotation"
PIPELINE_NAME = "task-348-driving-actor-motion-state-trajectory-annotation"
PIPELINE_VERSION = "1.2.0"

FPS = 10
WINDOW_FRAMES = 30
WINDOW_STRIDE = 4
SEQUENCE_FRAMES = 80
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
HISTORY_FRAMES = 10
MIN_DEPTH_METRES = 0.10
MIN_VISIBLE_AREA_PIXELS = 12.0

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_347_temporal_road_structure_bev_reconstruction_data-pipeline/"
)
SOURCE_ARCHIVE_OBJECT_URI = RAW_PREFIX + "pandaset.zip"
SOURCE_ARCHIVE_VERSION_ID = "RJy29MtmjVBO7ecD7C2bKkl4h01.q9dc"
SOURCE_ARCHIVE_URI = (
    SOURCE_ARCHIVE_OBJECT_URI + f"?versionId={SOURCE_ARCHIVE_VERSION_ID}"
)
SOURCE_ARCHIVE_BYTES = 44_520_528_731
SOURCE_ARCHIVE_SHA256 = (
    "6e2f978fe8e98a8708ca00acae86415096868eccc2effe9826db57514582433e"
)
SOURCE_REVISION = "53f4a13073719592d42a4fbf991e673be2f7cf1e"

PROMPT = (
    "Detect and continuously track every visible pedestrian in this front-facing driving clip. "
    "Produce a frame-aligned 640x360, 10 FPS annotation video on a pure black background. Use "
    "the pedestrian's current official pedestrian_behavior to apply this exact legend to the "
    "entire annotation for that frame: Walking = purple, RGB (175, 70, 255); Standing = yellow, "
    "RGB (255, 220, 35); Sitting = bright pink, RGB (255, 70, 175); Lying = light pink, RGB "
    "(255, 160, 205). For each valid visible pedestrian, project the official 3D cuboid with a "
    "4-pixel outline and a 72/255-alpha fill in that behavior color, mark the projected center "
    "with an 8-pixel-diameter dot, and draw a 5-pixel line through at most 10 consecutive centers (the current frame "
    "plus up to the previous 9 frames, one second total) using the current behavior color. "
    "Ignore all vehicles, bicycles, motorcycles, riders, and every other non-pedestrian object: "
    "they must have no box, fill, center, trail, or text. Do not reproduce the RGB scene, display "
    "identifiers, or draw a pedestrian whose cuboid has no valid front-camera projection."
)

PEDESTRIAN_LABELS = frozenset({"Pedestrian", "Pedestrian with Object"})

# RGB values are deliberately bright against the black Target.
STATE_COLORS = {
    "pedestrian:walking": (175, 70, 255),
    "pedestrian:standing": (255, 220, 35),
    "pedestrian:sitting": (255, 70, 175),
    "pedestrian:lying": (255, 160, 205),
}
