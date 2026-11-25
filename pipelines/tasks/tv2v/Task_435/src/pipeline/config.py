"""Frozen Task 435 task-definition contract."""

TASK_ID = "Task_435"
TASK_NAME = "partial_multiview_to_hidden_camera_reconstruction"
PIPELINE_NAME = "task435_partial_multiview_to_hidden_camera_reconstruction"
PIPELINE_VERSION = "0.1.0"
DATASET = "TartanGround"
DATASET_REVISION = "388faf9c800568cfc6828fa47e063f8369397eb3"

FPS = 10.0
CLIP_FRAMES = 40
STRIDE = 20
SOURCE_VIEW_SIZE = 640
PANEL_SIZE = 320
CAMERAS = ("lcam_front", "lcam_right", "lcam_left", "lcam_back")
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
CAMERA_LABELS = {
    "lcam_front": "FRONT",
    "lcam_right": "RIGHT",
    "lcam_left": "LEFT",
    "lcam_back": "REAR",
}
CAMERA_QUADRANTS = {
    "lcam_front": "top-left",
    "lcam_right": "top-right",
    "lcam_left": "bottom-left",
    "lcam_back": "bottom-right",
}


def prompt_for(hidden_camera: str) -> str:
    """Return the exact deterministic prompt for one hidden camera."""
    if hidden_camera not in CAMERAS:
        raise ValueError(f"unknown hidden camera: {hidden_camera}")
    label = CAMERA_LABELS[hidden_camera].lower()
    quadrant = CAMERA_QUADRANTS[hidden_camera]
    return (
        "Reconstruct the synchronized "
        f"{label}-facing camera video for the missing {quadrant} panel. "
        "The input is a fixed 2x2 surround-camera layout: top-left is front, "
        "top-right is right, bottom-left is left, and bottom-right is rear. "
        "Use the three visible views and their shared motion and scene context. "
        "Output only the missing camera view as 40 frames at 10 FPS and 640x640 pixels, "
        "with no panel border, direction label, or invented time shift."
    )
