from __future__ import annotations

import hashlib

CAMERA_LABELS = {
    "front_camera": "front camera",
    "front_left_camera": "front-left camera",
    "front_right_camera": "front-right camera",
}

PROMPT_TEMPLATE = (
    "From the PandaSet {camera_label} driving video, generate a frame-synchronized, ego-centred "
    "bird's-eye semantic map of the road structure observed so far in the clip. "
    "Accumulate only input-camera-observed static structure over time; do not fill or infer "
    "unobserved regions. Use fixed colors: Road dark gray, Lane Line Marking yellow, "
    "Stop Line Marking red, Other Road Marking white, Sidewalk cyan-blue, and Driveway green. "
    "Show observed static support outside these six classes in dark charcoal and cells with no "
    "retained static observation in black. Keep vehicle forward pointing toward the top of the "
    "map, and match the input frame count and frame rate."
)


def prompt_for_camera(camera_name: str) -> str:
    try:
        camera_label = CAMERA_LABELS[camera_name]
    except KeyError as error:
        raise ValueError(f"Unsupported Task 347 camera: {camera_name}") from error
    return PROMPT_TEMPLATE.format(camera_label=camera_label)


def prompt_sha256(camera_name: str) -> str:
    return hashlib.sha256(prompt_for_camera(camera_name).encode("utf-8")).hexdigest()
