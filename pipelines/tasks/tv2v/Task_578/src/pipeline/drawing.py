"""Literal publisher projection drawing; no visibility estimation."""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = json.loads((HERE / "skeleton.json").read_text())
NAMES = SCHEMA["SMPLX_KEYPOINTS"]
MAP = {n: i for i, n in enumerate(NAMES)}
PROMPT = "Overlay the person's projected whole-body pose on the original video, keeping the original timing and framing. Draw the body and limb connections, hands, and facial landmarks. This projection includes joints that may be occluded; it is not a visibility or confidence annotation."
COLORS = {"left_hand": (70, 255, 135), "right_hand": (255, 100, 220)}


def style(group, a, b):
    if group in COLORS:
        return COLORS[group], 1
    if group != "body":
        return (248, 250, 252), 1
    side = (
        "left"
        if a.startswith("left") or b.startswith("left")
        else "right"
        if a.startswith("right") or b.startswith("right")
        else "center"
    )
    return {"left": (32, 216, 245), "right": (255, 117, 96), "center": (255, 220, 50)}[
        side
    ], 3
