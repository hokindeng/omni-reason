"""Frozen analytical circuit contract; no physical simulation or external assets."""

TASK_ID = "Task_407"
TASK_NAME = "circuit_connectivity_reasoning"
VERSION = "0.1.1"
COUNT = 10000
WIDTH, HEIGHT, FPS, FRAMES = 960, 640, 10, 60
CLOSE_START, CLOSE_END, LIGHT_INTERVAL = 10, 20, 3
PROMPT = (
    "One switch in the circuit closes. Predict the result: from the moment the "
    "switch finishes closing, light up exactly the bulbs that now have a complete "
    "path from the battery through closed switches, turning them on one by one "
    "in order of their distance from the battery, and keep every bulb without a "
    "complete path dark. Keep everything else in the diagram unchanged."
)


def sample_id(index):
    if type(index) is not int or not 0 <= index < COUNT:
        raise ValueError("candidate index outside frozen 0..9999 population")
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"
