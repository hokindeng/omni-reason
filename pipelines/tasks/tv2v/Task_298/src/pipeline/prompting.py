import re

from .annotations import VAGUE_LANGUAGE


CAMERA_COORDINATE_PREFIX = (
    "Complete the robot task. Use the current camera image as the coordinate system: "
    "left and right are the left and right sides of this image, and up and down are "
    "its top and bottom. "
)
DIRECTION_PHRASES = {
    "leftward": "toward the left side of the current camera image",
    "rightward": "toward the right side of the current camera image",
    "upward": "toward the top of the current camera image",
    "downward": "toward the bottom of the current camera image",
    "clockwise": "clockwise in the current camera image",
    "counterclockwise": "counterclockwise in the current camera image",
}


def normalize_source_task(value: str) -> str:
    normalized = re.sub(r"\s+", " ", value).strip()
    if not normalized:
        raise ValueError("empty_source_task")
    return normalized


def build_prompt(action_steps: list[dict]) -> str:
    if not action_steps:
        raise ValueError("video_grounded_action_steps_missing")
    clauses = []
    count_words = {
        1: "once",
        2: "twice",
        3: "three times",
        4: "four times",
        5: "five times",
        6: "six times",
        7: "seven times",
        8: "eight times",
        9: "nine times",
    }
    for step in action_steps:
        clause = (
            f"{step['verb']} the {step['moving_entity']} from {step['source_location']} "
            f"to {step['destination_location']}"
        )
        if step["direction"] is not None:
            try:
                direction_phrase = DIRECTION_PHRASES[step["direction"]]
            except KeyError as error:
                raise ValueError("video_grounded_prompt_direction_invalid") from error
            clause += f", moving {direction_phrase}"
        clause += f" {count_words[step['repetitions']]}"
        if VAGUE_LANGUAGE.search(clause):
            raise ValueError("video_grounded_prompt_contains_vague_language")
        clauses.append(clause)
    body = "; then ".join(clauses)
    body = body[0].upper() + body[1:]
    return CAMERA_COORDINATE_PREFIX + body + "."
