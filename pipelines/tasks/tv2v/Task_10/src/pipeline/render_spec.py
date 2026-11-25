"""Gate-A-approved Task 10 v4 RenderSpec, prompts, and visible-style helpers."""

from __future__ import annotations

from copy import deepcopy
from math import hypot
from typing import Any

RENDER_SPEC_VERSION = "task10-render-spec/2.0"
TASK_MODE = "prompt_conditioned_tracking_variants"

LABEL_FILL_RGB = (255, 255, 255)
LABEL_OUTLINE_RGB = (0, 0, 0)
PLAYER_BOX_RGB = (0, 255, 255)
BALL_BOX_RGB = (255, 255, 255)
MOTION_RGB = (255, 230, 0)
PLAYER_BOX_WIDTH_PX = 3
BALL_BOX_WIDTH_PX = 3
MOTION_LINE_WIDTH_PX = 4
MOTION_HEAD_SIZE_PX = 11

SOCCERTRACK_WINDOW_STARTS = (1, 121, 241, 361, 481, 601)
WIDE_SOURCE_WIDTH = 6500
WIDE_SOURCE_HEIGHT = 1000
WIDE_CROP_WIDTH = 1778
WIDE_CROP_HEIGHT = 1000
WIDE_OUTPUT_WIDTH = 960
WIDE_OUTPUT_HEIGHT = 540

_COMMON_SPEC: dict[str, Any] = {
    "render_spec_version": RENDER_SPEC_VERSION,
    "task_mode": TASK_MODE,
    "label_style": {
        "format": "P%03d",
        "fill_rgb": list(LABEL_FILL_RGB),
        "outline_rgb": list(LABEL_OUTLINE_RGB),
        "outline_width_px": 2,
    },
    "motion_cue": {
        "type": "five_frame_displacement_arrow",
        "color_rgb": list(MOTION_RGB),
        "threshold_output_px_exclusive": 2,
        "max_length_output_px": 28,
    },
    "motion_history": 5,
    "title_policy": "none",
}

_SOURCE_VALUES: dict[tuple[str, str], dict[str, Any]] = {
    ("skillcorner", "matches"): {
        "view_type": "pitch_coordinate",
        "player_geometry": "existing_point_marker_anchor",
        "color_policy": "preserve_input_markers",
        "ball_policy": "preserve_input_marker_only",
        "window_policy": {
            "type": "first_complete_120_with_at_least_20_players",
            "num_frames": 120,
        },
        "crop_policy": {"type": "none"},
    },
    ("soccertrack", "top_view"): {
        "view_type": "top_view_video",
        "player_geometry": "bounding_box",
        "color_policy": "fixed_cyan_player_box",
        "ball_policy": "white_ball_box_when_visible",
        "window_policy": {
            "type": "six_nonoverlapping_120_frame_windows",
            "num_frames": 120,
            "start_frames": list(SOCCERTRACK_WINDOW_STARTS),
            "stride_frames": 120,
        },
        "crop_policy": {
            "type": "full_frame_resize",
            "output_width": 960,
            "preserve_aspect_ratio": True,
        },
    },
    ("soccertrack", "wide_view"): {
        "view_type": "wide_view_static_player_crop",
        "player_geometry": "bounding_box_center_inside_crop",
        "color_policy": "fixed_cyan_player_box",
        "ball_policy": "white_ball_box_when_center_inside_crop",
        "window_policy": {
            "type": "six_nonoverlapping_120_frame_windows",
            "num_frames": 120,
            "start_frames": list(SOCCERTRACK_WINDOW_STARTS),
            "stride_frames": 120,
        },
        "crop_policy": {
            "type": "one_static_player_first_16_by_9_crop_per_window",
            "required_source_width": WIDE_SOURCE_WIDTH,
            "required_source_height": WIDE_SOURCE_HEIGHT,
            "crop_width": WIDE_CROP_WIDTH,
            "crop_height": WIDE_CROP_HEIGHT,
            "output_width": WIDE_OUTPUT_WIDTH,
            "output_height": WIDE_OUTPUT_HEIGHT,
            "candidate_left_rule": (
                "boundaries_and_clamped_rounded_object_center_offsets_0_minus_width_minus_half"
            ),
            "primary_objective": "maximize_player_center_instances_inside_crop",
            "secondary_objective": "maximize_ball_center_frames_inside_crop",
            "tertiary_objective": "nearest_crop_center_to_median_player_center",
            "final_tie_break": "smallest_left",
        },
    },
    ("sportsmot", "train"): {
        "view_type": "broadcast_video",
        "player_geometry": "bounding_box",
        "color_policy": "fixed_cyan_player_box",
        "ball_policy": "none",
        "window_policy": {"type": "first_120_frames", "num_frames": 120},
        "crop_policy": {
            "type": "full_frame_resize",
            "output_width": 960,
            "preserve_aspect_ratio": True,
        },
    },
    ("sportsmot", "val"): {
        "view_type": "broadcast_video",
        "player_geometry": "bounding_box",
        "color_policy": "fixed_cyan_player_box",
        "ball_policy": "none",
        "window_policy": {"type": "first_120_frames", "num_frames": 120},
        "crop_policy": {
            "type": "full_frame_resize",
            "output_width": 960,
            "preserve_aspect_ratio": True,
        },
    },
}

SOURCE_BY_DATASET = {
    "SkillCorner Open Data": "skillcorner",
    "SoccerTrack": "soccertrack",
    "SportsMOT": "sportsmot",
}
DATASET_BY_SOURCE = {source: dataset for dataset, source in SOURCE_BY_DATASET.items()}


def render_spec_for_source(source: str, split: str) -> dict[str, Any]:
    """Return a fresh canonical RenderSpec in stable serialized key order."""
    try:
        source_values = _SOURCE_VALUES[(source, split)]
    except KeyError as error:
        raise ValueError(f"unsupported Task 10 RenderSpec source: {source}/{split}") from error
    return {
        "render_spec_version": _COMMON_SPEC["render_spec_version"],
        "task_mode": _COMMON_SPEC["task_mode"],
        "view_type": source_values["view_type"],
        "player_geometry": source_values["player_geometry"],
        "color_policy": source_values["color_policy"],
        "label_style": deepcopy(_COMMON_SPEC["label_style"]),
        "motion_cue": deepcopy(_COMMON_SPEC["motion_cue"]),
        "motion_history": _COMMON_SPEC["motion_history"],
        "ball_policy": source_values["ball_policy"],
        "title_policy": _COMMON_SPEC["title_policy"],
        "window_policy": deepcopy(source_values["window_policy"]),
        "crop_policy": deepcopy(source_values["crop_policy"]),
    }


def canonical_label(index: int, render_spec: dict[str, Any]) -> str:
    if index <= 0:
        raise ValueError("canonical label index must be positive")
    return str(render_spec["label_style"]["format"]) % index


def motion_arrow_endpoint(
    current: tuple[float, float],
    prior: tuple[float, float] | None,
    render_spec: dict[str, Any],
) -> tuple[float, float] | None:
    """Return the approved current-to-motion-direction arrow endpoint."""
    if prior is None:
        return None
    dx, dy = current[0] - prior[0], current[1] - prior[1]
    displacement = hypot(dx, dy)
    cue = render_spec["motion_cue"]
    if displacement <= float(cue["threshold_output_px_exclusive"]):
        return None
    length = min(displacement, float(cue["max_length_output_px"]))
    return current[0] + dx / displacement * length, current[1] + dy / displacement * length


def prompt_for_source(source: str, split: str) -> str:
    """Generate the exact Gate-A-approved view-specific prompt."""
    spec = render_spec_for_source(source, split)
    history = int(spec["motion_history"])
    history_text = "five" if history == 5 else str(history)
    threshold = int(spec["motion_cue"]["threshold_output_px_exclusive"])
    cap = int(spec["motion_cue"]["max_length_output_px"])
    if spec["view_type"] == "pitch_coordinate":
        return (
            "Add a frame-aligned player-tracking overlay to this pitch-position video. Preserve "
            "the red and blue player markers and any ball marker already visible in the input. "
            "Assign white labels P001, P002, and so on in canonical first-appearance order: "
            "earlier first appearances come first, and players first appearing together are "
            "ordered left-to-right, then top-to-bottom. Keep each label beside the same player's "
            f"marker. When a player has moved more than {threshold} output pixels from its "
            f"position {history_text} frames earlier, draw a yellow arrow from the current marker in "
            f"that motion direction, capped at {cap} output pixels. Do not add player or ball "
            "bounding boxes, team classifications, INPUT/TARGET titles, or any other change. "
            "Preserve the pitch, marker colors, frame order, geometry, and timing."
        )
    if spec["view_type"] == "top_view_video":
        return (
            "Add a frame-aligned player-tracking overlay to this 120-frame top-view soccer clip. "
            "Draw a cyan bounding box around every tracked player; cyan means player extent only, "
            "not team membership. Assign white labels P001, P002, and so on in window-local "
            "canonical first-appearance order: earlier first appearances come first, and players "
            "first appearing together are ordered left-to-right, then top-to-bottom. Keep each "
            f"label attached to the same player within this clip. When a player has moved more than "
            f"{threshold} output pixels from its position {history_text} frames earlier, draw a "
            f"yellow arrow from the current player center in that motion direction, capped at {cap} "
            "output pixels. Draw a white bounding box around the visible ball. Do not add team "
            "colors, team classifications, INPUT/TARGET titles, or any other change. Preserve the "
            "scene, frame order, geometry, and timing."
        )
    if spec["view_type"] == "wide_view_static_player_crop":
        return (
            "Add a frame-aligned player-tracking overlay to this fixed cropped 120-frame wide-angle "
            "soccer clip. Draw a cyan bounding box around every tracked player whose bounding-box "
            "center is inside the visible crop; cyan means player extent only, not team membership. "
            "Assign white labels P001, P002, and so on in window-local canonical first-appearance "
            "order: earlier first appearances come first, and players first appearing together are "
            "ordered left-to-right, then top-to-bottom. Keep each label attached to the same player "
            f"within this clip. When a player has moved more than {threshold} output pixels from its "
            f"position {history_text} frames earlier, draw a yellow arrow from the current player "
            f"center in that motion direction, capped at {cap} output pixels. Draw a white bounding "
            "box around the visible ball when its bounding-box center is inside the crop. Do not "
            "add team colors, team classifications, INPUT/TARGET titles, camera motion, or any "
            "other change. Preserve the cropped scene, fixed crop, frame order, geometry, and timing."
        )
    if spec["view_type"] == "broadcast_video":
        return (
            "Add a frame-aligned player-tracking overlay to this broadcast sports video. Draw a "
            "cyan bounding box around every tracked player; cyan means player extent only, not "
            "team membership. Assign white labels P001, P002, and so on in canonical "
            "first-appearance order: earlier first appearances come first, and players first "
            "appearing together are ordered left-to-right, then top-to-bottom. Keep each label "
            f"attached to the same player. When a player has moved more than {threshold} output "
            f"pixels from its position {history_text} frames earlier, draw a yellow arrow from the "
            f"current player center in that motion direction, capped at {cap} output pixels. Do "
            "not add a ball overlay, team colors, team classifications, INPUT/TARGET titles, or "
            "any other change. Preserve the scene, frame order, geometry, and timing."
        )
    raise ValueError(f"unsupported Task 10 view type: {spec['view_type']}")
