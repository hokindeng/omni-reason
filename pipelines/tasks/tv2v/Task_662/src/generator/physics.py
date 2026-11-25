"""Authoritative contact and response state for Task_662."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import config


Role = Literal["input", "target"]


@dataclass(frozen=True)
class SceneState:
    driver_center: tuple[float, float]
    responder_center: tuple[float, float]
    driver_contact_center: tuple[float, float]
    responder_initial_center: tuple[float, float]
    direction: tuple[float, float]
    response_progress: float
    response_start_frame: int
    contact_frame: int


def direction_for_scenario(scenario: str) -> tuple[float, float]:
    directions = {
        "block-left-to-right": (1.0, 0.0),
        "disc-right-to-left": (-1.0, 0.0),
        "ball-top-to-bottom": (0.0, 1.0),
        "capsule-bottom-to-top": (0.0, -1.0),
    }
    try:
        return directions[scenario]
    except KeyError as exc:
        raise ValueError(f"unsupported scenario: {scenario}") from exc


def _scaled(value: float, *, profile_name: str) -> float:
    profile = config.render_profile(profile_name)
    return value * int(profile["width"]) / config.FORMAL_WIDTH


def _ease_out_cubic(progress: float) -> float:
    value = min(1.0, max(0.0, progress))
    return 1.0 - (1.0 - value) ** 3


def response_progress(
    candidate: config.Candidate,
    *,
    role: Role,
    frame_index: int,
) -> tuple[float, int]:
    if role == "input":
        start = candidate.input_response_frame
    elif role == "target":
        start = candidate.target_response_frame
    else:
        raise ValueError(f"unsupported role: {role}")
    linear = (frame_index - start) / candidate.response_duration_frames
    return _ease_out_cubic(linear), start


def scene_state(
    candidate_index: int,
    *,
    role: Role,
    frame_index: int,
    profile_name: str,
) -> SceneState:
    candidate = config.candidate_mapping(candidate_index)
    profile = config.render_profile(profile_name)
    frames = int(profile["frames"])
    if not 0 <= frame_index < frames:
        raise ValueError(f"frame index must be in [0, {frames - 1}]")

    direction = direction_for_scenario(candidate.scenario)
    width = float(profile["width"])
    height = float(profile["height"])
    center = (width / 2.0, height / 2.0)
    responder_initial = (
        center[0] + direction[0] * _scaled(28.0, profile_name=profile_name),
        center[1] + direction[1] * _scaled(22.0, profile_name=profile_name),
    )
    driver_extent = _scaled(candidate.object_scale, profile_name=profile_name)
    responder_extent = _scaled(candidate.object_scale + 2, profile_name=profile_name)
    contact_center = (
        responder_initial[0] - direction[0] * (driver_extent + responder_extent),
        responder_initial[1] - direction[1] * (driver_extent + responder_extent),
    )
    approach = _scaled(candidate.approach_distance_px, profile_name=profile_name)
    driver_start = (
        contact_center[0] - direction[0] * approach,
        contact_center[1] - direction[1] * approach,
    )
    approach_progress = min(1.0, frame_index / candidate.contact_frame)
    driver_center = (
        driver_start[0] + (contact_center[0] - driver_start[0]) * approach_progress,
        driver_start[1] + (contact_center[1] - driver_start[1]) * approach_progress,
    )
    progress, response_start = response_progress(
        candidate, role=role, frame_index=frame_index
    )
    displacement = _scaled(candidate.response_distance_px, profile_name=profile_name)
    responder_center = (
        responder_initial[0] + direction[0] * displacement * progress,
        responder_initial[1] + direction[1] * displacement * progress,
    )
    return SceneState(
        driver_center=driver_center,
        responder_center=responder_center,
        driver_contact_center=contact_center,
        responder_initial_center=responder_initial,
        direction=direction,
        response_progress=progress,
        response_start_frame=response_start,
        contact_frame=candidate.contact_frame,
    )


def validate_candidate_physics(candidate_index: int, profile_name: str) -> None:
    candidate = config.candidate_mapping(candidate_index)
    profile = config.render_profile(profile_name)
    frames = int(profile["frames"])
    if candidate.input_response_frame <= 0:
        raise ValueError("input response must start after frame zero")
    latest_end = max(
        candidate.input_response_frame,
        candidate.target_response_frame,
    ) + candidate.response_duration_frames
    if latest_end >= frames - 2:
        raise ValueError("response must finish before the final static frames")

    target_contact = scene_state(
        candidate_index,
        role="target",
        frame_index=candidate.contact_frame,
        profile_name=profile_name,
    )
    if target_contact.response_progress != 0.0:
        raise ValueError("target response must begin at zero displacement on contact")
    before = scene_state(
        candidate_index,
        role="target",
        frame_index=candidate.contact_frame - 1,
        profile_name=profile_name,
    )
    if before.driver_center == target_contact.driver_center:
        raise ValueError("driver must visibly approach before contact")
    if candidate.defect == "premature":
        faulty = scene_state(
            candidate_index,
            role="input",
            frame_index=candidate.contact_frame,
            profile_name=profile_name,
        )
        if faulty.response_progress <= 0.0:
            raise ValueError("premature defect must move the responder before contact")
    else:
        faulty = scene_state(
            candidate_index,
            role="input",
            frame_index=candidate.contact_frame + 1,
            profile_name=profile_name,
        )
        correct = scene_state(
            candidate_index,
            role="target",
            frame_index=candidate.contact_frame + 1,
            profile_name=profile_name,
        )
        if faulty.response_progress != 0.0 or correct.response_progress <= 0.0:
            raise ValueError("delayed defect must remain stationary after contact")

    final_input = scene_state(
        candidate_index,
        role="input",
        frame_index=frames - 1,
        profile_name=profile_name,
    )
    final_target = scene_state(
        candidate_index,
        role="target",
        frame_index=frames - 1,
        profile_name=profile_name,
    )
    if final_input != final_target:
        # Response start is intentionally different, so compare visible state only.
        if (
            final_input.driver_center != final_target.driver_center
            or final_input.responder_center != final_target.responder_center
            or final_input.response_progress != final_target.response_progress
        ):
            raise ValueError("Input and Target must converge to the same final state")
