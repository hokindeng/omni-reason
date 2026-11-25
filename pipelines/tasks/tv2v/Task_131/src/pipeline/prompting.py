from __future__ import annotations

from .models import ArmPhaseLandmarks, PromptResult


HUMAN_REWRITE_FAMILIES = frozenset(
    {
        "click_bell",
        "handover_block",
        "hanging_mug",
        "place_bread_skillet",
        "place_cans_plasticbox",
        "place_container_plate",
        "place_dual_shoes",
        "place_object_basket",
        "stack_bowls_two",
    }
)


def normalize_instruction(value: str) -> str:
    return " ".join(value.strip().split())


def _wrap(body: str) -> str:
    normalized = normalize_instruction(body).rstrip(".")
    return f"Continue the observed robot manipulation: {normalized}."


def _bread_skillet_prompt(phases: ArmPhaseLandmarks) -> str:
    phase_by_arm = {
        "left": (phases.left_close_frame, phases.left_release_frame),
        "right": (phases.right_close_frame, phases.right_release_frame),
    }
    holders = [
        arm
        for arm, (close, release) in phase_by_arm.items()
        if close is not None and release is None
    ]
    placers = [
        arm
        for arm, (close, release) in phase_by_arm.items()
        if close is not None and release is not None
    ]
    if len(holders) != 1 or len(placers) != 1:
        raise ValueError("prompt_phase_unresolved")
    return (
        f"Use the {holders[0]} arm to hold the skillet near the center, "
        f"then use the {placers[0]} arm to pick up the bread and place it "
        "in the skillet"
    )


def _object_basket_prompt(
    source_instruction: str,
    phases: ArmPhaseLandmarks,
) -> str:
    if phases.first_close_arm not in {"left", "right"}:
        raise ValueError("prompt_phase_unresolved")
    second_arm = "right" if phases.first_close_arm == "left" else "left"
    source = normalize_instruction(source_instruction).rstrip(".")
    return (
        f"{source}. Perform the object-placement step with the "
        f"{phases.first_close_arm} arm before the {second_arm} arm adjusts "
        "the basket"
    )


def build_prompt(
    source_instruction: str,
    robotwin_task: str,
    phases: ArmPhaseLandmarks,
) -> PromptResult:
    if not normalize_instruction(source_instruction):
        raise ValueError("empty_instruction")
    if robotwin_task == "click_bell":
        body = "Tap the top center of the visible tabletop bell"
        policy = "human_rewrite/click_bell_top"
    elif robotwin_task == "handover_block":
        body = (
            "Use the left arm to pick up the red block, hand it to the "
            "right arm, and place it on the blue target pad"
        )
        policy = "human_rewrite/handover_full_sequence"
    elif robotwin_task == "hanging_mug":
        body = (
            "Use the right arm to pick up the repositioned mug and hang it "
            "on the rack"
        )
        policy = "human_rewrite/hanging_mug_second_phase"
    elif robotwin_task == "place_bread_skillet":
        body = _bread_skillet_prompt(phases)
        policy = "human_rewrite/bread_skillet_arm_sequence"
    elif robotwin_task == "place_cans_plasticbox":
        body = (
            "First use the left arm to place the can nearest it into the "
            "blue plastic box, then use the right arm to place the other "
            "can into the box"
        )
        policy = "human_rewrite/two_cans_left_then_right"
    elif robotwin_task == "place_container_plate":
        body = (
            "Pick up the bowl-shaped container and place it on the round "
            "plate"
        )
        policy = "human_rewrite/container_plate_object_identity"
    elif robotwin_task == "place_dual_shoes":
        body = (
            "First use the left arm to place one shoe in the orange shoe "
            "box with its toe pointing left, then use the right arm to "
            "place the other shoe beside it with its toe pointing left"
        )
        policy = "human_rewrite/two_shoes_left_then_right"
    elif robotwin_task == "place_object_basket":
        body = _object_basket_prompt(source_instruction, phases)
        policy = "human_rewrite/object_then_basket_arm_sequence"
    elif robotwin_task == "stack_bowls_two":
        body = (
            "First move the bowl that will form the base to the center, "
            "then place the other bowl on top to make a two-bowl stack"
        )
        policy = "human_rewrite/two_bowl_stack_sequence"
    else:
        body = source_instruction
        policy = "source_exact/normalized"
    return PromptResult(prompt=_wrap(body), policy=policy)
