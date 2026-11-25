"""Frozen Task 316 task-level generation and eligibility configuration."""

from dataclasses import dataclass


TASK_ID = "Task_316"
TASK_NAME = "bimanual_object_mesh_contact_state_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.6.0"
HUMAN_EVALUATOR_LOGIN = "human-reviewer"
MINIMUM_TRIANGLE_AREA_M2 = 1e-10
MANO_REFINEMENT_MAX_JOINT_DISPLACEMENT_M = 0.030
MANO_REFINEMENT_MAX_ROTATION_DEGREES = 10.0

# RGB source colors for SurfaceCode values 0 through 13.  The renderer converts
# these immutable RGB tuples to OpenCV BGR immediately before compositing.
# Values in the frozen Prompt describe these mask colors before alpha blending,
# rather than the background-dependent pixels in the encoded Target.
SURFACE_PALETTE_RGB = (
    (0, 0, 0),
    (80, 210, 60),
    (20, 120, 255),
    (255, 165, 20),
    (30, 235, 255),
    (235, 30, 255),
    (255, 235, 40),
    (255, 55, 20),
    (30, 235, 255),
    (235, 30, 255),
    (255, 235, 40),
    (255, 55, 20),
    (210, 255, 80),
    (255, 255, 255),
)
MASK_RGB_LEGEND = (
    "left hand (020,120,255) | right hand (255,165,020) | selected rigid object "
    "(080,210,060) | left-hand proximity area on either surface (030,235,255) | "
    "left-hand contact area on either surface (235,030,255) | right-hand proximity "
    "area on either surface (255,235,040) | right-hand contact area on either surface "
    "(255,055,020) | selected-object area near both hands, with neither touching "
    "(210,255,080) | selected-object area touching at least one hand while near both "
    "(255,255,255)"
)
PROMPT_CANDIDATE = (
    "Draw frame-aligned, color-coded outlines and joint lines over the person's left and "
    "right hands, and fill each outline with a translucent 3D surface overlay. Draw the "
    "same kind of outline and translucent 3D surface overlay, plus XYZ orientation axes, "
    "over the specific rigid object selected for this sample—the object whose "
    "proximity/contact relationship with the hands is being shown. Using fixed geometric "
    "distance rules, highlight only the hand/object surface areas that are near or "
    "touching. Keep the left hand, right hand, and that same object correctly identified "
    "and aligned in every frame, including while partly hidden. Use these RGB mask "
    f"colors before transparency compositing exactly: {MASK_RGB_LEGEND}."
)
PROMPT_TEXT = PROMPT_CANDIDATE
PROMPT_FROZEN = True

# GigaHands publishes one 6DoF pose per tracked object instance, including for
# deformable and articulated objects.  Task 316 can make exact metric contact
# claims only for object identities whose visible shape is conservatively
# treated as rigid throughout a clip.  This exact official-identity allowlist
# is therefore part of the frozen Full eligibility contract; it is not a
# learned classifier and does not claim that excluded objects are unusable for
# other tasks.
RIGID_OBJECT_ALLOWLIST = frozenset(
    {
        "Sugar_can",
        "baking_cake_stand",
        "baking_water_bottle",
        "boxing_bag_stand_base",
        "boxing_base",
        "boxing_stand_base",
        "boxing_stand_manualfix",
        "coke_gen",
        "flute_scan",
        "folder_glue_stick",
        "gopro",
        "gopro_case_closed",
        "gopro_with_selfie_long",
        "keyboard_scan",
        "laptop_brush",
        "laptop_power_bar",
        "lotion_bottle",
        "noodle_container_no_lid",
        "noodle_tissue_box",
        "plant_pot",
        "present_marker",
        "salad_bowl_orange",
        "sandwich_knife_holder",
        "sandwich_pan",
        "sandwich_spam_can",
        "sandwich_toaster",
        "spatular_gen",
        "stone_lamp",
        "tablet_iphone_scan",
        "ukelele_scan",
        "zither_scan",
    }
)
RIGID_OBJECT_POLICY_FROZEN = True


def rigid_object_identity_allowed(identity: object) -> bool:
    """Return whether an exact official object identity is in the frozen scope."""

    return isinstance(identity, str) and identity in RIGID_OBJECT_ALLOWLIST


@dataclass(frozen=True)
class WindowPolicy:
    length: int = 81
    stride: int = 81
    minimum_tail: int = 60


@dataclass(frozen=True)
class ContactPolicy:
    """Metric hand/object surface-state boundaries in metres."""

    contact_threshold_m: float
    proximity_threshold_m: float

    def __post_init__(self):
        if not 0 < self.contact_threshold_m < self.proximity_threshold_m:
            raise ValueError("require 0 < contact threshold < proximity threshold")


@dataclass(frozen=True)
class AlignmentPolicy:
    """Full-release quality limits frozen from the complete builder audits.

    MANO limits are hard bilateral geometry requirements.  MediaPipe is an
    independent positive same-view cue with known false negatives, so one hand
    satisfying the visual rule is sufficient; the final Gate B media remain
    subject to complete human inspection.
    """

    mano_median_error_max_mm: float = 15.0
    mano_p95_error_max_mm: float = 40.0
    visual_minimum_matched_frames: int = 2
    visual_median_error_max_px: float = 50.0
    visual_p95_error_max_px: float = 120.0

    def __post_init__(self):
        if (
            self.mano_median_error_max_mm <= 0
            or self.mano_p95_error_max_mm < self.mano_median_error_max_mm
            or self.visual_minimum_matched_frames < 1
            or self.visual_median_error_max_px <= 0
            or self.visual_p95_error_max_px < self.visual_median_error_max_px
        ):
            raise ValueError("invalid Task 316 alignment policy")


WINDOW_POLICY = WindowPolicy()
WINDOW_POLICY_FROZEN = True
CONTACT_POLICY = ContactPolicy(
    contact_threshold_m=0.005,
    proximity_threshold_m=0.020,
)
CLASSIFICATION_THRESHOLDS_FROZEN = True
ALIGNMENT_POLICY = AlignmentPolicy()
ALIGNMENT_THRESHOLDS_FROZEN = True
