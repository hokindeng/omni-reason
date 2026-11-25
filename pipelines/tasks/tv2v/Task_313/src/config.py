"""Frozen identities and rendering semantics for Task 313."""

from __future__ import annotations

from dataclasses import dataclass

TASK_ID = "Task_313"
TASK_NAME = "tool_mediated_contact_topology_state_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.8.2"
DATASET = "haosulab/ManiSkill_Demonstrations"
DATASET_REVISION = "d674485bbffdd533914e52d272fdda34c0515608"
WINDOW_STEPS = 81
SAMPLES_PER_ENVIRONMENT = 2
FORMAL_VALIDATION_COUNT = 8
SOURCE_EPISODE_COUNTS = {
    "pull_cube_tool": 1000,
    "poke_cube": 761,
    "peg_insertion_side": 1000,
    "plug_charger": 1000,
}
FULL_SOURCE_UNIT_COUNT = sum(SOURCE_EPISODE_COUNTS.values())
FPS = 20.0
FRAME_SAMPLING_POLICY = "all-source-frames-monotone-minimum-repeat-to-81"

# RGB only. Alpha is applied separately so colors remain stable and testable.
ROLE_COLORS = {
    "gripper": (255, 196, 0),
    "tool": (34, 211, 238),
    "peg": (34, 211, 238),
    "charger": (34, 211, 238),
    "cube": (244, 114, 182),
    "socket": (167, 139, 250),
    "receptacle": (167, 139, 250),
}
MASK_ALPHA = 0.38
CONTACT_RGB = (255, 255, 255)
GRASP_RGB = (0, 255, 255)
ENGAGED_RGB = (168, 85, 247)
CONTACT_RADIUS_PX = 5
OUTLINE_RADIUS_PX = 2
STATE_BAR_HEIGHT_PX = 96
STATE_BAR_BACKGROUND_RGB = (11, 21, 19)
STATE_BAR_CARD_RGB = (20, 35, 31)
STATE_BAR_LINE_RGB = (64, 80, 76)
STATE_BAR_TEXT_RGB = (241, 245, 242)
STATE_BAR_MUTED_RGB = (129, 145, 140)
STATE_BAR_ACTIVE_RGB = (216, 255, 100)
DETERMINISM_REPEATS = 3


@dataclass(frozen=True)
class EnvironmentSpec:
    env_id: str
    slug: str
    h5_name: str
    json_name: str
    source_commit: str
    control_mode: str
    sim_backend: str
    runtime_backend: str
    roles: tuple[str, str, str]
    contact_pairs: tuple[tuple[str, str], tuple[str, str]]
    grasp_pair: tuple[str, str]
    engaged_pair: tuple[str, str]


ENVIRONMENTS = (
    EnvironmentSpec(
        env_id="PullCubeTool-v1",
        slug="pull_cube_tool",
        h5_name="motionplanning/trajectory.h5",
        json_name="motionplanning/trajectory.json",
        source_commit="95ea99d4eaad36477823d97077ab935caeb73359",
        control_mode="pd_joint_pos",
        sim_backend="physx_cpu",
        runtime_backend="cpu",
        roles=("gripper", "tool", "cube"),
        contact_pairs=(("gripper", "tool"), ("tool", "cube")),
        grasp_pair=("gripper", "tool"),
        engaged_pair=("tool", "cube"),
    ),
    EnvironmentSpec(
        env_id="PokeCube-v1",
        slug="poke_cube",
        h5_name="rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5",
        json_name="rl/trajectory.none.pd_ee_delta_pos.physx_cuda.json",
        source_commit="baab60ede2e89167c1b7aaed41a9aa8e690a9d1e",
        control_mode="pd_ee_delta_pos",
        sim_backend="physx_cuda",
        runtime_backend="physx_cuda",
        roles=("gripper", "peg", "cube"),
        contact_pairs=(("gripper", "peg"), ("peg", "cube")),
        grasp_pair=("gripper", "peg"),
        engaged_pair=("peg", "cube"),
    ),
    EnvironmentSpec(
        env_id="PegInsertionSide-v1",
        slug="peg_insertion_side",
        h5_name="motionplanning/trajectory.h5",
        json_name="motionplanning/trajectory.json",
        source_commit="9d5e0e01c3b13796dd1c9fc83213b315ce8a1946",
        control_mode="pd_joint_pos",
        sim_backend="physx_cpu",
        runtime_backend="physx_cpu",
        roles=("gripper", "peg", "socket"),
        contact_pairs=(("gripper", "peg"), ("peg", "socket")),
        grasp_pair=("gripper", "peg"),
        engaged_pair=("peg", "socket"),
    ),
    EnvironmentSpec(
        env_id="PlugCharger-v1",
        slug="plug_charger",
        h5_name="motionplanning/trajectory.h5",
        json_name="motionplanning/trajectory.json",
        source_commit="652ad9353c0223507a938f0e8d990dd6f1c771ad",
        control_mode="pd_joint_pos",
        sim_backend="physx_cpu",
        runtime_backend="cpu",
        roles=("gripper", "charger", "receptacle"),
        contact_pairs=(("gripper", "charger"), ("charger", "receptacle")),
        grasp_pair=("gripper", "charger"),
        engaged_pair=("charger", "receptacle"),
    ),
)
ENV_BY_SLUG = {spec.slug: spec for spec in ENVIRONMENTS}


STATE_PHASE_LABELS = (
    "APPROACH",
    "TOOL GRASPED",
    "TOOL-OBJECT MANIPULATION",
    "TASK COMPLETE",
)


def state_phase_index(
    *,
    grasped: bool,
    engaged: bool,
    success: bool,
) -> int:
    """Map current replay predicates to the phase reached by this frame."""
    if success:
        return 3
    if engaged:
        return 2
    if grasped:
        return 1
    return 0


def monotonic_state_phase_indices(
    *,
    grasped: list[bool] | tuple[bool, ...],
    engaged: list[bool] | tuple[bool, ...],
    success: list[bool] | tuple[bool, ...],
) -> tuple[int, ...]:
    """Latch task stages so the visible phase never regresses.

    Contact markers and pair outlines remain instantaneous; only the bottom
    task-stage bar is cumulative.
    """
    if not (len(grasped) == len(engaged) == len(success)):
        raise ValueError("phase predicate sequences must have equal lengths")
    current_phase = 0
    phases = []
    for is_grasped, is_engaged, is_success in zip(grasped, engaged, success):
        current_phase = max(
            current_phase,
            state_phase_index(
                grasped=bool(is_grasped),
                engaged=bool(is_engaged),
                success=bool(is_success),
            ),
        )
        phases.append(current_phase)
    return tuple(phases)


COMMON_PROMPT_PREFIX = (
    "Transform the clean, fixed-view robot-manipulation Input into a frame-aligned "
    "contact-topology state visualization. Preserve the complete Input view at its native "
    "size without resizing or cropping it, preserve all 81 frames, timing, and underlying "
    "appearance, and extend the Target canvas only downward for a non-occluding bottom state "
    "bar. Add translucent role-colored modal instance masks to the gripper, manipulated tool, "
    "and task object. Show fixed-radius white markers only at current physical contact points, "
    "cyan outlines only around the currently grasped gripper-tool pair, and purple outlines "
    "only around the currently engaged tool-object pair; omit each cue whenever its "
    "corresponding interaction is inactive. Treat the bottom state bar as a monotonic task-stage "
    "indicator rather than an instantaneous contact flag. Display APPROACH until a stable tool "
    "grasp is established; display TOOL GRASPED after the gripper holds the tool and before "
    "tool-object manipulation begins; display TOOL-OBJECT MANIPULATION once replay-confirmed "
    "tool-object engagement begins, and keep that phase active through brief contact-force gaps "
    "while manipulation continues. "
)

TASK_COMPLETE_CRITERIA = {
    "pull_cube_tool": (
        "For this PullCubeTool task, display TASK COMPLETE only when replay truth confirms that "
        "the cube's horizontal (XY-plane) Euclidean distance from the robot base is strictly less "
        "than 0.6 m. "
    ),
    "poke_cube": (
        "For this PokeCube task, display TASK COMPLETE only when replay truth simultaneously "
        "confirms that the cube's horizontal (XY-plane) Euclidean distance from the center of the "
        "red-and-white target region is strictly less than 0.05 m and the robot is static, meaning "
        "the maximum absolute non-gripper joint velocity is at most 0.2. "
    ),
    "peg_insertion_side": (
        "For this PegInsertionSide task, display TASK COMPLETE only when replay truth confirms that, "
        "in the socket-hole local coordinate frame, the designated peg-head point has x greater "
        "than or equal to -0.015 m and absolute y and z each less than or equal to the current hole "
        "radius; that hole radius equals the current peg radius plus 0.003 m clearance. "
    ),
    "plug_charger": (
        "For this PlugCharger task, display TASK COMPLETE only when replay truth confirms both that "
        "the charger's Euclidean position error from the receptacle goal pose is at most 0.005 m "
        "and that its smallest rotation error from that goal pose is at most 0.2 rad. "
    ),
}

COMMON_PROMPT_SUFFIX = (
    "Once activated, TASK COMPLETE remains active through the end of the "
    "video. Do not infer completion merely from tool-object contact, object motion, or temporary "
    "alignment. Never regress to an earlier phase. Keep white contact markers and "
    "purple engagement outlines instantaneous so they may disappear independently of the "
    "persistent phase bar. Return only the visualization video with no "
    "other text, panels, boxes, arrows, action labels, or force magnitude."
)

PROMPTS_BY_SLUG = {
    slug: COMMON_PROMPT_PREFIX + criterion + COMMON_PROMPT_SUFFIX
    for slug, criterion in TASK_COMPLETE_CRITERIA.items()
}


def prompt_for_environment(spec: EnvironmentSpec | str) -> str:
    """Return the exact Prompt whose completion predicate matches the replay environment."""
    slug = spec.slug if isinstance(spec, EnvironmentSpec) else spec
    try:
        return PROMPTS_BY_SLUG[slug]
    except KeyError as exc:
        raise ValueError(f"unknown Prompt environment slug: {slug}") from exc
