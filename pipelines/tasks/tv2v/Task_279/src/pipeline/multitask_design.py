"""Frozen representative Gate B design for Task 279 revision 0.8.

The 3 Hz upstream annotation timeline is used only to locate a semantic
segment. Media around that segment is rendered from consecutive raw frames at
the episode's source FPS so that review video preserves the recorded motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SOURCE_REPOSITORY = "X-Humanoid/RoboMIND2.0-Agilex-mobile"
SOURCE_REVISION = "d4869e71d3f01c8872da04a4a4837d68016fdf8e"
ANNOTATION_REPOSITORY = "X-Humanoid/RoboMIND2.0"
ANNOTATION_REVISION = "75a95b8ac4c4cdf8ea1e846d72761e6de92f199c"
ANNOTATION_SAMPLED_FPS = 3.0
INPUT_SECONDS = 3.0
PIPELINE_VERSION = "0.8.0"
PROMPT_COLOR_POLICY = "neutral-unless-both-annotation-and-visible-media-verify-color"


@dataclass(frozen=True)
class GateBTaskSpec:
    """One exact task-family/episode/semantic-boundary selection."""

    task_family: str
    category: str
    episode_id: str
    segment_ordinal: int
    expected_source_step: str
    prompt_action: str
    source_relative_path: str
    source_size_bytes: int
    source_sha256: str
    annotation_size_bytes: int
    annotation_sha256: str

    @property
    def sample_id(self) -> str:
        index = GATE_B_TASKS.index(self)
        return (
            "Task_279_multiview_state_conditioned_robot_operation_continuation_"
            f"{index:09d}"
        )


GATE_B_TASKS: tuple[GateBTaskSpec, ...] = (
    GateBTaskSpec(
        task_family="grab_blue_tray_and_place_on_right_shelf",
        category="mobile-placement",
        episode_id="grab_blue_tray_and_place_on_right_shelf_000017",
        segment_ordinal=2,
        expected_source_step="Place the blue tray on the shelves.",
        prompt_action="place the tray on the shelves",
        source_relative_path=(
            "data/agilex_mobile/grab_blue_tray_and_place_on_right_shelf/"
            "success_episodes/1010_103055/data/trajectory.hdf5"
        ),
        source_size_bytes=424_616_696,
        source_sha256="67986d4fcbad4273ee8cd3c4ee3d6bfa300b2d25f8ea39a01fa1ae187d3351f6",
        annotation_size_bytes=691_582,
        annotation_sha256="3e66853a0ff7799b30419db54af60163e1b03ce4611d5a5794a2ef26ed167bfe",
    ),
    GateBTaskSpec(
        task_family="flip_and_reinsert_test_tube_from_rack",
        category="precision-rotation",
        episode_id="flip_and_reinsert_test_tube_from_rack_000120",
        segment_ordinal=1,
        expected_source_step="Pick up the test tube, flip it, and put it down",
        prompt_action="pick up the test tube, flip it, and put it down",
        source_relative_path=(
            "data/agilex_mobile/flip_and_reinsert_test_tube_from_rack/"
            "success_episodes/1014_161620/data/trajectory.hdf5"
        ),
        source_size_bytes=241_420_115,
        source_sha256="6037372c855028433890ba9cfc46118e83210fe40faa33072b54b4bf99d3abfc",
        annotation_size_bytes=467_635,
        annotation_sha256="7ec7df64234e3c15d597936e982f059356ee0115e45ddbe9f6b1bfe27e8663ac",
    ),
    GateBTaskSpec(
        task_family="scan_package_with_gun_and_box",
        category="tool-use",
        episode_id="scan_package_with_gun_and_box_000065",
        segment_ordinal=1,
        expected_source_step="Scan the QR code on the carton with a scanner.",
        prompt_action="scan the QR code on the carton with a scanner",
        source_relative_path=(
            "data/agilex_mobile/scan_package_with_gun_and_box/"
            "success_episodes/1015_175914/data/trajectory.hdf5"
        ),
        source_size_bytes=608_859_633,
        source_sha256="cb6798ae2a5bdfd0d29b65ce88543ade90d659adb69283bede3b37a708a3b8c5",
        annotation_size_bytes=685_075,
        annotation_sha256="f849923cdd85773f79132c09be9344a8e14f47a7601a8dd134bbbca983ecea61",
    ),
    GateBTaskSpec(
        task_family="transfer_test_tube_to_rack_with_arms",
        category="bimanual-handoff",
        episode_id="transfer_test_tube_to_rack_with_arms_000178",
        segment_ordinal=1,
        expected_source_step=(
            "Pick the test tube with the left arm, hand it to the right arm, "
            "then place the test tube into the rack using the right arm."
        ),
        prompt_action=(
            "pick the test tube with the left arm, hand it to the right arm, "
            "then place the test tube into the rack using the right arm"
        ),
        source_relative_path=(
            "data/agilex_mobile/transfer_test_tube_to_rack_with_arms/"
            "success_episodes/1015_100729/data/trajectory.hdf5"
        ),
        source_size_bytes=308_759_989,
        source_sha256="d674d0be5946ab5300ebf0189d958aea344804492758801f523b4794d694e554",
        annotation_size_bytes=582_435,
        annotation_sha256="f8c20b25ba8c2e359d7061b84f1dd56a0b655cb451effeea1473d6b4f1356167",
    ),
    GateBTaskSpec(
        task_family="wipe_beaker_with_gray_cloth_and_return_to_tray",
        category="bimanual-cleaning",
        episode_id="wipe_beaker_with_gray_cloth_and_return_to_tray_000086",
        segment_ordinal=1,
        expected_source_step=(
            "Pick up the cloth with your left arm and the beaker with your right "
            "arm. Cooperate with both arms to wipe the surface of the beaker "
            "with the cloth, then place the cloth on the left side of the table "
            "and the beaker into the tray."
        ),
        prompt_action=(
            "pick up the cloth with your left arm and the beaker with your right "
            "arm. Cooperate with both arms to wipe the surface of the beaker "
            "with the cloth, then place the cloth on the left side of the table "
            "and the beaker into the tray"
        ),
        source_relative_path=(
            "data/agilex_mobile/wipe_beaker_with_gray_cloth_and_return_to_tray/"
            "success_episodes/1014_130947/data/trajectory.hdf5"
        ),
        source_size_bytes=326_416_346,
        source_sha256="f8c8ab795d442b478fc382377018f17da47e35a878e65b9237cf1dcefd341fdd",
        annotation_size_bytes=679_380,
        annotation_sha256="c30f0af2907e97a9ae2a884f767bb97f2a3efc8ef5b24571ba878a89a8765b82",
    ),
    GateBTaskSpec(
        task_family="sort_and_place_red_blue_blocks_on_shelf",
        category="object-sorting",
        episode_id="sort_and_place_red_blue_blocks_on_shelf_000089",
        segment_ordinal=2,
        expected_source_step="Put the two blocks into the two blue boxes.",
        prompt_action="put the two blocks into the two boxes",
        source_relative_path=(
            "data/agilex_mobile/sort_and_place_red_blue_blocks_on_shelf/"
            "success_episodes/0924_152334/data/trajectory.hdf5"
        ),
        source_size_bytes=717_954_928,
        source_sha256="e16f1ad5600142a7bc692dd2339df066eba70f133d31ff5d7814f867bb0ca405",
        annotation_size_bytes=772_987,
        annotation_sha256="04e33b468f357d5325895da616ac7dc51fc9b025f98d1a018fbf56b499d9c7ac",
    ),
    GateBTaskSpec(
        task_family="stack_plates_and_place_on_shelf_with_arms",
        category="stacking",
        episode_id="stack_plates_and_place_on_shelf_with_arms_000189",
        segment_ordinal=2,
        expected_source_step="Place the two stacked plates into the blue box.",
        prompt_action="place the two stacked plates into the box",
        source_relative_path=(
            "data/agilex_mobile/stack_plates_and_place_on_shelf_with_arms/"
            "success_episodes/0922_165114/data/trajectory.hdf5"
        ),
        source_size_bytes=656_725_589,
        source_sha256="52ed85e304e7c7e802638444c29a59050f2245f5edbd5491d57174fa412c803a",
        annotation_size_bytes=887_225,
        annotation_sha256="ff5551a6ee2e779c7725ac79781ec723c094c48a49fd541ba36e151e68561714",
    ),
    GateBTaskSpec(
        task_family="transfer_cross_and_flat_screwdrivers_to_tray_with_arms",
        category="bimanual-dual-tool-placement",
        episode_id="transfer_cross_and_flat_screwdrivers_to_tray_with_arms_000141",
        segment_ordinal=2,
        expected_source_step=(
            "Place the screwdriver into the tray with your left arm, and place "
            "the other screwdriver into the tray with your right arm."
        ),
        prompt_action=(
            "place the screwdriver into the tray with your left arm, and place "
            "the other screwdriver into the tray with your right arm"
        ),
        source_relative_path=(
            "data/agilex_mobile/transfer_cross_and_flat_screwdrivers_to_tray_with_arms/"
            "success_episodes/0929_162630/data/trajectory.hdf5"
        ),
        source_size_bytes=494_089_913,
        source_sha256="63b5f2fc6c4e37991fa456f100e36799a9d22fa2ea0fa8b5c6a08133bebc5038",
        annotation_size_bytes=711_933,
        annotation_sha256="ca10652c2fc897fa302f887249988df781b4a9fe193ba79c787be45b70f1848b",
    ),
)


def build_prompt(prompt_action: str) -> str:
    """Render a natural-language, phase-specific Prompt without raw state text."""

    action = prompt_action.strip().rstrip(".")
    if not action or "\n" in action:
        raise ValueError("Prompt action must be one non-empty line")
    return (
        "Continue the synchronized front, left, and right views. The robot "
        f"should next {action}. Preserve continuous source motion and keep the "
        "three-view layout fixed."
    )


def source_s3_relative_path(spec: GateBTaskSpec) -> str:
    return f"{SOURCE_REPOSITORY}/{SOURCE_REVISION}/{spec.source_relative_path}"


def annotation_s3_relative_path(spec: GateBTaskSpec) -> str:
    return (
        f"_annotations/{ANNOTATION_REPOSITORY}/{ANNOTATION_REVISION}/"
        f"mobile_manipulation/{spec.task_family}.json"
    )


def complete_segment_raw_window(
    *,
    sampled_mapping: tuple[int, ...],
    split_sampled: int,
    segment_stop_sampled: int,
    source_fps: float,
    trajectory_length: int,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Return a 3 s Input and the complete semantic Target at source FPS."""

    if (
        not sampled_mapping
        or split_sampled <= 0
        or split_sampled >= len(sampled_mapping)
        or segment_stop_sampled <= split_sampled
        or segment_stop_sampled > len(sampled_mapping)
        or source_fps <= 0
        or trajectory_length <= 0
    ):
        raise ValueError("invalid source timeline for multi-task window")
    split_raw = sampled_mapping[split_sampled]
    segment_stop_raw = (
        sampled_mapping[segment_stop_sampled]
        if segment_stop_sampled < len(sampled_mapping)
        else trajectory_length
    )
    input_count = round(INPUT_SECONDS * source_fps)
    input_start = split_raw - input_count
    if (
        input_start < 0
        or split_raw >= segment_stop_raw
        or segment_stop_raw > trajectory_length
    ):
        raise ValueError("semantic segment cannot support the complete-action window")
    input_indices = tuple(range(input_start, split_raw))
    target_indices = tuple(range(split_raw, segment_stop_raw))
    state_raw_index = split_raw - 1
    if (
        len(input_indices) != input_count
        or not target_indices
        or input_indices[-1] != state_raw_index
        or target_indices[0] != split_raw
        or target_indices[-1] + 1 != segment_stop_raw
    ):
        raise ValueError("multi-task raw window is not contiguous")
    return input_indices, target_indices, state_raw_index


def annotation_record_for_spec(
    records: Any,
    spec: GateBTaskSpec,
) -> dict[str, Any]:
    """Select and validate the exact official annotation record for a spec."""

    if not isinstance(records, list):
        raise ValueError("task annotation must be a list")
    matches = [
        item
        for item in records
        if isinstance(item, dict) and item.get("id") == spec.episode_id
    ]
    if len(matches) != 1:
        raise ValueError("selected episode must occur exactly once in annotation")
    record = matches[0]
    meta = record.get("meta")
    segments = record.get("segments")
    if (
        not isinstance(meta, dict)
        or meta.get("task_name") != spec.task_family
        or not isinstance(segments, list)
        or spec.segment_ordinal >= len(segments)
        or segments[spec.segment_ordinal].get("step_description")
        != spec.expected_source_step
    ):
        raise ValueError("selected task/segment differs from the frozen design")
    return record


def validate_gate_b_task_set() -> None:
    if len(GATE_B_TASKS) != 8:
        raise ValueError("Gate B design must contain exactly eight samples")
    if len({item.task_family for item in GATE_B_TASKS}) != len(GATE_B_TASKS):
        raise ValueError("Gate B design must use eight distinct task families")
    if len({item.episode_id for item in GATE_B_TASKS}) != len(GATE_B_TASKS):
        raise ValueError("Gate B design must use eight distinct episodes")
    if len({item.category for item in GATE_B_TASKS}) != len(GATE_B_TASKS):
        raise ValueError("Gate B design categories must be distinct")
    prompts = {build_prompt(item.prompt_action) for item in GATE_B_TASKS}
    if len(prompts) != len(GATE_B_TASKS):
        raise ValueError("Gate B exact Prompts must be distinct")
    color_tokens = {"blue", "red", "gray", "grey", "orange", "green", "yellow"}
    for item in GATE_B_TASKS:
        words = {word.strip(".,;:()[]").lower() for word in item.prompt_action.split()}
        if words & color_tokens:
            raise ValueError("Gate B Prompt contains an unverified color token")
        if (
            item.source_size_bytes <= 0
            or item.annotation_size_bytes <= 0
            or len(item.source_sha256) != 64
            or len(item.annotation_sha256) != 64
        ):
            raise ValueError("Gate B source identity is incomplete")


validate_gate_b_task_set()
