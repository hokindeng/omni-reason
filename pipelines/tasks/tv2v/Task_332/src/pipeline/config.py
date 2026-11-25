"""Frozen source identities and clean prediction semantics for Task 332."""

from __future__ import annotations

TASK_ID = "Task_332"
# The registered task name is retained for repository/protocol identity. Version 2
# produces a clean future suffix and no longer draws a force overlay.
TASK_NAME = "raw_physics_video_to_goal_force_causal_overlay_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "3.1.0"

DATASET = "brown-palm/goal-force-training-datasets"
DATASET_REVISION = "5c4cdaf2080669f1b633f4a195afe21eb36aaa37"
UPSTREAM_CODE_REPOSITORY = "brown-palm/goal-force"
UPSTREAM_CODE_COMMIT = "2d0209dc27333bffdb3f06df657ae05b11407615"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_332_raw_physics_video_to_goal_force_causal_overlay_visualization_data-pipeline/"
)
ZIP_KEY = "upstream/dataset_videos.zip"
ZIP_VERSION_ID = "qIPAsADbF1.LIeQ4LDpD.cBNZU5bXK1q"
CANDIDATE_INVENTORY_KEY = "evidence/candidate_inventory.jsonl"
CANDIDATE_INVENTORY_VERSION_ID = "Tp71uM8NiaN8KzjdONWXZWkLpdx5PC.1"

UPSTREAM_SHA256 = {
    "dataset_videos.zip": "7cfaf6ad39c26ce98ee471573513ce50a715d2f354fdee0ee7ab5ff750cb3175",
    "balls_6k.csv": "827b3d7b122cb619855aed2d15aa2f1f8418755816fd04e18f878fe9edc271b2",
    "dominos_3k.csv": "a05e37bcff404f0865d31af7f9c800a25377b6e62d54c58898c89e29c93dc0e6",
    "plants_3k.csv": "1a8c87ac175bcae2283b09cf8f0d5d1165e07751f4b3eeb68cd364ca71b9e6e0",
}
CANDIDATE_INVENTORY_SHA256 = "94206e3ac1c59cab955fabac27364cc8b0fd45507753da2723a12de01ed5c53a"

EXPECTED_RELEASE_COUNT = 12_000
EXPECTED_SCHEMA_UPPER_BOUND = 7_492
EXPECTED_GOAL_FORCE_CANDIDATE_COUNT = 7_492
EXPECTED_CANDIDATE_SPLIT_COUNTS = {"train": 5_918, "validation": 816, "test": 758}
EXPECTED_CANDIDATE_DOMAIN_COUNTS = {"balls": 4_492, "dominos": 3_000}
SUPPORTED_DOMAINS = frozenset(EXPECTED_CANDIDATE_DOMAIN_COUNTS)

# Owner-authorized prediction partition. Every official Goal Force candidate uses
# Input:Target = 1:2, with the boundary at floor(decoded_frame_count / 3).
# Any integer remainder stays with Target.
# This is a timing-independent partition, not a collision or motion estimate.
EXPECTED_GENERATION_COUNT = EXPECTED_GOAL_FORCE_CANDIDATE_COUNT
EXPECTED_GENERATION_SPLIT_COUNTS = EXPECTED_CANDIDATE_SPLIT_COUNTS
EXPECTED_GENERATION_DOMAIN_COUNTS = EXPECTED_CANDIDATE_DOMAIN_COUNTS
RATIO_POLICY_VERSION = "task332-source-one-to-two-floor-v1"

WIDTH = 832
HEIGHT = 480
FPS = 24.0
RENDERER_VERSION = "task332-one-to-two-future-prediction-v5"
RENDERER_CONFIG_SHA256 = "c5f9f266730859327375748cb954d2660ac088d58587d7682df4566ca660bcf1"

PROMPT_POLICY_VERSION = "task332-scene-level-clean-future-prediction-v2"
PROMPT_TEMPLATE = (
    "Predict the future motion in this scene. Continue the observed clip while "
    "preserving the scene, camera, and appearance."
)
PROMPT_POLICY_SHA256 = "271be08f9a7ea96bc36c1ae18b6e2eba1db1f3bf8c231957345c8502e0b4cd6c"

FORMAL_VALIDATION_COUNT = 8
SAMPLE_PREFIX = f"{TASK_ID}_{TASK_NAME}_"
EXPECTED_FRAME_COUNT = {"balls": 182, "dominos": 105}
# Historical regression identity: its old force-arrow direction was Owner-rejected.
# It is valid in v2 because no arrow or force annotation is rendered.
FORMER_MARKER_MISMATCH_SAMPLE_ID = f"{SAMPLE_PREFIX}000006361"


def renderer_config() -> dict[str, object]:
    return {
        "version": RENDERER_VERSION,
        "input": {
            "timeline": "official_prefix_before_one_third_boundary",
            "frame_count_rule": "floor(decoded_source_frame_count/3)",
            "encoding": "deterministic_libx264_crf18",
        },
        "target": {
            "timeline": "official_suffix_from_one_third_boundary",
            "frame_count_rule": "decoded_source_frame_count-floor(decoded_source_frame_count/3)",
            "encoding": "deterministic_libx264_crf18",
            "added_annotation": False,
            "force_circle_or_arrow": False,
            "replays_input_prefix": False,
        },
        "one_to_two_partition": {
            "purpose": "input_target_split_boundary",
            "policy_version": RATIO_POLICY_VERSION,
            "method": "floor_decoded_source_frame_count_div_3_v1",
            "requested_input_target_ratio": "1:2",
            "integer_remainder_assignment": "target",
            "applies_to_every_candidate": True,
            "collision_or_motion_detection_used": False,
            "can_filter_rows": False,
            "can_relabel_official_values": False,
            "controls_target_start_frame": True,
            "can_change_target_bytes": True,
        },
        "selection": {
            "semantic_direction_filter_applied": False,
            "agent_defined_eligibility_threshold_applied": False,
            "duration_filter_applied": False,
            "collision_timing_filter_applied": False,
            "official_goal_force_candidates": EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
            "excluded_rows": 0,
            "generation_rows_retained": EXPECTED_GENERATION_COUNT,
            "all_candidate_rows_retained": True,
        },
        "source_width": WIDTH,
        "source_height": HEIGHT,
        "source_fps": FPS,
    }


def prompt_policy_config() -> dict[str, object]:
    return {
        "version": PROMPT_POLICY_VERSION,
        "template": PROMPT_TEMPLATE,
        "scope": "scene_level",
        "template_placeholders": [],
        "specifies_object": False,
        "object_type_disclosed": False,
        "object_position_disclosed": False,
        "object_ordinal_disclosed": False,
        "force_direction_disclosed": False,
        "force_magnitude_disclosed": False,
        "force_annotation_requested": False,
        "input_timeline_instruction": "observed_prefix_only",
        "target_timeline_instruction": "predict_clean_future_motion",
    }
