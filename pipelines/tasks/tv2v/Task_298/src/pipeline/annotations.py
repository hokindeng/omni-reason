from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "task298-video-annotations/3"
PROMPT_POLICY = "dense_video_grounded_action_sequence/v4"
DIRECTION_COORDINATE_CONVENTION = (
    "camera_image_plane/v2: every rendered Prompt explicitly states that left and right "
    "are the left and right sides of the current camera image, and up and down are its "
    "top and bottom; directional action phrases repeat that image-plane binding; "
    "monocular forward/backward depth labels are prohibited; direction is null only "
    "when concrete source and destination uniquely specify motion"
)
VISIBILITY_LEVELS = {"full", "most"}
DIRECTIONS = {
    "upward",
    "downward",
    "leftward",
    "rightward",
    "clockwise",
    "counterclockwise",
}
VAGUE_LANGUAGE = re.compile(
    r"(?:\b(?:etc|something|anything|object|thing|stuff|somewhere|various|any)\b"
    r"|\be\.g\.\b|\bex\s*:|\binto\s+or\s+out\s+of\b|\bnew\s+position\b)",
    re.IGNORECASE,
)
ROBOT_ACTUATOR = re.compile(r"\b(?:robot|robotic)\s+(?:arm|hand|gripper|wrist)\b", re.IGNORECASE)
NONPHYSICAL_LOCATION = re.compile(
    r"\b(?:held by|grasped by|robot|robotic arm|gripper|end effector)\b",
    re.IGNORECASE,
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _digest(value: dict[str, Any], digest_field: str) -> str:
    payload = dict(value)
    payload.pop(digest_field, None)
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def seal_record(record: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(record)
    sealed["annotation_record_digest"] = _digest(sealed, "annotation_record_digest")
    return sealed


def seal_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(manifest)
    sealed["manifest_digest"] = _digest(sealed, "manifest_digest")
    return sealed


def _specific_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}_must_be_string")
    text = re.sub(r"\s+", " ", value).strip(" .")
    if len(text.split()) < 2:
        raise ValueError(f"{field}_must_be_specific")
    if VAGUE_LANGUAGE.search(text):
        raise ValueError(f"{field}_contains_vague_language")
    if "(" in text or ")" in text:
        raise ValueError(f"{field}_contains_example_or_alternative")
    return text


def _verb_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}_must_be_string")
    text = re.sub(r"\s+", " ", value).strip(" .").lower()
    if not re.fullmatch(r"[a-z]+(?: [a-z]+){0,3}", text):
        raise ValueError(f"{field}_invalid")
    if VAGUE_LANGUAGE.search(text):
        raise ValueError(f"{field}_contains_vague_language")
    return text


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    required = {
        "source_uuid",
        "camera_role",
        "video_version_id",
        "action_steps",
        "quality",
        "video_frame_count",
        "frame_evidence",
        "annotation_record_digest",
    }
    if set(record) != required:
        raise ValueError("annotation_record_keys_invalid")
    source_uuid = record["source_uuid"]
    if not isinstance(source_uuid, str) or not source_uuid:
        raise ValueError("annotation_source_uuid_invalid")
    if record["camera_role"] not in {"ext1", "ext2"}:
        raise ValueError("annotation_camera_role_invalid")
    version_id = record["video_version_id"]
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("annotation_video_version_missing")

    steps = record["action_steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("annotation_action_steps_missing")
    normalized_steps = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != {
            "verb",
            "moving_entity",
            "source_location",
            "destination_location",
            "direction",
            "repetitions",
        }:
            raise ValueError(f"annotation_step_{index}_keys_invalid")
        verb = _verb_text(step["verb"], f"annotation_step_{index}_verb")
        entity = _specific_text(
            step["moving_entity"], f"annotation_step_{index}_moving_entity"
        )
        if ROBOT_ACTUATOR.search(entity):
            raise ValueError(f"annotation_step_{index}_moving_entity_is_robot_actuator")
        source = _specific_text(
            step["source_location"], f"annotation_step_{index}_source_location"
        )
        destination = _specific_text(
            step["destination_location"],
            f"annotation_step_{index}_destination_location",
        )
        if NONPHYSICAL_LOCATION.search(source):
            raise ValueError(f"annotation_step_{index}_source_location_not_physical")
        if NONPHYSICAL_LOCATION.search(destination):
            raise ValueError(f"annotation_step_{index}_destination_location_not_physical")
        if source.casefold() == destination.casefold():
            raise ValueError(f"annotation_step_{index}_source_equals_destination")
        direction = step["direction"]
        if direction is not None and direction not in DIRECTIONS:
            raise ValueError(f"annotation_step_{index}_direction_invalid")
        repetitions = step["repetitions"]
        if not isinstance(repetitions, int) or isinstance(repetitions, bool):
            raise ValueError(f"annotation_step_{index}_repetitions_invalid")
        if repetitions < 1 or repetitions > 9:
            raise ValueError(f"annotation_step_{index}_repetitions_invalid")
        normalized_steps.append(
            {
                "verb": verb,
                "moving_entity": entity,
                "source_location": source,
                "destination_location": destination,
                "direction": direction,
                "repetitions": repetitions,
            }
        )

    quality = record["quality"]
    if not isinstance(quality, dict) or set(quality) != {
        "robot_arm_visibility",
        "robot_arm_visible_action_fraction",
        "person_or_body_part_visible",
        "unrelated_nonrobot_motion_detected",
        "camera_motion_detected",
        "task_relevant_moving_entities",
    }:
        raise ValueError("annotation_quality_keys_invalid")
    if quality["robot_arm_visibility"] not in VISIBILITY_LEVELS:
        raise ValueError("robot_arm_not_sufficiently_visible")
    visible_fraction = quality["robot_arm_visible_action_fraction"]
    if (
        not isinstance(visible_fraction, (int, float))
        or isinstance(visible_fraction, bool)
        or not 0.0 <= float(visible_fraction) <= 1.0
    ):
        raise ValueError("robot_arm_visible_fraction_invalid")
    if float(visible_fraction) < 0.75:
        raise ValueError("robot_arm_not_sufficiently_visible")
    if quality["person_or_body_part_visible"] is not False:
        raise ValueError("person_or_body_part_visible")
    if quality["unrelated_nonrobot_motion_detected"] is not False:
        raise ValueError("unrelated_nonrobot_motion_detected")
    if quality["camera_motion_detected"] is not False:
        raise ValueError("camera_motion_detected")
    moving_entities = quality["task_relevant_moving_entities"]
    if not isinstance(moving_entities, list) or not moving_entities:
        raise ValueError("task_relevant_moving_entities_missing")
    for index, entity in enumerate(moving_entities):
        _specific_text(entity, f"task_relevant_moving_entities_{index}")
    annotated_entities = {step["moving_entity"] for step in normalized_steps}
    if set(moving_entities) != annotated_entities:
        raise ValueError("task_relevant_moving_entities_mismatch")

    frame_count = record["video_frame_count"]
    if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 2:
        raise ValueError("annotation_video_frame_count_invalid")
    evidence = record["frame_evidence"]
    minimum_evidence = min(24, frame_count)
    if not isinstance(evidence, list) or len(evidence) < minimum_evidence:
        raise ValueError("annotation_frame_evidence_insufficient")
    if any(
        not isinstance(frame, int) or isinstance(frame, bool)
        or frame < 0 or frame >= frame_count
        for frame in evidence
    ):
        raise ValueError("annotation_frame_evidence_invalid")
    if evidence != sorted(set(evidence)):
        raise ValueError("annotation_frame_evidence_not_unique_sorted")
    if evidence[0] != 0 or evidence[-1] != frame_count - 1:
        raise ValueError("annotation_frame_evidence_incomplete_span")
    maximum_allowed_gap = max(1, (frame_count - 1 + minimum_evidence - 2) // (minimum_evidence - 1))
    if max(right - left for left, right in zip(evidence, evidence[1:])) > maximum_allowed_gap:
        raise ValueError("annotation_frame_evidence_not_dense")

    digest = record["annotation_record_digest"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("annotation_record_digest_invalid")
    if digest != _digest(record, "annotation_record_digest"):
        raise ValueError("annotation_record_digest_mismatch")
    return {**record, "action_steps": normalized_steps}


def load_annotations(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {
        "schema_version",
        "task",
        "annotation_policy",
        "records",
        "manifest_digest",
    }:
        raise ValueError("annotation_manifest_keys_invalid")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("annotation_manifest_schema_invalid")
    if manifest["task"] != {
        "id": "Task_298",
        "name": "droid_language_conditioned_robot_task_completion",
    }:
        raise ValueError("annotation_manifest_task_invalid")
    policy = manifest["annotation_policy"]
    if not isinstance(policy, dict) or set(policy) != {
        "prompt_policy",
        "direction_coordinate_convention",
        "model_id",
        "model_revision",
        "sampling_policy",
        "inference_prompt_sha256",
        "review_policy",
        "reviewer_role",
    }:
        raise ValueError("annotation_policy_invalid")
    if policy["prompt_policy"] != PROMPT_POLICY:
        raise ValueError("annotation_prompt_policy_invalid")
    if policy["direction_coordinate_convention"] != DIRECTION_COORDINATE_CONVENTION:
        raise ValueError("annotation_direction_coordinate_convention_invalid")
    for field in (
        "model_id",
        "model_revision",
        "sampling_policy",
        "review_policy",
        "reviewer_role",
    ):
        if not isinstance(policy[field], str) or not policy[field]:
            raise ValueError(f"annotation_policy_{field}_invalid")
    prompt_sha = policy["inference_prompt_sha256"]
    if not isinstance(prompt_sha, str) or len(prompt_sha) != 64:
        raise ValueError("annotation_inference_prompt_sha_invalid")
    if manifest["manifest_digest"] != _digest(manifest, "manifest_digest"):
        raise ValueError("annotation_manifest_digest_mismatch")

    records = manifest["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("annotation_records_missing")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for raw_record in records:
        record = validate_record(raw_record)
        key = (record["source_uuid"], record["camera_role"])
        if key in indexed:
            raise ValueError("duplicate_video_annotation")
        indexed[key] = {
            **record,
            "annotation_policy": policy,
            "manifest_digest": manifest["manifest_digest"],
        }
    return indexed
