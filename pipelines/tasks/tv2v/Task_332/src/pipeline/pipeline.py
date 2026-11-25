"""Create canonical 1:2 future-prediction Task 332 samples."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

from reference.metadata_contract.core.base import (
    compute_sample_fingerprint,
    validate_metadata,
)

from . import config
from .grounding import prompt_for_record, prompt_sha256
from .inventory import (
    load_gate_b_selection,
    load_inventory,
    select_records,
    sha256_file,
    verify_csv_record,
    verify_raw_files,
)
from .render import render_prediction_pair


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _source_uri(record: dict[str, Any]) -> str:
    return (
        f"{config.RAW_PREFIX}{config.ZIP_KEY}?versionId={config.ZIP_VERSION_ID}"
        f"#member={record['zip_member']}"
    )


def _source_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "csv_file": record["csv_file"],
        "csv_row_number": record["csv_row_number"],
        "csv_row_sha256": record["csv_row_sha256"],
        "domain": record["domain"],
        "official_goal_force_schema_row": True,
        "direct_force_row": False,
    }


def _prompting(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "policy_version": config.PROMPT_POLICY_VERSION,
        "policy_sha256": config.PROMPT_POLICY_SHA256,
        "prompt_sha256": prompt_sha256(record),
        "scope": "scene_level",
        "specifies_object": False,
        "object_grounding_visible_to_model": False,
        "task_instruction": "predict_clean_future_motion_in_scene",
        "force_direction_disclosed": False,
        "force_magnitude_disclosed": False,
        "force_annotation_requested": False,
    }


def _scope() -> dict[str, Any]:
    return {
        "registered_task_name_retained": True,
        "active_target_semantics": "clean_official_future_suffix_from_one_third_boundary",
        "explicit_collision_trajectory_json_available": False,
        "official_motion_onset_or_collision_frame_available": False,
        "collision_or_motion_detection_used_for_split": False,
        "explicit_collision_chain_graph_in_target": False,
        "direct_force_rows_included": False,
        "official_goal_force_candidate_count": config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
        "generation_output_count": config.EXPECTED_GENERATION_COUNT,
        "excluded_candidate_count": 0,
        "all_candidate_rows_retained": True,
        "goal_force_vector_rendered": False,
        "semantic_direction_filter_applied": False,
        "agent_defined_eligibility_restrictions_applied": False,
        "duration_filter_applied": False,
        "owner_authorized_one_to_two_partition_applied": True,
        "one_to_two_policy_version": config.RATIO_POLICY_VERSION,
        "stable_global_ordinals_preserved": True,
    }


def _metadata(
    record: dict[str, Any],
    *,
    commit: str,
    media: dict[str, Any],
    partition: dict[str, Any],
    target_encoded_sha256: str,
) -> dict[str, Any]:
    split_frame = int(partition["frame_index"])
    source_frame_count = int(partition["decoded_source_frame_count"])
    optional = {
        "upstream": {
            "dataset_revision": config.DATASET_REVISION,
            "code_repository": config.UPSTREAM_CODE_REPOSITORY,
            "code_commit": config.UPSTREAM_CODE_COMMIT,
            "zip_member": record["zip_member"],
            "zip_member_encoded_sha256": record["encoded_sha256"],
            "zip_member_decoded_bgr_sha256": record["decoded_bgr_sha256"],
            "zip_member_crc32": record["zip_crc32"],
            "zip_member_uncompressed_size": record["zip_uncompressed_size"],
            "candidate_inventory_sha256": config.CANDIDATE_INVENTORY_SHA256,
            "candidate_inventory_version_id": config.CANDIDATE_INVENTORY_VERSION_ID,
        },
        "source_record": _source_record(record),
        "rendering": {
            "renderer_config_sha256": config.RENDERER_CONFIG_SHA256,
            "renderer": config.renderer_config(),
            "deterministic_one_to_two_partition": partition,
            "observed_input": {
                "source_frame_indices_inclusive": [0, split_frame - 1],
                "frame_count": split_frame,
                "ends_immediately_before_split_boundary": True,
                "replays_target_suffix": False,
            },
            "future_target": {
                "source_frame_indices_inclusive": [
                    split_frame,
                    source_frame_count - 1,
                ],
                "frame_count": source_frame_count - split_frame,
                "starts_at_split_boundary": True,
                "replays_observed_input_prefix": False,
            },
            "source_timeline_partition": {
                "split_boundary_frame_index": split_frame,
                "input_source_frame_indices_inclusive": [0, split_frame - 1],
                "target_source_frame_indices_inclusive": [
                    split_frame,
                    source_frame_count - 1,
                ],
                "input_frame_count": split_frame,
                "target_frame_count": source_frame_count - split_frame,
                "decoded_source_frame_count": source_frame_count,
                "has_overlap": False,
                "has_gap": False,
            },
            "input_is_exact_official_mp4_bytes": False,
            "input_observed_prefix_is_same_decoded_source_timeline": True,
            "input_source_decoded_bgr_sha256": partition[
                "input_source_decoded_bgr_sha256"
            ],
            "target_is_exact_official_mp4_bytes": False,
            "target_is_deterministic_reencoded_official_suffix": True,
            "target_encoded_sha256": target_encoded_sha256,
            "target_source_decoded_bgr_sha256": partition[
                "target_source_decoded_bgr_sha256"
            ],
            "target_contains_added_annotation": False,
            "target_is_clean_future_prediction_reference": True,
            "goal_force_model_used": False,
            "reference_media": False,
        },
        "partition": {
            "split": record["split"],
            "split_policy": "derived-group-hash-task332-v1",
            "group_key": record["group_key"],
            "global_ordinal": record["ordinal"],
        },
        "prompting": _prompting(record),
        "scope": _scope(),
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": record["sample_id"],
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": config.DATASET,
            "split": record["split"],
            "sample_id": record["zip_member"],
            "uri": _source_uri(record),
        },
        "media": {
            "input": {"file": "input_video.mp4", **media["input"]},
            "target": {"file": "target_video.mp4", **media["target"]},
        },
        "pipeline": {
            "name": config.PIPELINE_NAME,
            "version": config.PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=record["sample_id"],
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def validate_packet(
    directory: Path,
    *,
    record: dict[str, Any],
    expected_commit: str,
) -> dict[str, Any]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"sample directory is missing or unsafe: {directory}")
    names = {item.name for item in directory.iterdir() if not item.name.startswith(".")}
    if names != EXPECTED_FILES:
        raise ValueError(f"sample must contain exactly four files: {sorted(names)}")
    if any((directory / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError("sample contains an empty canonical file")
    expected_prompt = prompt_for_record(record) + "\n"
    if (directory / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
        raise ValueError("Prompt differs from deterministic scene-level bytes")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=record["sample_id"],
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["source"]["uri"] != _source_uri(record):
        raise ValueError("Metadata source URI does not bind the Raw object version/member")
    optional = metadata["optional"]
    if optional["partition"]["global_ordinal"] != record["ordinal"]:
        raise ValueError("Metadata global ordinal differs")
    if optional.get("source_record") != _source_record(record):
        raise ValueError("Metadata source-row binding differs")
    if optional.get("prompting") != _prompting(record):
        raise ValueError("Metadata scene-level Prompt policy differs")
    if "annotation" in optional or "semantic_direction_audit" in optional:
        raise ValueError("clean prediction metadata contains a retired annotation contract")
    rendering = optional.get("rendering", {})
    if (
        rendering.get("renderer_config_sha256") != config.RENDERER_CONFIG_SHA256
        or rendering.get("renderer") != config.renderer_config()
    ):
        raise ValueError("Metadata renderer contract differs from the frozen policy")
    partition = rendering.get("deterministic_one_to_two_partition", {})
    expected_frames = config.EXPECTED_FRAME_COUNT[record["domain"]]
    split_frame = expected_frames // 3
    expected_partition = {
        "purpose": "input_target_split_boundary",
        "policy_version": config.RATIO_POLICY_VERSION,
        "method": "floor_decoded_source_frame_count_div_3_v1",
        "frame_index": split_frame,
        "requested_input_target_ratio": "1:2",
        "integer_remainder_assignment": "target",
        "applies_to_every_candidate": True,
        "collision_or_motion_detection_used": False,
        "can_filter_rows": False,
        "can_relabel_official_values": False,
        "controls_target_start_frame": True,
        "can_change_target_bytes": True,
        "input_prefix_frame_indices_inclusive": [0, split_frame - 1],
        "input_frame_count": split_frame,
        "target_suffix_frame_indices_inclusive": [split_frame, expected_frames - 1],
        "target_frame_count": expected_frames - split_frame,
        "decoded_source_frame_count": expected_frames,
        "partition_has_overlap": False,
        "partition_has_gap": False,
    }
    for key, value in expected_partition.items():
        if partition.get(key) != value:
            raise ValueError("Metadata 1:2 binding differs from the frozen policy")
    if rendering.get("observed_input") != {
        "source_frame_indices_inclusive": [0, split_frame - 1],
        "frame_count": split_frame,
        "ends_immediately_before_split_boundary": True,
        "replays_target_suffix": False,
    }:
        raise ValueError("Metadata observed-Input binding differs")
    if rendering.get("future_target") != {
        "source_frame_indices_inclusive": [split_frame, expected_frames - 1],
        "frame_count": expected_frames - split_frame,
        "starts_at_split_boundary": True,
        "replays_observed_input_prefix": False,
    }:
        raise ValueError("Metadata future-Target binding differs")
    if rendering.get("source_timeline_partition") != {
        "split_boundary_frame_index": split_frame,
        "input_source_frame_indices_inclusive": [0, split_frame - 1],
        "target_source_frame_indices_inclusive": [split_frame, expected_frames - 1],
        "input_frame_count": split_frame,
        "target_frame_count": expected_frames - split_frame,
        "decoded_source_frame_count": expected_frames,
        "has_overlap": False,
        "has_gap": False,
    }:
        raise ValueError("Metadata source-timeline partition differs")
    if optional.get("scope") != _scope():
        raise ValueError("Metadata 1:2 scope differs")
    media = metadata.get("media", {})
    if (
        media.get("input", {}).get("num_frames") != split_frame
        or media.get("target", {}).get("num_frames") != expected_frames - split_frame
    ):
        raise ValueError("Metadata Input/Target 1:2 duration binding differs")
    target_sha256 = sha256_file(directory / "target_video.mp4")
    if (
        rendering.get("input_is_exact_official_mp4_bytes") is not False
        or rendering.get("input_observed_prefix_is_same_decoded_source_timeline")
        is not True
        or rendering.get("input_source_decoded_bgr_sha256")
        != partition.get("input_source_decoded_bgr_sha256")
        or rendering.get("target_is_exact_official_mp4_bytes") is not False
        or rendering.get("target_is_deterministic_reencoded_official_suffix")
        is not True
        or rendering.get("target_encoded_sha256") != target_sha256
        or rendering.get("target_source_decoded_bgr_sha256")
        != partition.get("target_source_decoded_bgr_sha256")
        or rendering.get("target_contains_added_annotation") is not False
        or rendering.get("target_is_clean_future_prediction_reference") is not True
        or rendering.get("goal_force_model_used") is not False
    ):
        raise ValueError("Metadata clean 1:2-prediction semantics differ")
    return {
        "sample_id": record["sample_id"],
        "payload_object_count": 4,
        "input_sha256": sha256_file(directory / "input_video.mp4"),
        "target_sha256": target_sha256,
        "target_matches_official_mp4": False,
        "target_is_deterministic_official_suffix": True,
        "metadata_sha256": sha256_file(directory / "metadata.json"),
        "prompt_sha256": sha256_file(directory / "prompt.txt"),
        "status": "PASS",
    }


def build_sample(
    *,
    archive: zipfile.ZipFile,
    record: dict[str, Any],
    output_root: Path,
    commit: str,
    work_root: Path | None,
) -> dict[str, Any]:
    destination = output_root / record["sample_id"]
    if destination.exists():
        return {
            "resumed": True,
            **validate_packet(destination, record=record, expected_commit=commit),
        }
    info = archive.getinfo(record["zip_member"])
    if (
        info.file_size != int(record["zip_uncompressed_size"])
        or f"{info.CRC:08x}" != record["zip_crc32"]
    ):
        raise ValueError("ZIP member central-directory identity differs")

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_options = {"dir": str(work_root)} if work_root is not None else {}
    with tempfile.TemporaryDirectory(
        prefix=f"task332-{record['ordinal']:09d}-", **temporary_options
    ) as temp:
        staging = Path(temp)
        sample = staging / record["sample_id"]
        sample.mkdir()
        source_path = staging / "official_source.mp4"
        with archive.open(info, "r") as source, source_path.open("xb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        if sha256_file(source_path) != record["encoded_sha256"]:
            raise ValueError("extracted official MP4 digest differs")
        media, partition = render_prediction_pair(
            source_path,
            sample / "input_video.mp4",
            sample / "target_video.mp4",
        )
        if partition["source_decoded_bgr_sha256"] != record["decoded_bgr_sha256"]:
            raise ValueError(
                "decoded official MP4 digest differs from the version-bound "
                "candidate inventory; use the canonical Linux/x86 decoder environment"
            )
        expected_frames = config.EXPECTED_FRAME_COUNT[record["domain"]]
        expected_split = expected_frames // 3
        expected_common = {
            "width": config.WIDTH,
            "height": config.HEIGHT,
            "fps": config.FPS,
        }
        if media != {
            "input": {**expected_common, "num_frames": expected_split},
            "target": {
                **expected_common,
                "num_frames": expected_frames - expected_split,
            },
        }:
            raise ValueError("rendered media facts differ from the 1:2 contract")
        target_encoded_sha256 = sha256_file(sample / "target_video.mp4")
        (sample / "prompt.txt").write_text(
            prompt_for_record(record) + "\n", encoding="utf-8"
        )
        metadata = _metadata(
            record,
            commit=commit,
            media=media,
            partition=partition,
            target_encoded_sha256=target_encoded_sha256,
        )
        (sample / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result = validate_packet(sample, record=record, expected_commit=commit)
        try:
            os.rename(sample, destination)
        except FileExistsError as exc:
            raise ValueError(
                f"create-only destination appeared concurrently: {destination}"
            ) from exc
    return {"resumed": False, **result}


def generate(
    *,
    raw_root: Path,
    candidate_inventory: Path,
    selection: Path,
    output_root: Path,
    commit: str,
    first_n: int | None = None,
    ordinals: Iterable[int] | None = None,
    all_candidates: bool = False,
    work_root: Path | None = None,
    verify_zip: bool = True,
) -> dict[str, Any]:
    raw_hashes = verify_raw_files(raw_root, verify_zip=verify_zip)
    rows = load_inventory(candidate_inventory)
    default_ids = load_gate_b_selection(selection)
    selected = select_records(
        rows,
        default_ids=default_ids,
        first_n=first_n,
        ordinals=ordinals,
        all_candidates=all_candidates,
    )
    selected_ids = {str(record["sample_id"]) for record in selected}
    if output_root.exists():
        unexpected = sorted(
            item.name
            for item in output_root.iterdir()
            if item.is_dir() and item.name not in selected_ids
        )
        if unexpected:
            raise ValueError(
                "output root contains samples outside the requested selection: "
                + ", ".join(unexpected[:5])
            )
    for record in selected:
        verify_csv_record(record, raw_root)
    if work_root is not None:
        work_root.mkdir(parents=True, exist_ok=True)
    results = []
    with zipfile.ZipFile(raw_root / "dataset_videos.zip") as archive:
        for record in selected:
            results.append(
                build_sample(
                    archive=archive,
                    record=record,
                    output_root=output_root,
                    commit=commit,
                    work_root=work_root,
                )
            )
    return {
        "schema_version": "task332-generation-run/5",
        "task_id": config.TASK_ID,
        "pipeline_commit": commit,
        "pipeline_version": config.PIPELINE_VERSION,
        "candidate_inventory_sha256": config.CANDIDATE_INVENTORY_SHA256,
        "candidate_population_count": len(rows),
        "selected_count": len(selected),
        "official_goal_force_candidate_count": config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
        "generation_output_count": config.EXPECTED_GENERATION_COUNT,
        "excluded_candidate_count": 0,
        "all_candidate_rows_retained": True,
        "one_to_two_policy_version": config.RATIO_POLICY_VERSION,
        "collision_or_motion_detection_used_for_split": False,
        "direct_force_rows_included": False,
        "target_semantics": "clean_official_future_suffix_from_one_third_boundary",
        "target_annotation_applied": False,
        "target_exact_official_mp4_bytes": False,
        "target_deterministic_reencoded_official_suffix": True,
        "semantic_direction_filter_applied": False,
        "agent_defined_eligibility_restrictions_applied": False,
        "duration_filter_applied": False,
        "owner_authorized_one_to_two_partition_applied": True,
        "written_count": sum(not item["resumed"] for item in results),
        "resumed_count": sum(item["resumed"] for item in results),
        "raw_hashes": raw_hashes,
        "results": results,
        "status": "PASS",
    }
