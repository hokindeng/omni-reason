"""Deterministic four-file generation for Task 305."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from core.base import (
    assert_clean_worktree,
    compute_sample_fingerprint,
    validate_metadata,
)

from .config import DEFAULT_CONFIG, PipelineConfig
from .media import (
    VideoProbe,
    audit_encoded_background_identity,
    encode_rgb_frames,
    load_rgb_frames,
    probe_video,
    render_target_frames,
    validate_probe,
)
from .source import (
    POLICY_ALLOWED,
    SOURCE_DL3DV,
    SOURCE_POLICY,
    SOURCE_TARTANAIR,
    TARTANAIR_DATA_REVISION,
    TARTANAIR_MANIFEST_BYTES,
    TARTANAIR_MANIFEST_LINE_COUNT,
    TARTANAIR_MANIFEST_SHA256,
    TARTANAIR_MANIFEST_URI,
    SceneArchiveResolver,
    SceneRecord,
    SourceInventory,
    enforce_source_policy,
    load_candidate,
    load_source_inventory,
    load_task_evidence_record,
    sha256_file,
    verify_tartanair_candidate_admission,
)
from .trajectory import freeze_map_viewport, project_camera_trajectory

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = TASK_ROOT.parents[2]


def _json_payload(value: Any) -> str:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _git_head(repository_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def _files_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        relative = path.name.encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _candidate_digest(records: tuple[SceneRecord, ...]) -> str:
    payload = [
        {
            "ordinal": record.ordinal,
            "sample_id": record.sample_id,
            "source_family": record.source_family,
            "logical_id": record.source_sample_id,
            "group_id": record.group_id,
            "split": record.split,
            "policy_status": record.policy_status,
            "dataset_repository_revision": record.dataset_repository_revision,
            "archive": {
                **record.archive.metadata_dict(),
                "relative_path": record.archive.relative_path.as_posix(),
            },
            "content": {
                "scene_root": record.content.scene_root.as_posix(),
                "pose_path": record.content.transforms_path.as_posix(),
                "pose_sha256": record.content.transforms_sha256,
                "pose_format": record.content.pose_format,
                "pose_conversion": record.content.pose_conversion,
                "image_directory": record.content.image_directory.as_posix(),
                "camera_name": record.content.camera_name,
                "image_width": record.content.image_width,
                "image_height": record.content.image_height,
                "source_frame_count": record.content.source_frame_count,
                "window_start": record.content.window_start,
                "window_frame_count": record.content.window_frame_count,
                "selected_frame_paths_sha256": (
                    record.content.selected_frame_paths_sha256
                ),
                "selected_frame_content_sha256": (
                    record.content.selected_frame_content_sha256
                ),
            },
            "admission": record.admission,
        }
        for record in records
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_policy_projection_digest(policy_record: dict[str, Any]) -> str:
    """Hash policy semantics while excluding its outbound cohort-file pointer."""
    projected = json.loads(json.dumps(policy_record, ensure_ascii=False))
    gate_b = projected.get("gate_b") if isinstance(projected, dict) else None
    if not isinstance(gate_b, dict) or "cohort_record" not in gate_b:
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] cohort policy is absent")
    del gate_b["cohort_record"]
    payload = json.dumps(
        projected,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verify_source_policy_record(inventory: SourceInventory) -> dict[str, Any]:
    if inventory.schema_version != "task305-source-inventory/2":
        raise ValueError(
            "[TASK305_SOURCE_POLICY_BLOCKED] formal stages require a v2 policy-bound ledger"
        )
    record_path = inventory.source_policy.get("record_path")
    expected_sha256 = inventory.source_policy.get("record_sha256")
    if record_path != "core/2026-08-24_source-policy.json":
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] policy path is not frozen")
    unresolved_policy = TASK_ROOT / record_path
    path = unresolved_policy.resolve()
    if (
        TASK_ROOT.resolve() not in path.parents
        or unresolved_policy.is_symlink()
        or not path.is_file()
    ):
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] policy record is absent")
    if sha256_file(path) != expected_sha256:
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] policy SHA-256 changed")
    value = json.loads(path.read_text(encoding="utf-8"))
    sources = value.get("sources") if isinstance(value, dict) else None
    gate_b = value.get("gate_b") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != "task305-source-policy/1"
        or value.get("task_id") != "Task_305"
        or value.get("mode") != "fail_closed"
        or not isinstance(sources, dict)
        or not isinstance(gate_b, dict)
    ):
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] policy schema is invalid")
    expected_decisions = {
        SOURCE_TARTANAIR: (POLICY_ALLOWED, "allowed"),
        SOURCE_DL3DV: (POLICY_ALLOWED, "allowed"),
    }
    for source_family, (status, decision) in expected_decisions.items():
        row = sources.get(source_family)
        if (
            not isinstance(row, dict)
            or row.get("public_review_status") != status
            or row.get("public_review_decision") != decision
            or inventory.source_policy.get(source_family) != status
        ):
            raise ValueError(
                "[TASK305_POLICY_RECORD_MISMATCH] runtime source decision drifted"
            )
    tartanair = sources[SOURCE_TARTANAIR]
    manifest = tartanair.get("download_manifest")
    if (
        tartanair.get("data_revision") != TARTANAIR_DATA_REVISION
        or not isinstance(manifest, dict)
        or manifest.get("url") != TARTANAIR_MANIFEST_URI
        or manifest.get("bytes") != TARTANAIR_MANIFEST_BYTES
        or manifest.get("line_count") != TARTANAIR_MANIFEST_LINE_COUNT
        or manifest.get("sha256") != TARTANAIR_MANIFEST_SHA256
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] TartanAir provenance drifted"
        )
    publication = value.get("publication_authorization")
    if not isinstance(publication, dict):
        raise TypeError(
            "[TASK305_POLICY_RECORD_MISMATCH] publication authorization is absent"
        )
    authorization = load_task_evidence_record(
        TASK_ROOT,
        {
            "record_path": publication.get("record_path"),
            "record_sha256": publication.get("record_sha256"),
        },
        field="source policy publication_authorization",
    )
    if (
        publication.get("terms_handling") != "delegated-to-responsible-team"
        or publication.get("external_permission_inquiry_reliance") != "none"
        or not isinstance(authorization, dict)
        or authorization.get("schema_version") != "task305-publication-authorization/1"
        or authorization.get("task_id") != "Task_305"
        or authorization.get("source_families")
        != {
            SOURCE_TARTANAIR: "public-html-allowed",
            SOURCE_DL3DV: "public-html-allowed",
        }
        or authorization.get("terms_handling") != "delegated-to-responsible-team"
        or authorization.get("external_permission_inquiry_reliance") != "none"
        or authorization.get("status") != "PASS"
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] publication authorization drifted"
        )
    if (
        gate_b.get("source_allowlist") != [SOURCE_TARTANAIR, SOURCE_DL3DV]
        or gate_b.get("source_blocklist") != []
        or gate_b.get("unknown_or_missing_policy") != "blocked"
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] Gate B allow/block list drifted"
        )
    return value


def _enforce_formal_source_admission(
    policy_record: dict[str, Any],
    inventory: SourceInventory,
    eligible: tuple[SceneRecord, ...],
    *,
    raw_root: Path,
    stage: str,
    task_root: Path = TASK_ROOT,
    candidate_admission_verifier=None,
) -> tuple[SceneRecord, ...]:
    if candidate_admission_verifier is None:
        candidate_admission_verifier = verify_tartanair_candidate_admission
    gate_b = policy_record["gate_b"]
    expected_count = gate_b.get("current_eligible_sample_count")
    review_stages = {"gate-b", "validation"}
    population_stages = {"full", "gate-c", "publication", "final"}
    if stage not in review_stages | population_stages:
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] unsupported formal generation stage"
        )
    if (
        not isinstance(expected_count, int)
        or isinstance(expected_count, bool)
        or expected_count < 0
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] current eligible count is invalid"
        )
    expected_ordinals = gate_b.get("current_eligible_ordinals")
    if (
        not isinstance(expected_ordinals, list)
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 0
            for item in expected_ordinals
        )
        or expected_ordinals != sorted(set(expected_ordinals))
        or len(expected_ordinals) != expected_count
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] formal cohort ordinals are invalid"
        )
    policy_cohort_record = gate_b.get("cohort_record")
    if (
        inventory.selection.get("formal_cohort_ordinals") != expected_ordinals
        or inventory.selection.get("cohort_record") != policy_cohort_record
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] inventory cohort binding drifted"
        )
    sources = policy_record["sources"]
    pending_families = sorted(
        {
            candidate.source_family
            for candidate in eligible
            if sources[candidate.source_family].get("gate_b_status") != "eligible"
        }
    )
    if expected_count == 0 or pending_families:
        details = [
            f"policy_count={expected_count}",
            f"allowed_candidate_count={len(eligible)}",
        ]
        if pending_families:
            details.append("pending_source_families=" + ",".join(pending_families))
        raise ValueError(
            "[TASK305_SOURCE_ADMISSION_BLOCKED] formal source prerequisites "
            "are not sealed: " + "; ".join(details)
        )
    if expected_count != 8:
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] Gate B cohort must contain exactly 8 samples"
        )
    full_population = tuple(
        candidate
        for candidate in inventory.candidates
        if SOURCE_POLICY.get(candidate.source_family) == POLICY_ALLOWED
        and candidate.policy_status == POLICY_ALLOWED
        and sources[candidate.source_family].get("gate_b_status") == "eligible"
    )
    if not full_population:
        raise ValueError(
            "[TASK305_SOURCE_ADMISSION_BLOCKED] eligible Full population is empty"
        )
    if tuple(candidate.ordinal for candidate in eligible) != tuple(
        candidate.ordinal for candidate in full_population
    ):
        raise ValueError(
            "[TASK305_COHORT_FROZEN] formal source filters may not shrink "
            "the Full population"
        )
    by_ordinal = {candidate.ordinal: candidate for candidate in full_population}
    try:
        cohort = tuple(by_ordinal[ordinal] for ordinal in expected_ordinals)
    except KeyError as error:
        raise ValueError(
            "[TASK305_SOURCE_ADMISSION_BLOCKED] requested source filter does not "
            "contain the frozen formal cohort"
        ) from error
    for candidate in full_population:
        candidate_admission_verifier(
            candidate,
            task_root=task_root,
            raw_root=raw_root,
        )
    _verify_admission_manifest(inventory, task_root=task_root)
    _verify_formal_cohort_record(
        policy_record,
        inventory,
        policy_cohort_record,
        cohort,
        task_root=task_root,
    )
    return cohort if stage in review_stages else full_population


def _verify_admission_manifest(
    inventory: SourceInventory,
    *,
    task_root: Path,
) -> None:
    reference = inventory.selection.get("admission_manifest")
    value = load_task_evidence_record(
        task_root,
        reference,
        field="mixed source selection admission_manifest",
    )
    expected_keys = ["schema_version", "task_id", "source_family", "candidates"]
    if not isinstance(value, dict) or list(value) != expected_keys:
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] admission manifest schema drifted"
        )
    rows = value["candidates"]
    tartanair = tuple(
        candidate
        for candidate in inventory.candidates
        if candidate.source_family == SOURCE_TARTANAIR
    )
    if (
        value["schema_version"] != "task305-tartanair-admission-manifest/1"
        or value["task_id"] != "Task_305"
        or value["source_family"] != SOURCE_TARTANAIR
        or not isinstance(rows, list)
        or len(rows) != len(tartanair)
    ):
        raise ValueError(
            "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] admission manifest identity drifted"
        )
    for row, candidate in zip(rows, tartanair, strict=True):
        if not isinstance(row, dict) or list(row) != [
            "logical_id",
            "raw_receipt",
            "privacy",
            "attribution",
        ]:
            raise ValueError(
                "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] admission row schema drifted"
            )
        if (
            row["logical_id"] != candidate.logical_id
            or row["raw_receipt"] != candidate.admission["raw_receipt"]
            or row["privacy"]
            != {
                "record_path": candidate.admission["privacy"]["record_path"],
                "record_sha256": candidate.admission["privacy"]["record_sha256"],
            }
            or row["attribution"]
            != {
                "record_path": candidate.admission["attribution"]["record_path"],
                "record_sha256": candidate.admission["attribution"]["record_sha256"],
            }
        ):
            raise ValueError(
                "[TASK305_CANDIDATE_EVIDENCE_BLOCKED] admission row does not bind candidate"
            )


def _verify_formal_cohort_record(
    policy_record: dict[str, Any],
    inventory: SourceInventory,
    reference: Any,
    cohort: tuple[SceneRecord, ...],
    *,
    task_root: Path,
) -> None:
    if not isinstance(reference, dict) or list(reference) != [
        "status",
        "record_path",
        "record_sha256",
    ]:
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] cohort reference is invalid")
    if reference.get("status") != "PASS":
        raise ValueError("[TASK305_SOURCE_ADMISSION_BLOCKED] cohort record is not PASS")
    relative_text = reference.get("record_path")
    digest = reference.get("record_sha256")
    if (
        not isinstance(relative_text, str)
        or not relative_text
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] cohort reference is invalid")
    relative = Path(relative_text)
    if relative.is_absolute() or "." in relative.parts or ".." in relative.parts:
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] cohort path is unsafe")
    unresolved = task_root / relative
    path = unresolved.resolve()
    components = [unresolved, *unresolved.parents]
    if (
        task_root.resolve() not in path.parents
        or any(item.is_symlink() for item in components if item != task_root)
        or not path.is_file()
    ):
        raise ValueError("[TASK305_SOURCE_ADMISSION_BLOCKED] cohort record is absent")
    if sha256_file(path) != digest:
        raise ValueError("[TASK305_POLICY_RECORD_MISMATCH] cohort record SHA changed")
    value = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = [
        "schema_version",
        "task_id",
        "source_policy_projection_sha256",
        "full_candidate_count",
        "full_candidate_digest",
        "included_ordinals",
        "included_candidate_digest",
        "risk_strata",
        "status",
    ]
    if not isinstance(value, dict) or list(value) != expected_keys:
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] cohort record schema drifted"
        )
    strata = value["risk_strata"]
    if (
        value["schema_version"] != "task305-gate-b-cohort/1"
        or value["task_id"] != "Task_305"
        or value["source_policy_projection_sha256"]
        != _source_policy_projection_digest(policy_record)
        or value["full_candidate_count"] != len(inventory.candidates)
        or value["full_candidate_digest"] != _candidate_digest(inventory.candidates)
        or value["included_ordinals"] != [candidate.ordinal for candidate in cohort]
        or value["included_candidate_digest"] != _candidate_digest(cohort)
        or value["status"] != "PASS"
        or not isinstance(strata, list)
        or len(strata) != len(cohort)
    ):
        raise ValueError(
            "[TASK305_POLICY_RECORD_MISMATCH] cohort record does not bind selection"
        )
    for row, candidate in zip(strata, cohort, strict=True):
        if (
            not isinstance(row, dict)
            or list(row) != ["ordinal", "justification"]
            or row["ordinal"] != candidate.ordinal
            or not isinstance(row["justification"], str)
            or not row["justification"].strip()
        ):
            raise ValueError(
                "[TASK305_POLICY_RECORD_MISMATCH] cohort risk stratum is invalid"
            )


def _task_optional(
    scene: SceneRecord,
    inventory: SourceInventory,
    *,
    trajectory,
    viewport,
    panel_rect: tuple[int, int, int, int],
    config: PipelineConfig,
) -> dict[str, Any]:
    start = scene.content.window_start
    stop = start + scene.content.window_frame_count
    if inventory.schema_version == "task305-source-inventory/1":
        return {
            "development_canary": inventory.development_canary,
            "source_release": {
                "dataset_repository_revision": config.source_repository_revision,
                "official_manifest": dict(inventory.official_manifest),
                "resolution": inventory.resolution,
                "source_inventory_sha256": inventory.inventory_sha256,
                "archive": scene.archive.metadata_dict(),
            },
            "scene": {
                "batch": scene.batch,
                "scene_hash": scene.scene_hash,
                "source_frame_count": scene.content.source_frame_count,
                "transforms_sha256": scene.content.transforms_sha256,
                "image_directory": scene.content.image_directory.as_posix(),
                "source_image_width": scene.content.image_width,
                "source_image_height": scene.content.image_height,
            },
            "clip": {
                "selection_policy": (
                    "maximum planar path length among non-overlapping 60-frame "
                    "windows; earliest start wins an exact tie"
                ),
                "source_frame_start": start,
                "source_frame_stop_exclusive": stop,
                "frame_count": config.frames_per_sample,
                "fps": config.output_fps,
                "selected_frame_paths_sha256": (
                    scene.content.selected_frame_paths_sha256
                ),
                "selected_frame_content_sha256": (
                    scene.content.selected_frame_content_sha256
                ),
            },
            "camera_trajectory": trajectory.metadata_dict(),
            "mini_map": _mini_map_metadata(
                viewport=viewport,
                panel_rect=panel_rect,
                config=config,
            ),
        }
    trajectory_metadata = trajectory.metadata_dict()
    trajectory_metadata["pose_format"] = "Task 305 canonical c2w/1"
    trajectory_metadata["source_pose_format"] = scene.content.pose_format
    trajectory_metadata["source_pose_conversion"] = scene.content.pose_conversion
    return {
        "development_canary": inventory.development_canary,
        "source_release": {
            "source_family": scene.source_family,
            "policy_status": scene.policy_status,
            "source_policy": dict(inventory.source_policy),
            "dataset_repository_revision": scene.dataset_repository_revision,
            "resolution": inventory.resolution,
            "source_inventory_sha256": inventory.inventory_sha256,
            "candidate_admission": dict(scene.admission),
            "archive": scene.archive.metadata_dict(),
        },
        "scene": {
            "logical_id": scene.logical_id,
            "group_id": scene.group_id,
            "camera_name": scene.content.camera_name,
            "source_frame_count": scene.content.source_frame_count,
            "pose_sha256": scene.content.transforms_sha256,
            "image_directory": scene.content.image_directory.as_posix(),
            "source_image_width": scene.content.image_width,
            "source_image_height": scene.content.image_height,
        },
        "clip": {
            "selection_policy": (
                "maximum planar path length among non-overlapping 60-frame "
                "windows; earliest start wins an exact tie"
            ),
            "source_frame_start": start,
            "source_frame_stop_exclusive": stop,
            "frame_count": config.frames_per_sample,
            "fps": config.output_fps,
            "selected_frame_paths_sha256": (scene.content.selected_frame_paths_sha256),
            "selected_frame_content_sha256": (
                scene.content.selected_frame_content_sha256
            ),
        },
        "camera_trajectory": trajectory_metadata,
        "mini_map": _mini_map_metadata(
            viewport=viewport,
            panel_rect=panel_rect,
            config=config,
        ),
    }


def _mini_map_metadata(
    *,
    viewport,
    panel_rect: tuple[int, int, int, int],
    config: PipelineConfig,
) -> dict[str, Any]:
    return {
        "placement": "bottom-right",
        "panel_rect_xywh": list(panel_rect),
        "coordinate_frame": (
            "origin and horizontal right/forward axes fixed from frame-0 GT pose"
        ),
        "viewport": viewport.metadata_dict(),
        "drawing": {
            "panel_background_rgb": list(config.panel_background_rgb),
            "panel_border_rgb": list(config.panel_border_rgb),
            "path": {
                "style": "solid",
                "rgb": list(config.path_rgb),
                "width_pixels": config.path_width,
            },
            "current_position": {
                "shape": "filled circle",
                "rgb": list(config.current_dot_rgb),
                "radius_pixels": config.current_dot_radius,
            },
            "current_heading": {
                "shape": "filled arrow",
                "rgb": list(config.heading_arrow_rgb),
                "length_pixels": config.heading_arrow_length,
            },
        },
        "temporal_rule": (
            "target frame i draws exactly GT positions 0..i plus pose-i dot and heading"
        ),
        "preencode_outside_panel_rgb_identity": True,
        "decoded_background_audit": {
            "guard_pixels": config.decoded_chroma_guard,
            "outside_guard_rgb_identity": True,
            "guard_reason": "bounded H.264/yuv420p chroma resampling only",
        },
    }


def _build_metadata(
    scene: SceneRecord,
    inventory: SourceInventory,
    *,
    commit: str,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    trajectory,
    viewport,
    panel_rect: tuple[int, int, int, int],
    config: PipelineConfig,
) -> dict[str, Any]:
    if inventory.schema_version == "task305-source-inventory/1":
        source_metadata = {
            "dataset": config.source_dataset,
            "split": scene.split,
            "sample_id": scene.scene_hash,
            "uri": scene.archive.uri,
        }
    else:
        source_metadata = {
            "dataset": scene.dataset,
            "split": scene.split,
            "sample_id": scene.source_sample_id,
            "uri": scene.archive.uri,
        }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": scene.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": source_metadata,
        "media": {
            "input": input_probe.media_dict("input_video.mp4"),
            "target": target_probe.media_dict("target_video.mp4"),
        },
        "pipeline": {
            "name": config.task_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": _task_optional(
            scene,
            inventory,
            trajectory=trajectory,
            viewport=viewport,
            panel_rect=panel_rect,
            config=config,
        ),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_sample(
    sample_dir: Path,
    *,
    expected_metadata: dict[str, Any],
    panel_rect: tuple[int, int, int, int],
    config: PipelineConfig,
) -> dict[str, Any]:
    observed = {path.name for path in sample_dir.iterdir()}
    if observed != CANONICAL_FILES:
        raise ValueError(
            f"{sample_dir.name} must contain exactly {', '.join(sorted(CANONICAL_FILES))}"
        )
    for name in CANONICAL_FILES:
        if not (sample_dir / name).is_file() or (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"canonical sample file is missing or empty: {name}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if prompt != config.prompt + "\n":
        raise ValueError("prompt.txt bytes disagree with the frozen Task 305 Prompt")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError("metadata.json differs from deterministic expected Metadata")
    validate_metadata(
        metadata,
        sample_id=expected_metadata["sample_id"],
        expected_commit=metadata["pipeline"]["commit"],
        require_1_2=True,
    )
    input_path = sample_dir / "input_video.mp4"
    target_path = sample_dir / "target_video.mp4"
    input_probe = probe_video(input_path)
    target_probe = probe_video(target_path)
    width = metadata["media"]["input"]["width"]
    height = metadata["media"]["input"]["height"]
    for probe in (input_probe, target_probe):
        validate_probe(
            probe,
            width=width,
            height=height,
            frame_count=config.frames_per_sample,
            fps=config.output_fps,
            config=config,
        )
    audit_encoded_background_identity(
        input_path,
        target_path,
        panel_rect,
        input_probe=input_probe,
        target_probe=target_probe,
        config=config,
    )
    files = {
        name: {
            "bytes": (sample_dir / name).stat().st_size,
            "sha256": sha256_file(sample_dir / name),
        }
        for name in sorted(CANONICAL_FILES)
    }
    return {
        "sample_id": expected_metadata["sample_id"],
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
        "payload_digest": _files_digest(
            [sample_dir / name for name in sorted(CANONICAL_FILES)]
        ),
        "panel_rect_xywh": list(panel_rect),
    }


def _compare_existing(destination: Path, temporary: Path) -> None:
    observed = (
        {path.name for path in destination.iterdir()} if destination.is_dir() else set()
    )
    if observed != CANONICAL_FILES:
        raise ValueError(
            "existing sample is not an exact canonical four-file directory"
        )
    for name in sorted(CANONICAL_FILES):
        if sha256_file(destination / name) != sha256_file(temporary / name):
            raise ValueError(
                f"refusing to overwrite non-identical existing sample: {destination.name}/{name}"
            )


class TaskPipeline:
    def __init__(
        self,
        settings: dict[str, Any],
        *,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self.raw_root = Path(settings.get("raw_root", "/tmp/task305-dl3dv-raw"))
        self.cache_root = Path(settings.get("cache_root", "/tmp/task305-dl3dv-cache"))
        self.source_inventory_path = Path(
            settings.get("source_inventory", self.raw_root / "source_inventory.json")
        )
        self.output_root = Path(settings.get("output_root", "/tmp/task305-output"))
        self.num_samples = settings.get("num_samples")
        self.expected_commit = settings.get("expected_commit")
        self.formal = bool(settings.get("formal", True))
        self.allow_synthetic = bool(settings.get("allow_synthetic", False))
        self.stage = settings.get("stage", "local-smoke")
        self.source_families = settings.get("source_families")
        self.ordinal_start = settings.get("ordinal_start")
        self.ordinal_stop = settings.get("ordinal_stop")

    def _validate_local_roots(self) -> None:
        repository = REPOSITORY_ROOT.resolve()
        for label, path in (
            ("raw_root", self.raw_root),
            ("cache_root", self.cache_root),
            ("output_root", self.output_root),
        ):
            resolved = path.resolve()
            if resolved == repository or repository in resolved.parents:
                raise ValueError(f"{label} must stay outside the Git repository")

    def _commit(self) -> str:
        if self.formal:
            assert_clean_worktree(REPOSITORY_ROOT)
        commit = _git_head(REPOSITORY_ROOT)
        if self.expected_commit is not None and self.expected_commit != commit:
            raise ValueError("--expected-commit does not equal repository HEAD")
        return commit

    def _policy_cohort(
        self,
        inventory: SourceInventory,
    ) -> tuple[tuple[SceneRecord, ...], tuple[SceneRecord, ...]]:
        candidates = inventory.candidates
        blocked = tuple(
            candidate
            for candidate in candidates
            if SOURCE_POLICY.get(candidate.source_family) != POLICY_ALLOWED
            or candidate.policy_status != POLICY_ALLOWED
        )
        if self.source_families is None:
            requested: set[str] | None = None
        else:
            if (
                not isinstance(self.source_families, (list, tuple))
                or not self.source_families
                or any(family not in SOURCE_POLICY for family in self.source_families)
            ):
                raise ValueError("--source-family contains an unsupported source")
            requested = set(self.source_families)
            blocked_families = sorted(
                family
                for family in requested
                if SOURCE_POLICY.get(family) != POLICY_ALLOWED
            )
            if self.stage != "local-smoke" and blocked_families:
                raise ValueError(
                    "[TASK305_SOURCE_POLICY_BLOCKED] "
                    f"{self.stage} blocks requested source family: "
                    + ", ".join(blocked_families)
                )
        requested_candidates = tuple(
            candidate
            for candidate in candidates
            if requested is None or candidate.source_family in requested
        )
        if requested is not None and not requested_candidates:
            raise ValueError("--source-family matches no frozen ledger candidate")
        if self.stage == "local-smoke":
            return requested_candidates, blocked
        explicitly_blocked = tuple(
            candidate
            for candidate in requested_candidates
            if requested is not None
            and (
                SOURCE_POLICY.get(candidate.source_family) != POLICY_ALLOWED
                or candidate.policy_status != POLICY_ALLOWED
            )
        )
        if explicitly_blocked:
            enforce_source_policy(explicitly_blocked, stage=self.stage)
        eligible = tuple(
            candidate
            for candidate in requested_candidates
            if SOURCE_POLICY.get(candidate.source_family) == POLICY_ALLOWED
            and candidate.policy_status == POLICY_ALLOWED
        )
        if not eligible:
            raise ValueError(
                "[TASK305_SOURCE_POLICY_BLOCKED] no policy-allowed candidate "
                "remains for the requested formal stage"
            )
        return eligible, blocked

    def _selection(
        self,
        candidates: tuple[SceneRecord, ...],
    ) -> tuple[SceneRecord, ...]:
        has_ordinal_range = (
            self.ordinal_start is not None or self.ordinal_stop is not None
        )
        if has_ordinal_range:
            if self.stage != "full":
                raise ValueError(
                    "[TASK305_FULL_SHARD_INVALID] ordinal ranges are allowed only at full"
                )
            if (
                not isinstance(self.ordinal_start, int)
                or isinstance(self.ordinal_start, bool)
                or not isinstance(self.ordinal_stop, int)
                or isinstance(self.ordinal_stop, bool)
                or self.ordinal_start < 0
                or self.ordinal_stop <= self.ordinal_start
            ):
                raise ValueError(
                    "[TASK305_FULL_SHARD_INVALID] require "
                    "0 <= ordinal_start < ordinal_stop"
                )
            selected = tuple(
                candidate
                for candidate in candidates
                if self.ordinal_start <= candidate.ordinal < self.ordinal_stop
            )
            if [candidate.ordinal for candidate in selected] != list(
                range(self.ordinal_start, self.ordinal_stop)
            ):
                raise ValueError(
                    "[TASK305_FULL_SHARD_INVALID] ordinal range is outside "
                    "the Full population"
                )
            return selected
        if self.num_samples is None:
            return candidates
        if self.stage != "local-smoke":
            raise ValueError(
                "[TASK305_COHORT_FROZEN] formal stages use only the explicit "
                "policy-bound cohort; --num-samples is forbidden"
            )
        if (
            not isinstance(self.num_samples, int)
            or isinstance(self.num_samples, bool)
            or self.num_samples < 1
        ):
            raise ValueError("--num-samples must be at least 1")
        if self.num_samples > len(candidates):
            raise ValueError("--num-samples exceeds the policy-eligible cohort")
        return candidates[: self.num_samples]

    def _generate_scene(
        self,
        scene: SceneRecord,
        inventory: SourceInventory,
        resolver: SceneArchiveResolver,
        *,
        commit: str,
    ) -> dict[str, Any]:
        loaded = load_candidate(scene, resolver, config=self.config)
        input_frames = load_rgb_frames(loaded.selected_frame_paths, config=self.config)
        frame_height, frame_width = input_frames[0].shape[:2]
        if (frame_width, frame_height) != (
            scene.content.image_width,
            scene.content.image_height,
        ):
            raise ValueError("decoded source geometry disagrees with source inventory")
        trajectory = project_camera_trajectory(
            loaded.selected_matrices,
            config=self.config,
        )
        viewport = freeze_map_viewport(trajectory.positions, config=self.config)
        target_frames, panel_rect = render_target_frames(
            input_frames,
            trajectory,
            viewport,
            config=self.config,
        )

        self.output_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{scene.sample_id}.", dir=self.output_root)
        )
        destination = self.output_root / scene.sample_id
        try:
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            encode_rgb_frames(
                input_frames,
                input_path,
                fps=self.config.output_fps,
                config=self.config,
            )
            encode_rgb_frames(
                target_frames,
                target_path,
                fps=self.config.output_fps,
                config=self.config,
            )
            input_probe = probe_video(input_path)
            target_probe = probe_video(target_path)
            expected_metadata = _build_metadata(
                scene,
                inventory,
                commit=commit,
                input_probe=input_probe,
                target_probe=target_probe,
                trajectory=trajectory,
                viewport=viewport,
                panel_rect=panel_rect,
                config=self.config,
            )
            (temporary / "prompt.txt").write_text(
                self.config.prompt + "\n",
                encoding="utf-8",
            )
            (temporary / "metadata.json").write_text(
                _json_payload(expected_metadata),
                encoding="utf-8",
            )
            result = _validate_sample(
                temporary,
                expected_metadata=expected_metadata,
                panel_rect=panel_rect,
                config=self.config,
            )
            if destination.exists():
                _compare_existing(destination, temporary)
                result["state"] = "verified-existing"
                shutil.rmtree(temporary)
            else:
                os.replace(temporary, destination)
                result["state"] = "generated"
            if scene.source_family == SOURCE_DL3DV:
                result["source_scene_hash"] = scene.scene_hash
                result["source_batch"] = scene.batch
            elif scene.source_family == SOURCE_TARTANAIR:
                result["source_family"] = scene.source_family
                result["source_logical_id"] = scene.logical_id
            return result
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    def run(self) -> dict[str, Any]:
        self.config.validate()
        self._validate_local_roots()
        enforce_source_policy((), stage=self.stage)
        inventory = load_source_inventory(
            self.source_inventory_path,
            allow_synthetic=self.allow_synthetic,
            config=self.config,
        )
        if self.formal and inventory.development_canary:
            raise ValueError(
                "formal generation cannot use a synthetic canary inventory"
            )
        if not self.formal and not inventory.development_canary:
            raise ValueError(
                "non-formal generation is reserved for synthetic canary testing"
            )
        if inventory.development_canary and self.stage != "local-smoke":
            raise ValueError(
                "[TASK305_DEVELOPMENT_CANARY_BLOCKED] synthetic inventories "
                "may run only at local-smoke"
            )
        policy_record = (
            _verify_source_policy_record(inventory)
            if self.stage != "local-smoke"
            else None
        )
        eligible, blocked = self._policy_cohort(inventory)
        if policy_record is not None:
            eligible = _enforce_formal_source_admission(
                policy_record,
                inventory,
                eligible,
                raw_root=self.raw_root,
                stage=self.stage,
                task_root=TASK_ROOT,
            )
        commit = self._commit()
        selection = self._selection(eligible)
        enforce_source_policy(selection, stage=self.stage)
        resolver = SceneArchiveResolver(
            self.raw_root,
            self.cache_root,
            config=self.config,
        )
        results = [
            self._generate_scene(
                scene,
                inventory,
                resolver,
                commit=commit,
            )
            for scene in selection
        ]
        fingerprints = [result["sample_fingerprint"] for result in results]
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError(
                "generated selection contains duplicate sample fingerprints"
            )
        audit = {
            "schema_version": "task305-generation-audit/1",
            "task": {
                "id": self.config.task_id,
                "name": self.config.task_name,
                "modality": "v2v",
            },
            "formal": self.formal,
            "development_canary": inventory.development_canary,
            "generation_commit": commit,
            "source_inventory_sha256": inventory.inventory_sha256,
            "candidate_count": len(inventory.scenes),
            "selected_sample_count": len(results),
            "states": {
                state: sum(result["state"] == state for result in results)
                for state in ("generated", "verified-existing")
            },
            "results": results,
            "valid": True,
        }
        if (
            inventory.schema_version == "task305-source-inventory/2"
            or self.stage != "local-smoke"
        ):
            allowed = tuple(
                candidate
                for candidate in inventory.candidates
                if SOURCE_POLICY.get(candidate.source_family) == POLICY_ALLOWED
                and candidate.policy_status == POLICY_ALLOWED
            )
            audit["source_policy"] = {
                "stage": self.stage,
                "record_path": inventory.source_policy.get("record_path"),
                "record_sha256": inventory.source_policy.get("record_sha256"),
                "policy_digest": inventory.source_policy.get("record_sha256"),
                "full_candidate_count": len(inventory.candidates),
                "full_candidate_digest": _candidate_digest(inventory.candidates),
                "allowed_candidate_count": len(allowed),
                "allowed_candidate_digest": _candidate_digest(allowed),
                "eligible_candidate_count": len(eligible),
                "eligible_candidate_digest": _candidate_digest(eligible),
                "included_candidate_count": len(selection),
                "included_candidate_digest": _candidate_digest(selection),
                "blocked_candidate_count": len(blocked),
                "blocked_candidate_digest": _candidate_digest(blocked),
            }
            if self.stage == "full":
                complete = selection == eligible
                audit["source_policy"].update(
                    {
                        "execution_scope": (
                            "full_population" if complete else "full_ordinal_shard"
                        ),
                        "full_population_complete": complete,
                        "ordinal_start": selection[0].ordinal,
                        "ordinal_stop": selection[-1].ordinal + 1,
                    }
                )
        return audit
