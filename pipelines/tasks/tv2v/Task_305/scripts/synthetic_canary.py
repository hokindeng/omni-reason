#!/usr/bin/env python3
"""Build and run a local-only synthetic Task 305 contract canary."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import src.pipeline.pipeline as pipeline_module
from src.pipeline import TaskPipeline
from src.pipeline.config import DEFAULT_CONFIG
from src.pipeline.intake import (
    _validate_resolution_geometry,
    build_formal_source_inventory,
)
from src.pipeline.pipeline import (
    _candidate_digest,
    _enforce_formal_source_admission,
    _source_policy_projection_digest,
)
from src.pipeline.source import (
    GROUP_SPLIT_SCHEMA,
    MIXED_SELECTION_POLICY,
    POLICY_ALLOWED,
    POLICY_BLOCKED,
    SOURCE_DL3DV,
    SOURCE_ORDER,
    SOURCE_POLICY_SCHEMA,
    SOURCE_TARTANAIR,
    TARTANAIR_DATA_REVISION,
    TARTANAIR_MANIFEST_BYTES,
    TARTANAIR_MANIFEST_LINE_COUNT,
    TARTANAIR_MANIFEST_RAW_RELATIVE_PATH,
    TARTANAIR_MANIFEST_SHA256,
    TARTANAIR_MANIFEST_URI,
    SceneArchiveResolver,
    canonical_group_split,
    canonical_json,
    enforce_source_policy,
    load_candidate,
    load_scene,
    mixed_candidate_sort_key,
    parse_mixed_source_inventory,
    parse_source_inventory,
    parse_tartanair_raw_receipt,
    seal_inventory,
    seal_mixed_inventory,
)
from src.pipeline.tartanair import (
    inspect_tartanair_scene,
    tartanair_pose_to_canonical_c2w,
)
from src.pipeline.trajectory import select_best_window_start

SYNTHETIC_SCENE_HASH = hashlib.sha256(b"task305-synthetic-scene-v1").hexdigest()


def run_resolution_geometry_negative_canary() -> dict:
    cases = [
        (
            {"w": 2560, "h": 1920},
            PurePosixPath("images"),
            "480P",
            "unscaled-image-directory",
        ),
        (
            {"w": 320, "h": 240},
            PurePosixPath("images_8"),
            "480P",
            "unscaled-declared-geometry",
        ),
        (
            {"w": 1280, "h": 960},
            PurePosixPath("images_8"),
            "960P",
            "wrong-resolution-directory",
        ),
    ]
    rejected: list[str] = []
    for transforms, image_directory, resolution, label in cases:
        try:
            _validate_resolution_geometry(
                transforms,
                image_directory,
                320,
                240,
                resolution=resolution,
            )
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError(
                f"resolution geometry canary unexpectedly accepted {label}"
            )
    return {"status": "passed", "rejected_case_count": len(rejected)}


def write_new_or_same(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing to write through a canary symlink: {path}")
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(
                f"refusing to overwrite different canary input: {path}"
            )
        return
    with path.open("xb") as handle:
        handle.write(payload)


def camera_pose(frame_index: int) -> list[list[float]]:
    if frame_index < 60:
        step = frame_index
        x = 0.00005 * step
        y = 0.00002 * math.sin(step / 8.0)
        yaw = 0.02 * math.sin(step / 20.0)
    else:
        step = frame_index - 60
        x = 0.003 + 0.025 * step
        y = 0.35 * math.sin(step / 12.0)
        yaw = 0.55 * math.sin(step / 24.0)
    forward = np.asarray([math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up)
    back = -forward
    rotation = np.column_stack([right, up, back])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray([x, y, 1.6 + 0.02 * math.sin(frame_index / 11.0)])
    return pose.tolist()


def synthetic_png(frame_index: int, *, width: int = 320, height: int = 240) -> bytes:
    x = np.arange(width, dtype=np.uint16)[None, :]
    y = np.arange(height, dtype=np.uint16)[:, None]
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = (x + 2 * frame_index) % 256
    frame[:, :, 1] = (y + 3 * frame_index) % 256
    frame[:, :, 2] = ((x // 2 + y // 2 + frame_index) % 256).astype(np.uint8)
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image)
    left = 20 + (frame_index * 3) % 110
    top = 35 + int(10 * math.sin(frame_index / 9.0))
    draw.rectangle([left, top, left + 42, top + 28], fill=(242, 242, 242))
    draw.ellipse([65, 150, 105, 190], fill=(30, 80, 210))
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=False, compress_level=6)
    return output.getvalue()


def zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def build_archive() -> tuple[
    bytes,
    bytes,
    list[list[list[float]]],
    list[str],
    list[bytes],
]:
    matrices = [camera_pose(index) for index in range(120)]
    declared_frame_paths = [f"images/frame_{index:05d}.png" for index in range(120)]
    resolved_frame_paths = [f"images_8/frame_{index:05d}.png" for index in range(120)]
    frame_payloads = [synthetic_png(index) for index in range(120)]
    transforms = {
        "camera_model": "OPENCV",
        "w": 2560,
        "h": 1920,
        "frames": [
            {"file_path": path, "transform_matrix": matrix}
            for path, matrix in zip(declared_frame_paths, matrices, strict=True)
        ],
    }
    transforms_bytes = (
        json.dumps(
            transforms, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    ).encode("utf-8")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as bundle:
        bundle.writestr(
            zip_info(f"{SYNTHETIC_SCENE_HASH}/transforms.json"), transforms_bytes
        )
        for path, payload in zip(resolved_frame_paths, frame_payloads, strict=True):
            bundle.writestr(zip_info(f"{SYNTHETIC_SCENE_HASH}/{path}"), payload)
    return (
        output.getvalue(),
        transforms_bytes,
        matrices,
        resolved_frame_paths,
        frame_payloads,
    )


def build_inventory(
    archive_bytes: bytes,
    transforms_bytes: bytes,
    matrices: list[list[list[float]]],
    frame_paths: list[str],
    frame_payloads: list[bytes],
) -> dict:
    scene_hash = SYNTHETIC_SCENE_HASH
    window_start = select_best_window_start(
        [np.asarray(matrix, dtype=np.float64) for matrix in matrices]
    )
    if window_start != 60:
        raise ValueError(
            "synthetic canary no longer exercises the expected window-selection branch"
        )
    selected_paths_sha256 = hashlib.sha256(
        canonical_json(frame_paths[window_start : window_start + 60]).encode("utf-8")
    ).hexdigest()
    selected_content = hashlib.sha256()
    for path, payload in zip(
        frame_paths[window_start : window_start + 60],
        frame_payloads[window_start : window_start + 60],
        strict=True,
    ):
        encoded_path = path.encode("utf-8")
        selected_content.update(len(encoded_path).to_bytes(4, "big"))
        selected_content.update(encoded_path)
        selected_content.update(len(payload).to_bytes(8, "big"))
        selected_content.update(payload)
    draft = {
        "schema_version": "task305-source-inventory/1",
        "source_mode": "synthetic-canary",
        "dataset": "DL3DV-10K",
        "dataset_repository_revision": DEFAULT_CONFIG.source_repository_revision,
        "official_manifest": {
            "uri": "generator://task305-synthetic-canary/manifest",
            "row_count": 1,
            "sha256": DEFAULT_CONFIG.official_manifest_sha256,
        },
        "resolution": "SYNTHETIC",
        "raw_s3_prefix": "generator://task305-synthetic-canary/raw/",
        "selection": {
            "policy": (
                "one_scene_one_sample; maximum_planar_path_length_among_nonoverlapping_"
                "60_frame_windows; earliest_start_tie"
            ),
            "scene_count": 1,
        },
        "scenes": [
            {
                "ordinal": 0,
                "batch": "1K",
                "scene_hash": scene_hash,
                "split": "synthetic-canary",
                "archive": {
                    "uri": f"generator://task305-synthetic-canary/{scene_hash}.zip",
                    "version_id": "synthetic-v1",
                    "bytes": len(archive_bytes),
                    "sha256": hashlib.sha256(archive_bytes).hexdigest(),
                    "relative_path": f"archives/1K/{scene_hash}.zip",
                },
                "content": {
                    "scene_root": scene_hash,
                    "transforms_path": "transforms.json",
                    "transforms_sha256": hashlib.sha256(transforms_bytes).hexdigest(),
                    "image_directory": "images_8",
                    "image_width": 320,
                    "image_height": 240,
                    "source_frame_count": 120,
                    "window_start": window_start,
                    "window_frame_count": 60,
                    "selected_frame_paths_sha256": selected_paths_sha256,
                    "selected_frame_content_sha256": selected_content.hexdigest(),
                },
            }
        ],
        "inventory_sha256": "",
    }
    return seal_inventory(draft)


def _expect_value_error(callable_value, *, label: str) -> None:
    try:
        callable_value()
    except ValueError:
        return
    raise ValueError(f"negative canary unexpectedly accepted {label}")


def _expect_value_error_contains(
    callable_value,
    *,
    label: str,
    expected: str,
) -> None:
    try:
        callable_value()
    except ValueError as error:
        if expected not in str(error):
            raise ValueError(
                f"negative canary {label} returned the wrong error: {error}"
            ) from error
        return
    raise ValueError(f"negative canary unexpectedly accepted {label}")


def run_tartanair_provenance_negative_canary() -> dict:
    official_path = "ArchVizTinyHouseNight/Data_hard/image_lcam_front.zip"
    manifest_row = f"{official_path} 0.215543414 G"
    relative_path = f"archives/{SOURCE_TARTANAIR}/{official_path}"
    receipt = {
        "schema_version": "task305-tartanair-raw-receipt/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "dataset_revision": TARTANAIR_DATA_REVISION,
        "official_manifest": {
            "uri": TARTANAIR_MANIFEST_URI,
            "bytes": TARTANAIR_MANIFEST_BYTES,
            "line_count": TARTANAIR_MANIFEST_LINE_COUNT,
            "sha256": TARTANAIR_MANIFEST_SHA256,
            "raw_uri": (
                DEFAULT_CONFIG.raw_s3_prefix
                + TARTANAIR_MANIFEST_RAW_RELATIVE_PATH.as_posix()
            ),
            "raw_version_id": "synthetic-immutable-manifest-version-id",
            "raw_relative_path": TARTANAIR_MANIFEST_RAW_RELATIVE_PATH.as_posix(),
            "line_number": 1104,
            "row": manifest_row,
            "row_sha256": hashlib.sha256(
                (manifest_row + "\n").encode("utf-8")
            ).hexdigest(),
        },
        "archive": {
            "official_path": official_path,
            "uri": DEFAULT_CONFIG.raw_s3_prefix + relative_path,
            "version_id": "synthetic-immutable-version-id",
            "bytes": 215543414,
            "sha256": "4ff2c06326fd7359c58c882e2047c2de3bf884456e7ca3f40359bf97d74b5ea1",
            "relative_path": relative_path,
        },
        "status": "PASS",
    }
    parse_tartanair_raw_receipt(receipt)
    wrong_revision = json.loads(json.dumps(receipt))
    wrong_revision["dataset_revision"] = "a" * 40
    _expect_value_error(
        lambda: parse_tartanair_raw_receipt(wrong_revision),
        label="unfrozen-tartanair-revision",
    )
    empty_version = json.loads(json.dumps(receipt))
    empty_version["archive"]["version_id"] = ""
    _expect_value_error(
        lambda: parse_tartanair_raw_receipt(empty_version),
        label="missing-raw-version-id",
    )
    wrong_row = json.loads(json.dumps(receipt))
    wrong_row["official_manifest"]["row"] = (
        "ArchVizTinyHouseNight/Data_easy/image_lcam_front.zip 0.215543414 G"
    )
    wrong_row["official_manifest"]["row_sha256"] = hashlib.sha256(
        (wrong_row["official_manifest"]["row"] + "\n").encode("utf-8")
    ).hexdigest()
    _expect_value_error(
        lambda: parse_tartanair_raw_receipt(wrong_row),
        label="archive-outside-official-manifest-row",
    )
    return {"status": "passed", "rejected_case_count": 3}


def _mixed_content_from_v1(content: dict) -> dict:
    return {
        "scene_root": content["scene_root"],
        "pose_path": content["transforms_path"],
        "pose_sha256": content["transforms_sha256"],
        "pose_format": "nerfstudio-transforms-json",
        "pose_conversion": "identity-opengl-c2w-z-up/v1",
        "image_directory": content["image_directory"],
        "camera_name": "source-camera",
        "image_width": content["image_width"],
        "image_height": content["image_height"],
        "source_frame_count": content["source_frame_count"],
        "window_start": content["window_start"],
        "window_frame_count": content["window_frame_count"],
        "selected_frame_paths_sha256": content["selected_frame_paths_sha256"],
        "selected_frame_content_sha256": content["selected_frame_content_sha256"],
    }


def _local_admission(
    label: str,
    content: dict,
    *,
    source_family: str,
) -> dict:
    def reference(kind: str) -> dict[str, str]:
        payload = f"task305:{label}:{kind}:local-smoke-only".encode()
        return {
            "record_path": f"generator://task305/{label}/{kind}",
            "record_sha256": hashlib.sha256(payload).hexdigest(),
        }

    if source_family == SOURCE_TARTANAIR:
        license_name = "CC BY 4.0"
        license_url = "https://creativecommons.org/licenses/by/4.0/"
        source_url = "https://tartanair.org/"
        conflict = True
    else:
        license_name = "CC BY-NC 4.0"
        license_url = "https://creativecommons.org/licenses/by-nc/4.0/"
        source_url = "https://github.com/DL3DV-10K/Dataset"
        conflict = False
    return {
        "status": "local-smoke-only",
        "raw_receipt": reference("raw-receipt"),
        "privacy": {
            "status": "LOCAL_SMOKE_ONLY",
            **reference("privacy"),
            "frames_screened": content["window_frame_count"],
            "selected_frame_content_sha256": content["selected_frame_content_sha256"],
        },
        "attribution": {
            "status": "LOCAL_SMOKE_ONLY",
            **reference("attribution"),
            "license": license_name,
            "license_url": license_url,
            "source_url": source_url,
            "modification_notice": "Synthetic local-smoke output is modified.",
            "no_endorsement_notice": "No source endorsement is claimed.",
            "metadata_conflict_disclosed": conflict,
        },
    }


def run_positive_cohort_canary(
    work_root: Path,
    parsed_inventory,
) -> dict:
    task_root = work_root / "positive-formal-task"
    (task_root / "eval").mkdir(parents=True, exist_ok=True)
    base = parsed_inventory.candidates[0]
    candidates = []
    admission_rows = []
    for ordinal in range(6):
        environment = f"CanaryEnvironment{ordinal:02d}"
        logical_id = f"{environment}/Data_easy/P000/lcam_front"

        def reference(kind: str, candidate_ordinal: int = ordinal) -> dict[str, str]:
            return {
                "record_path": (f"eval/candidate-{candidate_ordinal:02d}-{kind}.json"),
                "record_sha256": hashlib.sha256(
                    f"positive-cohort:{candidate_ordinal}:{kind}".encode()
                ).hexdigest(),
            }

        raw_reference = reference("raw")
        privacy_reference = reference("privacy")
        attribution_reference = reference("attribution")
        admission = {
            "status": "source-evidence-pass",
            "raw_receipt": raw_reference,
            "privacy": {
                "status": "PASS",
                **privacy_reference,
                "frames_screened": base.content.window_frame_count,
                "selected_frame_content_sha256": (
                    base.content.selected_frame_content_sha256
                ),
            },
            "attribution": {
                "status": "PASS",
                **attribution_reference,
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "source_url": "https://tartanair.org/",
                "modification_notice": "Positive cohort canary output is modified.",
                "no_endorsement_notice": "No source endorsement is claimed.",
                "metadata_conflict_disclosed": True,
            },
        }
        candidates.append(
            replace(
                base,
                ordinal=ordinal,
                logical_id=logical_id,
                group_id=environment,
                batch="Data_easy",
                scene_hash=hashlib.sha256(logical_id.encode()).hexdigest(),
                split=canonical_group_split(SOURCE_TARTANAIR, environment),
                dataset_repository_revision=TARTANAIR_DATA_REVISION,
                admission=admission,
                archive=replace(
                    base.archive,
                    uri=(
                        DEFAULT_CONFIG.raw_s3_prefix
                        + base.archive.relative_path.as_posix()
                    ),
                ),
                content=replace(
                    base.content,
                    scene_root=Path(environment, "Data_easy", "P000"),
                ),
            )
        )
        admission_rows.append(
            {
                "logical_id": logical_id,
                "raw_receipt": raw_reference,
                "privacy": privacy_reference,
                "attribution": attribution_reference,
            }
        )
    admission_manifest = {
        "schema_version": "task305-tartanair-admission-manifest/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "candidates": admission_rows,
    }
    admission_payload = (
        json.dumps(admission_manifest, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    admission_path = task_root / "eval/positive-admission-manifest.json"
    write_new_or_same(admission_path, admission_payload)
    admission_reference = {
        "record_path": "eval/positive-admission-manifest.json",
        "record_sha256": hashlib.sha256(admission_payload).hexdigest(),
    }

    policy_path = PIPELINE_ROOT / "core/2026-08-24_source-policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["gate_b"]["current_eligible_sample_count"] = 6
    policy["gate_b"]["current_eligible_ordinals"] = list(range(6))
    policy["sources"][SOURCE_TARTANAIR]["gate_b_status"] = "eligible"
    policy["gate_b"]["cohort_record"] = {
        "status": "PASS",
        "record_path": "eval/positive-cohort.json",
        "record_sha256": "0" * 64,
    }
    projection_before = _source_policy_projection_digest(policy)
    candidate_tuple = tuple(candidates)
    cohort_record = {
        "schema_version": "task305-gate-b-cohort/1",
        "task_id": "Task_305",
        "source_policy_projection_sha256": projection_before,
        "full_candidate_count": len(candidate_tuple),
        "full_candidate_digest": _candidate_digest(candidate_tuple),
        "included_ordinals": list(range(6)),
        "included_candidate_digest": _candidate_digest(candidate_tuple),
        "risk_strata": [
            {
                "ordinal": ordinal,
                "justification": f"positive formal cohort canary stratum {ordinal}",
            }
            for ordinal in range(6)
        ],
        "status": "PASS",
    }
    cohort_payload = (
        json.dumps(cohort_record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    cohort_path = task_root / "eval/positive-cohort.json"
    write_new_or_same(cohort_path, cohort_payload)
    policy["gate_b"]["cohort_record"]["record_sha256"] = hashlib.sha256(
        cohort_payload
    ).hexdigest()
    projection_after = _source_policy_projection_digest(policy)
    if projection_before != projection_after:
        raise ValueError("cohort SHA reintroduced a source-policy hash cycle")

    policy_payload = (
        json.dumps(policy, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    inventory = replace(
        parsed_inventory,
        source_mode="formal",
        scenes=candidate_tuple,
        inventory_sha256=hashlib.sha256(b"positive-formal-inventory").hexdigest(),
        source_policy={
            "schema_version": SOURCE_POLICY_SCHEMA,
            "record_path": "core/positive-policy.json",
            "record_sha256": hashlib.sha256(policy_payload).hexdigest(),
            SOURCE_TARTANAIR: POLICY_ALLOWED,
            SOURCE_DL3DV: POLICY_ALLOWED,
        },
        selection={
            "policy": MIXED_SELECTION_POLICY,
            "split_schema": GROUP_SPLIT_SCHEMA,
            "candidate_count": 6,
            "admission_manifest": admission_reference,
            "formal_cohort_ordinals": list(range(6)),
            "cohort_record": dict(policy["gate_b"]["cohort_record"]),
        },
    )
    verified: list[int] = []

    def candidate_verifier(candidate, **_kwargs):
        verified.append(candidate.ordinal)
        return {}

    selected = _enforce_formal_source_admission(
        policy,
        inventory,
        candidate_tuple,
        raw_root=work_root / "positive-formal-raw",
        task_root=task_root,
        candidate_admission_verifier=candidate_verifier,
    )
    if selected != candidate_tuple or verified != list(range(6)):
        raise ValueError("positive formal cohort admission did not select all ordinals")

    policy_record_path = task_root / "core/2026-08-24_source-policy.json"
    write_new_or_same(policy_record_path, policy_payload)
    authorization_relative = Path(policy["publication_authorization"]["record_path"])
    write_new_or_same(
        task_root / authorization_relative,
        (PIPELINE_ROOT / authorization_relative).read_bytes(),
    )

    def candidate_value(candidate) -> dict:
        return {
            "ordinal": candidate.ordinal,
            "source_family": candidate.source_family,
            "logical_id": candidate.logical_id,
            "group_id": candidate.group_id,
            "split": candidate.split,
            "policy_status": candidate.policy_status,
            "dataset": candidate.dataset,
            "dataset_repository_revision": candidate.dataset_repository_revision,
            "admission": candidate.admission,
            "archive": {
                **candidate.archive.metadata_dict(),
                "relative_path": candidate.archive.relative_path.as_posix(),
            },
            "content": {
                "scene_root": candidate.content.scene_root.as_posix(),
                "pose_path": candidate.content.transforms_path.as_posix(),
                "pose_sha256": candidate.content.transforms_sha256,
                "pose_format": candidate.content.pose_format,
                "pose_conversion": candidate.content.pose_conversion,
                "image_directory": candidate.content.image_directory.as_posix(),
                "camera_name": candidate.content.camera_name,
                "image_width": candidate.content.image_width,
                "image_height": candidate.content.image_height,
                "source_frame_count": candidate.content.source_frame_count,
                "window_start": candidate.content.window_start,
                "window_frame_count": candidate.content.window_frame_count,
                "selected_frame_paths_sha256": (
                    candidate.content.selected_frame_paths_sha256
                ),
                "selected_frame_content_sha256": (
                    candidate.content.selected_frame_content_sha256
                ),
            },
        }

    formal_candidates = [candidate_value(candidate) for candidate in candidate_tuple]
    for row in formal_candidates:
        row["archive"]["uri"] = (
            DEFAULT_CONFIG.raw_s3_prefix + row["archive"]["relative_path"]
        )
    formal_draft = {
        "schema_version": "task305-source-inventory/2",
        "source_mode": "formal",
        "source_order": list(SOURCE_ORDER),
        "source_policy": {
            "schema_version": SOURCE_POLICY_SCHEMA,
            "record_path": "core/2026-08-24_source-policy.json",
            "record_sha256": hashlib.sha256(policy_payload).hexdigest(),
            SOURCE_TARTANAIR: POLICY_ALLOWED,
            SOURCE_DL3DV: POLICY_ALLOWED,
        },
        "selection": dict(inventory.selection),
        "candidates": formal_candidates,
        "inventory_sha256": "",
    }
    formal_inventory = seal_mixed_inventory(formal_draft)
    formal_inventory_path = task_root / "positive-source-inventory.json"
    write_new_or_same(
        formal_inventory_path,
        (
            json.dumps(
                formal_inventory,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8"),
    )

    class PositiveAdmissionReached(RuntimeError):
        pass

    class PositiveRunPipeline(TaskPipeline):
        def _commit(self) -> str:
            raise PositiveAdmissionReached

    run_verified: list[int] = []

    def run_candidate_verifier(candidate, **_kwargs):
        run_verified.append(candidate.ordinal)
        return {}

    original_task_root = pipeline_module.TASK_ROOT
    original_verifier = pipeline_module.verify_tartanair_candidate_admission
    reached_commit = False
    try:
        pipeline_module.TASK_ROOT = task_root
        pipeline_module.verify_tartanair_candidate_admission = run_candidate_verifier
        try:
            PositiveRunPipeline(
                {
                    "raw_root": work_root / "positive-formal-raw",
                    "cache_root": work_root / "positive-formal-cache",
                    "source_inventory": formal_inventory_path,
                    "output_root": work_root / "positive-formal-output",
                    "formal": True,
                    "allow_synthetic": False,
                    "stage": "gate-b",
                    "source_families": [SOURCE_TARTANAIR],
                }
            ).run()
        except PositiveAdmissionReached:
            reached_commit = True
    finally:
        pipeline_module.TASK_ROOT = original_task_root
        pipeline_module.verify_tartanair_candidate_admission = original_verifier
    if not reached_commit or run_verified != list(range(6)):
        raise ValueError("TaskPipeline.run did not traverse positive formal admission")
    _expect_value_error_contains(
        lambda: TaskPipeline({"stage": "gate-b", "num_samples": 1})._selection(
            selected
        ),
        label="formal-num-samples-convenience-selection",
        expected="[TASK305_COHORT_FROZEN]",
    )
    return {
        "status": "passed",
        "selected_ordinals": [candidate.ordinal for candidate in selected],
        "policy_projection_stable_after_cohort_sha": True,
        "task_pipeline_run_reached_post_admission_commit_boundary": True,
        "formal_num_samples_rejected": True,
    }


def run_dual_source_canary(
    work_root: Path,
    dl3dv_inventory: dict,
) -> dict:
    logical_id = "ArchVizTinyHouseNight/Data_hard/P001/lcam_front"
    environment = logical_id.split("/", 1)[0]
    fixture_root = (
        work_root / "tartanair-fixture" / "ArchVizTinyHouseNight" / "Data_hard" / "P001"
    )
    pose_rows = [
        (
            0.025 * index,
            0.15 * math.sin(index / 9.0),
            -1.6,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        for index in range(65)
    ]
    pose_bytes = (
        "\n".join(" ".join(f"{value:.12f}" for value in row) for row in pose_rows)
        + "\n"
    ).encode("utf-8")
    write_new_or_same(fixture_root / "pose_lcam_front.txt", pose_bytes)
    image_payloads: list[tuple[str, bytes]] = []
    for index in range(65):
        name = f"{index:06d}_lcam_front.png"
        payload = synthetic_png(index, width=640, height=640)
        write_new_or_same(fixture_root / "image_lcam_front" / name, payload)
        image_payloads.append((name, payload))

    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as bundle:
        # Deliberately reverse the image member order: adapter pairing must use
        # numeric frame IDs, never ZIP member order.
        for name, payload in reversed(image_payloads):
            bundle.writestr(
                zip_info(
                    f"ArchVizTinyHouseNight/Data_hard/P001/image_lcam_front/{name}"
                ),
                payload,
            )
        bundle.writestr(
            zip_info("ArchVizTinyHouseNight/Data_hard/P001/pose_lcam_front.txt"),
            pose_bytes,
        )
    tartanair_archive = archive_buffer.getvalue()
    tartanair_content = inspect_tartanair_scene(
        fixture_root,
        logical_id=logical_id,
    )
    if (
        tartanair_content["source_frame_count"] != 65
        or tartanair_content["window_start"] != 0
    ):
        raise ValueError("TartanAir 65-frame pairing/window canary failed")

    identity = tartanair_pose_to_canonical_c2w([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    expected_rotation = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    if not np.array_equal(identity[:3, :3], expected_rotation):
        raise ValueError("TartanAir basis-vector conversion is incorrect")
    if not np.array_equal(identity[:3, 3], np.asarray([2.0, 1.0, -3.0])):
        raise ValueError("TartanAir NED-to-ENU translation is incorrect")
    quaternion = np.asarray([0.2, -0.3, 0.1, 0.92736184955])
    quaternion /= np.linalg.norm(quaternion)
    positive = tartanair_pose_to_canonical_c2w([0.0, 0.0, 0.0, *quaternion])
    negative = tartanair_pose_to_canonical_c2w([0.0, 0.0, 0.0, *-quaternion])
    if not np.array_equal(positive, negative):
        raise ValueError("q and -q must yield byte-identical canonical matrices")
    bad_quaternions = (
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, float("nan"), 1.0],
    )
    for index, bad in enumerate(bad_quaternions):
        _expect_value_error(
            lambda bad=bad: tartanair_pose_to_canonical_c2w([0.0, 0.0, 0.0, *bad]),
            label=f"bad-quaternion-{index}",
        )

    raw_root = work_root / "raw"
    tartanair_relative = Path(
        "archives/tartanair_v2/ArchVizTinyHouseNight/Data_hard/image_lcam_front.zip"
    )
    write_new_or_same(raw_root / tartanair_relative, tartanair_archive)
    dl3dv = dl3dv_inventory["scenes"][0]
    policy_path = PIPELINE_ROOT / "core/2026-08-24_source-policy.json"
    if not policy_path.is_file():
        raise ValueError("dual-source canary requires the checked-in source policy")
    draft = {
        "schema_version": "task305-source-inventory/2",
        "source_mode": "synthetic-canary",
        "source_order": list(SOURCE_ORDER),
        "source_policy": {
            "schema_version": SOURCE_POLICY_SCHEMA,
            "record_path": "core/2026-08-24_source-policy.json",
            "record_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            SOURCE_TARTANAIR: POLICY_ALLOWED,
            SOURCE_DL3DV: POLICY_ALLOWED,
        },
        "selection": {
            "policy": MIXED_SELECTION_POLICY,
            "split_schema": GROUP_SPLIT_SCHEMA,
            "candidate_count": 2,
            "admission_manifest": {
                "record_path": "generator://task305/admission-manifest/local-smoke",
                "record_sha256": hashlib.sha256(
                    b"task305:admission-manifest:local-smoke"
                ).hexdigest(),
            },
            "formal_cohort_ordinals": [],
            "cohort_record": {
                "status": "LOCAL_SMOKE_ONLY",
                "record_path": "generator://task305/cohort/local-smoke-only",
                "record_sha256": hashlib.sha256(
                    b"task305:cohort:local-smoke-only"
                ).hexdigest(),
            },
        },
        "candidates": [
            {
                "ordinal": 0,
                "source_family": SOURCE_TARTANAIR,
                "logical_id": logical_id,
                "group_id": environment,
                "split": canonical_group_split(SOURCE_TARTANAIR, environment),
                "policy_status": POLICY_ALLOWED,
                "dataset": "TartanAir V2",
                "dataset_repository_revision": hashlib.sha256(
                    b"task305-synthetic-tartanair-revision"
                ).hexdigest()[:40],
                "admission": _local_admission(
                    "tartanair",
                    tartanair_content,
                    source_family=SOURCE_TARTANAIR,
                ),
                "archive": {
                    "uri": "generator://task305-tartanair/image_lcam_front.zip",
                    "version_id": "synthetic-tartanair-v1",
                    "bytes": len(tartanair_archive),
                    "sha256": hashlib.sha256(tartanair_archive).hexdigest(),
                    "relative_path": tartanair_relative.as_posix(),
                },
                "content": tartanair_content,
            },
            {
                "ordinal": 1,
                "source_family": SOURCE_DL3DV,
                "logical_id": f"{dl3dv['batch']}/{dl3dv['scene_hash']}",
                "group_id": dl3dv["scene_hash"],
                "split": canonical_group_split(SOURCE_DL3DV, dl3dv["scene_hash"]),
                "policy_status": POLICY_ALLOWED,
                "dataset": "DL3DV-10K",
                "dataset_repository_revision": (
                    DEFAULT_CONFIG.source_repository_revision
                ),
                "admission": _local_admission(
                    "dl3dv",
                    _mixed_content_from_v1(dl3dv["content"]),
                    source_family=SOURCE_DL3DV,
                ),
                "archive": dict(dl3dv["archive"]),
                "content": _mixed_content_from_v1(dl3dv["content"]),
            },
        ],
        "inventory_sha256": "",
    }
    mixed = seal_mixed_inventory(draft)
    parsed = parse_mixed_source_inventory(mixed, allow_synthetic=True)
    positive_cohort_result = run_positive_cohort_canary(work_root, parsed)
    if [candidate.sample_id for candidate in parsed.candidates] != [
        "Task_305_camera_egomotion_trajectory_visualization_000000000",
        "Task_305_camera_egomotion_trajectory_visualization_000000001",
    ]:
        raise ValueError("mixed source global ordinals/sample IDs are unstable")
    native_order_probe = [
        (SOURCE_DL3DV, f"2K/{'2' * 64}"),
        (SOURCE_TARTANAIR, "Office/Data_hard/P010/lcam_front"),
        (SOURCE_TARTANAIR, "Office/Data_easy/P002/lcam_front"),
        (SOURCE_DL3DV, f"1K/{'f' * 64}"),
    ]
    observed_order = sorted(
        native_order_probe,
        key=lambda item: mixed_candidate_sort_key(*item),
    )
    expected_order = [
        (SOURCE_TARTANAIR, "Office/Data_easy/P002/lcam_front"),
        (SOURCE_TARTANAIR, "Office/Data_hard/P010/lcam_front"),
        (SOURCE_DL3DV, f"1K/{'f' * 64}"),
        (SOURCE_DL3DV, f"2K/{'2' * 64}"),
    ]
    if observed_order != expected_order:
        raise ValueError("mixed source native ordering is unstable")
    enforce_source_policy(parsed.candidates, stage="gate-b")
    enforce_source_policy(parsed.candidates, stage="publication")
    tampered = json.loads(json.dumps(mixed))
    tampered["candidates"][1]["policy_status"] = POLICY_BLOCKED
    tampered = seal_mixed_inventory(tampered)
    _expect_value_error(
        lambda: parse_mixed_source_inventory(tampered, allow_synthetic=True),
        label="untrusted-dl3dv-policy-downgrade",
    )
    automatic_pipeline = TaskPipeline(
        {
            "stage": "gate-b",
            "formal": False,
            "allow_synthetic": True,
        }
    )
    eligible, blocked = automatic_pipeline._policy_cohort(parsed)
    if eligible != parsed.candidates or blocked:
        raise ValueError("Gate B did not preserve both public-review sources")
    explicit_dl3dv_pipeline = TaskPipeline(
        {
            "stage": "gate-b",
            "source_families": [SOURCE_DL3DV],
            "formal": False,
            "allow_synthetic": True,
        }
    )
    dl3dv_only, dl3dv_blocked = explicit_dl3dv_pipeline._policy_cohort(parsed)
    if dl3dv_only != (parsed.candidates[1],) or dl3dv_blocked:
        raise ValueError("explicit DL3DV source filter did not remain policy-allowed")
    loaded = load_candidate(
        parsed.candidates[0],
        SceneArchiveResolver(raw_root, work_root / "tartanair-cache"),
    )
    if len(loaded.frame_paths) != 65 or len(loaded.selected_frame_paths) != 60:
        raise ValueError("TartanAir archive adapter did not preserve 65/60 pairing")
    tamper_root = Path(tempfile.mkdtemp(prefix="task305-cache-tamper-", dir=work_root))
    try:
        tamper_resolver = SceneArchiveResolver(raw_root, tamper_root / "cache")
        tamper_scene_root = tamper_resolver.resolve_scene_root(parsed.candidates[0])
        tampered_frame = (
            tamper_scene_root
            / parsed.candidates[0].content.image_directory
            / "000000_lcam_front.png"
        )
        tampered_payload = bytearray(tampered_frame.read_bytes())
        tampered_payload[-1] ^= 0x01
        tampered_frame.write_bytes(tampered_payload)
        _expect_value_error_contains(
            lambda: tamper_resolver.resolve_scene_root(parsed.candidates[0]),
            label="modified-extraction-cache",
            expected="scene cache content differs from source ZIP",
        )
    finally:
        shutil.rmtree(tamper_root)

    mixed_path = work_root / "dual-source" / "source_inventory.json"
    write_new_or_same(
        mixed_path,
        (
            json.dumps(mixed, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8"),
    )
    v2_result = TaskPipeline(
        {
            "raw_root": raw_root,
            "cache_root": work_root / "tartanair-cache",
            "source_inventory": mixed_path,
            "output_root": work_root / "v2-output",
            "num_samples": 1,
            "formal": False,
            "allow_synthetic": True,
            "stage": "local-smoke",
            "source_families": [SOURCE_TARTANAIR],
        }
    ).run()
    v2_metadata = json.loads(
        (
            work_root / "v2-output" / parsed.candidates[0].sample_id / "metadata.json"
        ).read_text(encoding="utf-8")
    )
    if (
        v2_metadata["optional"]["source_release"]["candidate_admission"]
        != parsed.candidates[0].admission
    ):
        raise ValueError("v2 Metadata does not bind candidate admission evidence")

    evidence_sha = hashlib.sha256(
        (PIPELINE_ROOT / "eval/EVAL.md").read_bytes()
    ).hexdigest()
    evidence_reference = {
        "record_path": "eval/EVAL.md",
        "record_sha256": evidence_sha,
    }
    formal_admission = {
        "status": "source-evidence-pass",
        "raw_receipt": dict(evidence_reference),
        "privacy": {
            "status": "PASS",
            **evidence_reference,
            "frames_screened": tartanair_content["window_frame_count"],
            "selected_frame_content_sha256": tartanair_content[
                "selected_frame_content_sha256"
            ],
        },
        "attribution": {
            "status": "PASS",
            **evidence_reference,
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_url": "https://tartanair.org/",
            "modification_notice": "Formal-fixture output would be modified.",
            "no_endorsement_notice": "No source endorsement is claimed.",
            "metadata_conflict_disclosed": True,
        },
    }
    formal_draft = json.loads(json.dumps(mixed))
    formal_draft["source_mode"] = "formal"
    formal_draft["selection"] = {
        "policy": MIXED_SELECTION_POLICY,
        "split_schema": GROUP_SPLIT_SCHEMA,
        "candidate_count": 1,
        "admission_manifest": {
            "record_path": "eval/EVAL.md",
            "record_sha256": evidence_sha,
        },
        "formal_cohort_ordinals": [],
        "cohort_record": {
            "status": "not-sealed",
            "record_path": "",
            "record_sha256": "",
        },
    }
    formal_draft["candidates"] = [formal_draft["candidates"][0]]
    formal_candidate = formal_draft["candidates"][0]
    formal_candidate["dataset_repository_revision"] = TARTANAIR_DATA_REVISION
    formal_candidate["admission"] = formal_admission
    formal_candidate["archive"]["uri"] = (
        DEFAULT_CONFIG.raw_s3_prefix + formal_candidate["archive"]["relative_path"]
    )
    formal_draft = seal_mixed_inventory(formal_draft)
    formal_path = work_root / "dual-source" / "formal-admission-negative.json"
    write_new_or_same(
        formal_path,
        (
            json.dumps(formal_draft, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        ).encode("utf-8"),
    )
    _expect_value_error_contains(
        lambda: TaskPipeline(
            {
                "raw_root": raw_root,
                "cache_root": work_root / "formal-cache",
                "source_inventory": formal_path,
                "output_root": work_root / "formal-output",
                "formal": True,
                "allow_synthetic": False,
                "stage": "gate-b",
                "source_families": [SOURCE_TARTANAIR],
            }
        ).run(),
        label="missing-sealed-formal-cohort-binding",
        expected="[TASK305_POLICY_RECORD_MISMATCH]",
    )
    return {
        "status": "passed",
        "canonical_pose_contract": "ENU/OpenGL camera-to-world",
        "quaternion_negative_case_count": len(bad_quaternions),
        "paired_frame_count": len(loaded.frame_paths),
        "selected_frame_count": len(loaded.selected_frame_paths),
        "mixed_candidate_count": len(parsed.candidates),
        "public_html_allowed_sources": list(SOURCE_ORDER),
        "cache_tamper_rejected": True,
        "v2_metadata_generation_state": v2_result["states"],
        "missing_formal_cohort_binding_blocked_through_run": True,
        "positive_formal_cohort_canary": positive_cohort_result,
    }


def run_intake_canary(
    work_root: Path,
    archive_bytes: bytes,
    expected_content: dict,
) -> dict:
    scene_hash = SYNTHETIC_SCENE_HASH
    manifest_bytes = (
        "hash,sensibility label,batch,duration\n"
        f"{scene_hash},Without any sensitivity information,1K,12.0\n"
    ).encode()
    raw_prefix = "s3://task305-synthetic-intake/raw/"
    relative_path = f"archives/480P/images+poses/1K/{scene_hash}.zip"
    config = replace(
        DEFAULT_CONFIG,
        official_manifest_uri="generator://task305-synthetic-intake/manifest",
        official_manifest_rows=1,
        official_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        raw_s3_prefix=raw_prefix,
    )
    config.validate()
    admission = {
        "schema_version": "task305-source-admission/1",
        "dataset": config.source_dataset,
        "dataset_repository_revision": config.source_repository_revision,
        "resolution": "480P",
        "raw_s3_prefix": raw_prefix,
        "admissions": [
            {
                "batch": "1K",
                "scene_hash": scene_hash,
                "split": "synthetic-canary",
                "archive": {
                    "uri": raw_prefix + relative_path,
                    "version_id": "synthetic-intake-v1",
                    "bytes": len(archive_bytes),
                    "sha256": hashlib.sha256(archive_bytes).hexdigest(),
                    "relative_path": relative_path,
                },
            }
        ],
    }
    intake_root = work_root / "intake"
    raw_root = intake_root / "raw"
    manifest_path = intake_root / "DL3DV-valid.csv"
    admission_path = intake_root / "source_admission.json"
    archive_path = raw_root.joinpath(*relative_path.split("/"))
    output_path = intake_root / "source_inventory.json"
    write_new_or_same(manifest_path, manifest_bytes)
    write_new_or_same(
        admission_path,
        (
            json.dumps(admission, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8"),
    )
    write_new_or_same(archive_path, archive_bytes)
    inventory = build_formal_source_inventory(
        admission_path,
        manifest_path,
        raw_root,
        config=config,
    )
    parsed_inventory = parse_source_inventory(inventory, config=config)
    if inventory["scenes"][0]["content"] != expected_content:
        raise ValueError(
            "synthetic intake census disagrees with the independent canary inventory"
        )
    loaded_scene = load_scene(
        parsed_inventory.scenes[0],
        SceneArchiveResolver(
            raw_root,
            intake_root / "cache",
            config=config,
        ),
        config=config,
    )
    if len(loaded_scene.selected_frame_paths) != config.frames_per_sample:
        raise ValueError("synthetic intake inventory cannot reload its selected window")
    write_new_or_same(
        output_path,
        (
            json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8"),
    )
    return {
        "status": "passed",
        "scene_count": len(inventory["scenes"]),
        "inventory_sha256": inventory["inventory_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path(tempfile.gettempdir()) / "task305-synthetic-canary",
    )
    args = parser.parse_args()
    work_root = args.work_root.resolve()
    allowed_temporary_roots = {
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp").resolve(),
    }
    if not any(
        work_root != temporary_root and temporary_root in work_root.parents
        for temporary_root in allowed_temporary_roots
    ):
        raise ValueError(
            "synthetic canary work root must be a child of the system temp directory"
        )
    raw_root = work_root / "raw"
    cache_root = work_root / "cache"
    output_root = work_root / "output"

    (
        archive_bytes,
        transforms_bytes,
        matrices,
        frame_paths,
        frame_payloads,
    ) = build_archive()
    inventory = build_inventory(
        archive_bytes,
        transforms_bytes,
        matrices,
        frame_paths,
        frame_payloads,
    )
    intake_result = run_intake_canary(
        work_root,
        archive_bytes,
        inventory["scenes"][0]["content"],
    )
    geometry_result = run_resolution_geometry_negative_canary()
    provenance_result = run_tartanair_provenance_negative_canary()
    dual_source_result = run_dual_source_canary(work_root, inventory)
    scene = inventory["scenes"][0]
    archive_path = raw_root / scene["archive"]["relative_path"]
    inventory_path = raw_root / "source_inventory.json"
    write_new_or_same(archive_path, archive_bytes)
    inventory_bytes = (
        json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    write_new_or_same(inventory_path, inventory_bytes)

    result = TaskPipeline(
        {
            "raw_root": raw_root,
            "cache_root": cache_root,
            "source_inventory": inventory_path,
            "output_root": output_root,
            "num_samples": 1,
            "formal": False,
            "allow_synthetic": True,
        }
    ).run()
    result["source_intake_canary"] = intake_result
    result["resolution_geometry_negative_canary"] = geometry_result
    result["tartanair_provenance_negative_canary"] = provenance_result
    result["dual_source_canary"] = dual_source_result
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
