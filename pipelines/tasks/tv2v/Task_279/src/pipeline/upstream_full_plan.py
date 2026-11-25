"""Derive Task 279 Full from the complete pinned upstream repositories.

The source Git repository is the candidate universe.  No family, episode, or
requested-count selection is accepted.  Official annotations are joined by
their exact repository-relative trajectory path; every unpaired item and every
structurally unusable semantic segment is counted explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote


SCHEMA_VERSION = "task279-upstream-full-plan/1"
PIPELINE_VERSION = "0.8.0"
SOURCE_REPOSITORY = "X-Humanoid/RoboMIND2.0-Agilex-mobile"
SOURCE_REMOTE = (
    "https://www.modelscope.cn/datasets/"
    "X-Humanoid/RoboMIND2.0-Agilex-mobile.git"
)
SOURCE_REVISION = "d4869e71d3f01c8872da04a4a4837d68016fdf8e"
ANNOTATION_REPOSITORY = "X-Humanoid/RoboMIND2.0"
ANNOTATION_REMOTE = (
    "https://www.modelscope.cn/datasets/X-Humanoid/RoboMIND2.0.git"
)
ANNOTATION_REVISION = "75a95b8ac4c4cdf8ea1e846d72761e6de92f199c"
RAW_TRANSFER_SCHEMA_VERSION = "task279-upstream-raw-transfer-plan/1"
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_279_multiview_state_conditioned_robot_operation_continuation_data-pipeline/"
)
SOURCE_ROOT = "data/agilex_mobile"
ANNOTATION_ROOT = "annotation/mobile_manipulation"
INPUT_SECONDS = 3.0
POINTER_PATTERN = re.compile(
    rb"version https://git-lfs\.github\.com/spec/v1\n"
    rb"oid sha256:([0-9a-f]{64})\n"
    rb"size ([1-9][0-9]*)\n"
)
SOURCE_PATH_PATTERN = re.compile(
    r"^data/agilex_mobile/([^/]+)/success_episodes/([^/]+)/data/trajectory\.hdf5$"
)
ANNOTATION_PATH_PATTERN = re.compile(
    r"^data/([^/]+)/([^/]+)/success_episodes/([^/]+)/data/trajectory\.hdf5$"
)
COLOR_WORDS = re.compile(
    r"\b(blue|red|gray|grey|orange|yellow|green|pink|white|silver|brown)\b",
    flags=re.IGNORECASE,
)


def _resolved_url(repository: str, revision: str, relative_path: str) -> str:
    if (
        not relative_path
        or relative_path.startswith("/")
        or "\\" in relative_path
        or any(part in {"", ".", ".."} for part in relative_path.split("/"))
        or any(ord(character) < 0x20 for character in relative_path)
    ):
        raise ValueError("upstream Raw path is not repository-relative")
    return (
        f"https://www.modelscope.cn/datasets/{repository}/resolve/{revision}/"
        + quote(relative_path, safe="/")
    )


def _raw_object(
    *,
    repository: str,
    revision: str,
    role: str,
    task_family: str,
    relative_path: str,
    size_bytes: int,
    sha256: str,
    content_type: str,
) -> dict[str, Any]:
    stored_relative_path = _stored_relative_path(
        repository=repository,
        revision=revision,
        role=role,
        upstream_relative_path=relative_path,
    )
    key = RAW_PREFIX + stored_relative_path
    return {
        "role": role,
        "repository": repository,
        "revision": revision,
        "task_family": task_family,
        "upstream_relative_path": relative_path,
        "relative_path": stored_relative_path,
        "source_url": _resolved_url(repository, revision, relative_path),
        "s3_key": key,
        "s3_uri": f"s3://{RAW_BUCKET}/{key}",
        "size_bytes": size_bytes,
        "sha256": sha256,
        "content_type": content_type,
    }


def _stored_relative_path(
    *, repository: str, revision: str, role: str, upstream_relative_path: str
) -> str:
    if not all(
        isinstance(value, str) and value
        for value in (repository, revision, role, upstream_relative_path)
    ):
        raise ValueError("Raw object path fields must be non-empty strings")
    if role == "trajectory_hdf5":
        return f"{repository}/{revision}/{upstream_relative_path}"
    if role == "official_sidecar_annotation":
        annotation_prefix = "annotation/"
        if not upstream_relative_path.startswith(annotation_prefix):
            raise ValueError("official annotation is outside the annotation directory")
        return (
            f"_annotations/{repository}/{revision}/"
            + upstream_relative_path.removeprefix(annotation_prefix)
        )
    raise ValueError("unsupported Raw object role")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _git(repository: Path, *arguments: str) -> str:
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        text=True,
    )
    return completed.stdout.strip()


def _require_repository(
    repository: Path, *, revision: str, remote: str, label: str
) -> Path:
    value = Path(os.path.abspath(repository))
    if value.is_symlink() or not value.is_dir():
        raise ValueError(f"{label} must be a real local Git checkout")
    if _git(value, "rev-parse", "--verify", "HEAD^{commit}") != revision:
        raise ValueError(f"{label} HEAD is not the pinned revision")
    if _git(value, "remote", "get-url", "origin") != remote:
        raise ValueError(f"{label} origin is not the pinned upstream repository")
    return value


def _source_entries(repository: Path) -> list[dict[str, Any]]:
    root = repository / SOURCE_ROOT
    if root.is_symlink() or not root.is_dir():
        raise ValueError("source checkout does not contain the full data tree")
    entries: list[dict[str, Any]] = []
    for path in root.glob("*/success_episodes/*/data/trajectory.hdf5"):
        if path.is_symlink() or not path.is_file():
            raise ValueError("source trajectory pointer is not a regular file")
        relative = path.relative_to(repository).as_posix()
        match = SOURCE_PATH_PATTERN.fullmatch(relative)
        pointer = POINTER_PATTERN.fullmatch(path.read_bytes())
        if match is None or pointer is None:
            raise ValueError(f"invalid upstream trajectory pointer: {relative}")
        entries.append(
            {
                "path": relative,
                "task_family": match.group(1),
                "episode_directory": match.group(2),
                "lfs_oid_sha256": pointer.group(1).decode("ascii"),
                "lfs_declared_size_bytes": int(pointer.group(2)),
            }
        )
    entries.sort(key=lambda item: item["path"].encode("utf-8"))
    if not entries or len({item["path"] for item in entries}) != len(entries):
        raise ValueError("source pointer inventory is empty or contains duplicates")
    return entries


def _annotation_objects(repository: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = repository / ANNOTATION_ROOT
    if root.is_symlink() or not root.is_dir():
        raise ValueError("annotation checkout does not contain the expected tree")
    objects: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json"), key=lambda item: item.name.encode("utf-8")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("annotation object is not a regular file")
        payload = path.read_bytes()
        value = json.loads(payload)
        if not isinstance(value, list):
            raise ValueError(f"annotation is not a list: {path.name}")
        family = path.stem
        seen_ids: set[str] = set()
        for record in value:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise ValueError(f"annotation record is malformed: {path.name}")
            if record["id"] in seen_ids:
                raise ValueError(f"annotation episode ID is duplicated: {record['id']}")
            seen_ids.add(record["id"])
            meta = record.get("meta")
            if not isinstance(meta, dict) or meta.get("task_name") != family:
                raise ValueError(f"annotation task family drifted: {record['id']}")
            relative_path = "data/" + str(meta.get("relative_path", "")).removeprefix("data/")
            match = ANNOTATION_PATH_PATTERN.fullmatch(relative_path)
            if match is None or match.group(2) != family:
                raise ValueError(f"annotation source path is invalid: {record['id']}")
            records.append(
                {
                    "family": family,
                    "annotation_path": path.relative_to(repository).as_posix(),
                    "annotation_size_bytes": len(payload),
                    "annotation_sha256": hashlib.sha256(payload).hexdigest(),
                    "source_path": relative_path,
                    "record": record,
                }
            )
        objects.append(
            {
                "path": path.relative_to(repository).as_posix(),
                "task_family": family,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "episode_count": len(value),
                "segment_count": sum(len(item.get("segments", [])) for item in value),
            }
        )
    if not objects:
        raise ValueError("annotation repository contains no mobile-manipulation JSON")
    return objects, records


def _mapping(record: dict[str, Any]) -> tuple[int, ...]:
    value = record.get("sampled_frame_mapping")
    if not isinstance(value, dict) or not value:
        raise ValueError("official annotation mapping is missing")
    keys = [str(index) for index in range(len(value))]
    if list(value) != keys or not all(
        isinstance(value[key], int) and not isinstance(value[key], bool) for key in keys
    ):
        raise ValueError("official annotation mapping is not canonical")
    mapping = tuple(value[key] for key in keys)
    if tuple(sorted(mapping)) != mapping or len(set(mapping)) != len(mapping):
        raise ValueError("official annotation mapping is not strictly increasing")
    return mapping


def prompt_action_from_source_step(step: str) -> str:
    """Return deterministic natural-language action text without unverified colors."""

    action = " ".join(step.strip().rstrip(".").split())
    action = action.replace("rigt", "right")
    action = COLOR_WORDS.sub("", action)
    action = " ".join(action.split()).strip(" ,")
    if not action or "\n" in action:
        raise ValueError("official step cannot form a natural-language Prompt")
    return action[0].lower() + action[1:]


def _build_prompt(prompt_action: str) -> str:
    return (
        "Continue the synchronized front, left, and right views. The robot "
        f"should next {prompt_action}. Preserve continuous source motion and keep the "
        "three-view layout fixed."
    )


def _window(
    *, mapping: tuple[int, ...], split: int, stop: int, fps: float, trajectory_length: int
) -> tuple[list[int], list[int], int]:
    if (
        split <= 0
        or split >= len(mapping)
        or stop <= split
        or stop > len(mapping)
        or fps <= 0
        or trajectory_length <= 0
    ):
        raise ValueError("semantic segment cannot support the complete-action window")
    split_raw = mapping[split]
    stop_raw = mapping[stop] if stop < len(mapping) else trajectory_length
    input_start = split_raw - round(INPUT_SECONDS * fps)
    if input_start < 0 or split_raw >= stop_raw or stop_raw > trajectory_length:
        raise ValueError("semantic segment cannot support the complete-action window")
    return [input_start, split_raw], [split_raw, stop_raw], split_raw - 1


def derive_upstream_full_plan(
    *, source_repository: Path, annotation_repository: Path
) -> dict[str, Any]:
    source_repository = _require_repository(
        source_repository,
        revision=SOURCE_REVISION,
        remote=SOURCE_REMOTE,
        label="source repository",
    )
    annotation_repository = _require_repository(
        annotation_repository,
        revision=ANNOTATION_REVISION,
        remote=ANNOTATION_REMOTE,
        label="annotation repository",
    )
    sources = _source_entries(source_repository)
    annotation_objects, annotation_records = _annotation_objects(annotation_repository)
    source_by_path = {item["path"]: item for item in sources}
    records_by_path: dict[str, dict[str, Any]] = {}
    for item in annotation_records:
        if item["source_path"] in records_by_path:
            raise ValueError("multiple annotations point to one source trajectory")
        records_by_path[item["source_path"]] = item

    source_paths = set(source_by_path)
    annotation_paths = set(records_by_path)
    paired_paths = sorted(source_paths & annotation_paths, key=lambda value: value.encode("utf-8"))
    source_only = sorted(source_paths - annotation_paths, key=lambda value: value.encode("utf-8"))
    annotation_only = sorted(annotation_paths - source_paths, key=lambda value: value.encode("utf-8"))

    candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    family_source: Counter[str] = Counter(item["task_family"] for item in sources)
    family_paired: Counter[str] = Counter()
    family_segments: Counter[str] = Counter()
    family_eligible: Counter[str] = Counter()
    for source_path in paired_paths:
        source = source_by_path[source_path]
        annotation = records_by_path[source_path]
        record = annotation["record"]
        family = source["task_family"]
        family_paired[family] += 1
        mapping = _mapping(record)
        meta = record.get("meta")
        segments = record.get("segments")
        if not isinstance(meta, dict) or not isinstance(segments, list):
            raise ValueError(f"official annotation record is incomplete: {record['id']}")
        fps = float(meta["fps"])
        trajectory_length = int(meta["trajectory_length"])
        for ordinal, segment in enumerate(segments):
            if not isinstance(segment, dict):
                raise ValueError("official semantic segment is not an object")
            family_segments[family] += 1
            step = str(segment.get("step_description", "")).strip()
            split = int(segment["start_frame"])
            stop = int(segment["end_frame"]) + 1
            try:
                input_range, target_range, state_index = _window(
                    mapping=mapping,
                    split=split,
                    stop=stop,
                    fps=fps,
                    trajectory_length=trajectory_length,
                )
            except ValueError as error:
                exclusions.append(
                    {
                        "episode_id": record["id"],
                        "task_family": family,
                        "segment_ordinal": ordinal,
                        "reason": str(error),
                    }
                )
                continue
            family_eligible[family] += 1
            prompt_action = prompt_action_from_source_step(step)
            candidates.append(
                {
                    "task_family": family,
                    "risk_stratum": "mobile-manipulation",
                    "episode_id": record["id"],
                    "segment_ordinal": ordinal,
                    "source_step_description": step,
                    "prompt_action": prompt_action,
                    "prompt": _build_prompt(prompt_action),
                    "source_relative_path": source_path,
                    "source_size_bytes": source["lfs_declared_size_bytes"],
                    "source_sha256": source["lfs_oid_sha256"],
                    "source_lfs_oid_sha256": source["lfs_oid_sha256"],
                    "annotation_relative_path": annotation["annotation_path"],
                    "annotation_size_bytes": annotation["annotation_size_bytes"],
                    "annotation_sha256": annotation["annotation_sha256"],
                    "source_fps": fps,
                    "trajectory_length": trajectory_length,
                    "semantic_segment_sampled_range": [split, stop],
                    "input_source_raw_range": input_range,
                    "target_source_raw_range": target_range,
                    "state_raw_index": state_index,
                }
            )
    candidates.sort(
        key=lambda item: (
            item["task_family"].encode("utf-8"),
            item["source_relative_path"].encode("utf-8"),
            item["segment_ordinal"],
        )
    )
    candidate_index = [
        {
            "index": index,
            "sample_id": (
                "Task_279_multiview_state_conditioned_robot_operation_continuation_"
                f"{index:09d}"
            ),
            **item,
        }
        for index, item in enumerate(candidates)
    ]
    families = sorted(family_source, key=lambda value: value.encode("utf-8"))
    plan: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": {
            "id": "Task_279",
            "name": "multiview_state_conditioned_robot_operation_continuation",
            "modality": "v2v",
        },
        "pipeline_version": PIPELINE_VERSION,
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "scope": "complete-pinned-upstream-repository",
            "task_family_count": len(families),
            "trajectory_count": len(sources),
            "lfs_declared_bytes": sum(item["lfs_declared_size_bytes"] for item in sources),
            "pointer_index_sha256": canonical_sha256(sources),
        },
        "annotations": {
            "repository": ANNOTATION_REPOSITORY,
            "revision": ANNOTATION_REVISION,
            "file_count": len(annotation_objects),
            "episode_count": len(annotation_records),
            "segment_count": sum(item["segment_count"] for item in annotation_objects),
            "object_index_sha256": canonical_sha256(annotation_objects),
        },
        "pairing": {
            "paired_trajectory_count": len(paired_paths),
            "paired_source_lfs_declared_bytes": sum(
                source_by_path[path]["lfs_declared_size_bytes"] for path in paired_paths
            ),
            "source_without_annotation_count": len(source_only),
            "source_without_annotation_paths_sha256": canonical_sha256(source_only),
            "annotation_without_source_count": len(annotation_only),
            "annotation_without_source_paths_sha256": canonical_sha256(annotation_only),
        },
        "selection_rule": (
            "all-path-paired-official-semantic-segments-supporting-source-native-"
            "3s-input-and-complete-semantic-target"
        ),
        "selection_parameters": {
            "input_seconds": INPUT_SECONDS,
            "target_duration": "complete-official-semantic-segment",
            "target_must_exactly_cover_selected_semantic_segment": True,
            "output_fps": "source-native",
            "sample_limit": None,
            "balancing_cap": None,
            "initial_family_or_episode_subset": None,
            "prompt_color_policy": "remove-unverified-color-words-from-official-step",
        },
        "paired_official_segment_count": sum(family_segments.values()),
        "structural_exclusion_count": len(exclusions),
        "expected_full_units": len(candidate_index),
        "expected_output_payload_objects": len(candidate_index) * 4,
        "candidate_index_sha256": canonical_sha256(candidate_index),
        "candidates": candidate_index,
        "structural_exclusions_sha256": canonical_sha256(exclusions),
        "family_summary": [
            {
                "task_family": family,
                "source_trajectory_count": family_source[family],
                "paired_trajectory_count": family_paired[family],
                "paired_official_segment_count": family_segments[family],
                "eligible_segment_count": family_eligible[family],
            }
            for family in families
        ],
        "claims": {
            "complete_upstream_source_tree_enumerated": True,
            "agent_selected_source_subset": False,
            "payload_bytes_downloaded_for_plan": 0,
            "lfs_declared_identity_is_not_local_payload_verification": True,
            "gate_b_samples_are_review_examples_not_full_scope": True,
        },
        "valid": True,
    }
    plan["full_plan_sha256"] = canonical_sha256(plan)
    validate_upstream_full_plan(plan)
    return plan


def derive_upstream_raw_transfer_plan(
    *,
    source_repository: Path,
    annotation_repository: Path,
    full_plan: dict[str, Any],
) -> dict[str, Any]:
    """Bind every Full-required upstream object to one canonical Raw key."""

    validate_upstream_full_plan(full_plan)
    source_repository = _require_repository(
        source_repository,
        revision=SOURCE_REVISION,
        remote=SOURCE_REMOTE,
        label="source repository",
    )
    annotation_repository = _require_repository(
        annotation_repository,
        revision=ANNOTATION_REVISION,
        remote=ANNOTATION_REMOTE,
        label="annotation repository",
    )
    sources = _source_entries(source_repository)
    annotation_objects, annotation_records = _annotation_objects(annotation_repository)
    if canonical_sha256(sources) != full_plan["source"]["pointer_index_sha256"]:
        raise ValueError("source pointer index differs from the reviewed Full plan")
    if canonical_sha256(annotation_objects) != full_plan["annotations"]["object_index_sha256"]:
        raise ValueError("annotation object index differs from the reviewed Full plan")

    source_by_path = {item["path"]: item for item in sources}
    annotation_paths = {item["source_path"] for item in annotation_records}
    paired_paths = sorted(
        set(source_by_path) & annotation_paths,
        key=lambda value: value.encode("utf-8"),
    )
    if (
        len(paired_paths) != full_plan["pairing"]["paired_trajectory_count"]
        or sum(source_by_path[path]["lfs_declared_size_bytes"] for path in paired_paths)
        != full_plan["pairing"]["paired_source_lfs_declared_bytes"]
    ):
        raise ValueError("paired Raw source index differs from the reviewed Full plan")

    objects = [
        _raw_object(
            repository=SOURCE_REPOSITORY,
            revision=SOURCE_REVISION,
            role="trajectory_hdf5",
            task_family=source_by_path[path]["task_family"],
            relative_path=path,
            size_bytes=source_by_path[path]["lfs_declared_size_bytes"],
            sha256=source_by_path[path]["lfs_oid_sha256"],
            content_type="application/x-hdf5",
        )
        for path in paired_paths
    ]
    objects.extend(
        _raw_object(
            repository=ANNOTATION_REPOSITORY,
            revision=ANNOTATION_REVISION,
            role="official_sidecar_annotation",
            task_family=item["task_family"],
            relative_path=item["path"],
            size_bytes=item["size_bytes"],
            sha256=item["sha256"],
            content_type="application/json",
        )
        for item in annotation_objects
    )
    objects.sort(key=lambda item: item["s3_key"].encode("utf-8"))
    plan: dict[str, Any] = {
        "schema_version": RAW_TRANSFER_SCHEMA_VERSION,
        "task": dict(full_plan["task"]),
        "pipeline_version": PIPELINE_VERSION,
        "bucket": RAW_BUCKET,
        "raw_prefix": RAW_PREFIX,
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "annotation_repository": ANNOTATION_REPOSITORY,
        "annotation_revision": ANNOTATION_REVISION,
        "upstream_full_plan_sha256": full_plan["full_plan_sha256"],
        "trajectory_count": len(paired_paths),
        "annotation_count": len(annotation_objects),
        "object_count": len(objects),
        "trajectory_bytes": sum(
            item["size_bytes"] for item in objects if item["role"] == "trajectory_hdf5"
        ),
        "total_bytes": sum(item["size_bytes"] for item in objects),
        "transfer": {
            "source": "pinned-modelscope-https",
            "destination": "canonical-versioned-s3-raw",
            "conditional_create_only": True,
            "resume": "verify-exact-existing-object-then-skip",
            "full_exact_version_readback": True,
            "sample_limit": None,
        },
        "objects": objects,
        "valid": True,
    }
    plan["object_index_sha256"] = canonical_sha256(objects)
    plan["raw_transfer_plan_sha256"] = canonical_sha256(plan)
    validate_upstream_raw_transfer_plan(plan, full_plan=full_plan)
    return plan


def validate_upstream_raw_transfer_plan(
    plan: dict[str, Any], *, full_plan: dict[str, Any]
) -> None:
    """Reject a capped, reordered, incomplete, or hand-altered Raw plan."""

    validate_upstream_full_plan(full_plan)
    unsigned = dict(plan)
    digest = unsigned.pop("raw_transfer_plan_sha256", None)
    objects = plan.get("objects")
    transfer = plan.get("transfer", {})
    if (
        plan.get("schema_version") != RAW_TRANSFER_SCHEMA_VERSION
        or plan.get("pipeline_version") != PIPELINE_VERSION
        or plan.get("bucket") != RAW_BUCKET
        or plan.get("raw_prefix") != RAW_PREFIX
        or plan.get("source_revision") != SOURCE_REVISION
        or plan.get("annotation_revision") != ANNOTATION_REVISION
        or plan.get("upstream_full_plan_sha256") != full_plan.get("full_plan_sha256")
        or plan.get("trajectory_count") != 7_104
        or plan.get("annotation_count") != 50
        or plan.get("object_count") != 7_154
        or not isinstance(objects, list)
        or len(objects) != 7_154
        or plan.get("trajectory_bytes")
        != full_plan["pairing"]["paired_source_lfs_declared_bytes"]
        or plan.get("total_bytes") != sum(item.get("size_bytes", 0) for item in objects)
        or plan.get("object_index_sha256") != canonical_sha256(objects)
        or transfer.get("conditional_create_only") is not True
        or transfer.get("full_exact_version_readback") is not True
        or transfer.get("sample_limit") is not None
        or plan.get("valid") is not True
        or digest != canonical_sha256(unsigned)
    ):
        raise ValueError("Task 279 upstream Raw transfer plan violates v0.8")
    keys = [item.get("s3_key") for item in objects if isinstance(item, dict)]
    if len(keys) != len(objects) or keys != sorted(keys, key=lambda value: value.encode("utf-8")):
        raise ValueError("Raw transfer objects are not in canonical key order")
    if len(set(keys)) != len(keys):
        raise ValueError("Raw transfer object keys are duplicated")
    for item in objects:
        repository = item.get("repository")
        revision = item.get("revision")
        path = item.get("upstream_relative_path")
        expected_relative = _stored_relative_path(
            repository=repository,
            revision=revision,
            role=item.get("role"),
            upstream_relative_path=path,
        )
        expected_key = RAW_PREFIX + expected_relative
        if (
            item.get("role") not in {"trajectory_hdf5", "official_sidecar_annotation"}
            or item.get("relative_path") != expected_relative
            or item.get("source_url") != _resolved_url(repository, revision, path)
            or item.get("s3_key") != expected_key
            or item.get("s3_uri") != f"s3://{RAW_BUCKET}/{expected_key}"
            or not isinstance(item.get("size_bytes"), int)
            or item["size_bytes"] <= 0
            or re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256"))) is None
        ):
            raise ValueError("Raw transfer object identity is invalid")


def validate_upstream_full_plan(plan: dict[str, Any]) -> None:
    unsigned = dict(plan)
    digest = unsigned.pop("full_plan_sha256", None)
    parameters = plan.get("selection_parameters", {})
    source = plan.get("source", {})
    pairing = plan.get("pairing", {})
    claims = plan.get("claims", {})
    if (
        plan.get("schema_version") != SCHEMA_VERSION
        or plan.get("pipeline_version") != PIPELINE_VERSION
        or source.get("revision") != SOURCE_REVISION
        or source.get("scope") != "complete-pinned-upstream-repository"
        or plan.get("expected_full_units", 0) <= 0
        or plan.get("expected_full_units") != len(plan.get("candidates", []))
        or plan.get("candidate_index_sha256")
        != canonical_sha256(plan.get("candidates", []))
        or plan.get("expected_output_payload_objects") != plan.get("expected_full_units") * 4
        or pairing.get("paired_trajectory_count", 0) <= 0
        or parameters.get("sample_limit") is not None
        or parameters.get("target_must_exactly_cover_selected_semantic_segment")
        is not True
        or parameters.get("balancing_cap") is not None
        or parameters.get("initial_family_or_episode_subset") is not None
        or claims.get("complete_upstream_source_tree_enumerated") is not True
        or claims.get("agent_selected_source_subset") is not False
        or digest != canonical_sha256(unsigned)
    ):
        raise ValueError("Task 279 upstream Full plan violates the v0.8 contract")
