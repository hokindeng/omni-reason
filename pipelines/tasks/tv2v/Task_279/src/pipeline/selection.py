"""Deterministic first-N and explicit candidate selection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_CONFIG,
    PRIVACY_BLACKLIST_SAMPLED_HALF_OPEN,
    PipelineConfig,
)
from .models import (
    CANDIDATES,
    FORMAL_PRIVACY_STATUSES,
    Candidate,
    FormalEpisodeRecord,
    FormalSourcePointer,
)
from .upstream_census import EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256


FORMAL_EPISODE_COUNT = 197
FORMAL_EPISODE_EVIDENCE_SCHEMA = "task279-formal-episode-evidence/1"
FORMAL_SOURCE_PLAN_SCHEMA = "task279-formal-source-plan/1"
EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256 = (
    "654f0b534bcdf22f32a30668eac36e42cc2762912e58cb80502fba8f805bacfd"
)
SHA256_HEX = frozenset("0123456789abcdef")


def _expected_episode_ids(config: PipelineConfig) -> list[str]:
    prefix, separator, suffix = config.episode_id.rpartition("_")
    if separator != "_" or suffix != "000070":
        raise ValueError("frozen Pilot episode ID does not define the formal sequence")
    return [f"{prefix}_{index:06d}" for index in range(FORMAL_EPISODE_COUNT)]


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


def _task_record(config: PipelineConfig) -> dict[str, str]:
    return {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }


def _load_regular_json(path: str | Path, *, label: str) -> Any:
    source = Path(path)
    if not source.is_file() or source.is_symlink() or source.stat().st_size <= 0:
        raise ValueError(f"{label} must be a non-empty regular non-symlink file")
    return json.loads(source.read_text(encoding="utf-8"))


def _locked_sidecar(
    path: str | Path,
    *,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    source = Path(path)
    payload = _load_regular_json(source, label="formal sidecar")
    if source.stat().st_size != config.expected_annotation_size_bytes:
        raise ValueError("formal sidecar size differs from the pinned identity")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != config.expected_annotation_sha256
    ):
        raise ValueError("formal sidecar SHA-256 differs from the pinned identity")
    if (
        not isinstance(payload, list)
        or len(payload) != FORMAL_EPISODE_COUNT
        or any(not isinstance(item, dict) for item in payload)
    ):
        raise ValueError("formal sidecar must contain exactly 197 object records")
    return payload


def _mapping_from_sidecar(value: Any) -> list[int]:
    if not isinstance(value, dict) or not value:
        raise ValueError("sidecar sampled-frame mapping must be a non-empty object")
    expected_keys = [str(index) for index in range(len(value))]
    if list(value) != expected_keys:
        raise ValueError("sidecar sampled-frame mapping keys are not canonical")
    mapping = list(value.values())
    if any(isinstance(item, bool) or not isinstance(item, int) for item in mapping):
        raise ValueError("sidecar sampled-frame mapping values must be integers")
    return mapping


def formal_episode_record_from_sidecar(
    sidecar_record: Any,
    *,
    source_pointer: FormalSourcePointer,
    privacy_status: str,
) -> FormalEpisodeRecord:
    """Project one complete pinned sidecar record into the formal schema."""
    if not isinstance(sidecar_record, dict):
        raise ValueError("formal sidecar episode must be an object")
    expected_sidecar_fields = {
        "id",
        "sampled_frame_mapping",
        "meta",
        "prompt_version",
        "segmentation_response",
        "segments",
        "task_summary",
        "version_info",
    }
    if set(sidecar_record) != expected_sidecar_fields:
        raise ValueError("formal sidecar episode has unexpected fields")
    meta = sidecar_record["meta"]
    expected_meta_fields = {
        "robot_name",
        "task_name",
        "trajectory_length",
        "instruction",
        "relative_path",
        "fps",
        "target_fps",
    }
    if not isinstance(meta, dict) or set(meta) != expected_meta_fields:
        raise ValueError("formal sidecar episode metadata has unexpected fields")
    record = FormalEpisodeRecord.from_record(
        {
            "episode_id": sidecar_record["id"],
            "annotation_relative_path": meta["relative_path"],
            "trajectory_length": meta["trajectory_length"],
            "source_fps": meta["fps"],
            "sampled_fps": meta["target_fps"],
            "robot_name": meta["robot_name"],
            "task_name": meta["task_name"],
            "instruction": meta["instruction"],
            "sampled_frame_mapping": _mapping_from_sidecar(
                sidecar_record["sampled_frame_mapping"]
            ),
            "segments": sidecar_record["segments"],
            "sidecar_record_sha256": canonical_sha256(sidecar_record),
            "source_pointer": source_pointer.safe_record(),
            "privacy_status": privacy_status,
        }
    )
    return record


def formal_source_pointers_from_census(
    value: Any,
    *,
    expected_sha256: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, FormalSourcePointer]:
    """Validate and project the one digest-pinned pointer-census artifact."""
    if config != DEFAULT_CONFIG:
        raise ValueError(
            "formal source configuration must be the frozen Task 279 contract"
        )
    expected_root = {
        "schema_version",
        "task",
        "source",
        "sidecar_lock",
        "scope",
        "entry_count",
        "total_lfs_declared_bytes",
        "entries",
        "claims",
        "upstream_pointer_census_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_root:
        raise ValueError("upstream pointer census has unexpected root fields")
    observed_digest = value["upstream_pointer_census_sha256"]
    unsigned = dict(value)
    unsigned.pop("upstream_pointer_census_sha256")
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in SHA256_HEX for character in expected_sha256)
        or expected_sha256 != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
        or observed_digest != expected_sha256
        or canonical_sha256(unsigned) != expected_sha256
    ):
        raise ValueError("upstream pointer census does not match the expected digest")
    if (
        value["schema_version"] != "task279-upstream-pointer-census/1"
        or value["task"] != _task_record(config)
        or value["source"]
        != {
            "provider": "ModelScope",
            "repository": config.source_repository,
            "revision": config.source_revision,
        }
        or value["sidecar_lock"]
        != {
            "size_bytes": config.expected_annotation_size_bytes,
            "sha256": config.expected_annotation_sha256,
            "record_count": FORMAL_EPISODE_COUNT,
            "path_field": "meta.relative_path",
            "repository_path_derivation": "data/{meta.relative_path}",
        }
        or value["scope"]
        != {
            "tree_prefix": (
                "data/agilex_mobile/"
                "grab_blue_tray_and_place_on_right_shelf/success_episodes"
            ),
            "evidence_kind": "git-lfs-pointer-metadata-only",
            "lfs_payload_bytes_read": 0,
        }
        or value["claims"]
        != {
            "sidecar_tree_path_set_equal": True,
            "payload_content_verified": False,
            "hdf5_structure_verified": False,
            "multiview_media_verified": False,
            "corpus_privacy_verified": False,
            "deduplication_completed": False,
            "formal_candidate_count_derived": False,
            "formal_gate_b_evidence": False,
        }
    ):
        raise ValueError("upstream pointer census identity or claims are not exact")
    entries = value["entries"]
    if (
        isinstance(value["entry_count"], bool)
        or value["entry_count"] != FORMAL_EPISODE_COUNT
        or not isinstance(entries, list)
        or len(entries) != FORMAL_EPISODE_COUNT
    ):
        raise ValueError("upstream pointer census does not contain 197 entries")
    pointers: dict[str, FormalSourcePointer] = {}
    observed_total = 0
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "path",
            "lfs_declared_size_bytes",
            "lfs_oid_sha256",
        }:
            raise ValueError("upstream pointer census entry has unexpected fields")
        pointer = FormalSourcePointer.from_record(
            {
                "relative_path": entry["path"],
                "sha256": entry["lfs_oid_sha256"],
                "size_bytes": entry["lfs_declared_size_bytes"],
            }
        )
        if pointer.relative_path in pointers:
            raise ValueError("upstream pointer census contains duplicate paths")
        pointers[pointer.relative_path] = pointer
        observed_total += pointer.size_bytes
    sorted_paths = sorted(pointers, key=lambda item: item.encode("utf-8"))
    if list(pointers) != sorted_paths:
        raise ValueError("upstream pointer census paths are not canonical")
    if (
        isinstance(value["total_lfs_declared_bytes"], bool)
        or value["total_lfs_declared_bytes"] != observed_total
    ):
        raise ValueError("upstream pointer census byte total is inconsistent")
    return pointers


def _formal_blockers(episodes: Iterable[FormalEpisodeRecord]) -> list[str]:
    blockers = []
    if any(item.privacy_status == "pending" for item in episodes):
        blockers.append("episode-privacy-review-pending")
    blockers.extend(
        [
            "formal-candidate-rule-not-defined",
            "expected-full-units-not-derived",
            "canonical-raw-version-inventory-not-complete",
        ]
    )
    return blockers


def build_formal_episode_evidence(
    annotation_path: str | Path,
    *,
    upstream_pointer_census: Any,
    expected_upstream_pointer_census_sha256: str,
    privacy_statuses: dict[str, str] | None = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Build a non-ready 197-episode record without deriving candidates."""
    if config != DEFAULT_CONFIG:
        raise ValueError(
            "formal episode configuration must be the frozen Task 279 contract"
        )
    config.validate()
    source_pointers = formal_source_pointers_from_census(
        upstream_pointer_census,
        expected_sha256=expected_upstream_pointer_census_sha256,
        config=config,
    )
    sidecar = _locked_sidecar(annotation_path, config=config)
    episode_ids = [item.get("id") for item in sidecar]
    annotation_paths = [
        item.get("meta", {}).get("relative_path")
        if isinstance(item.get("meta"), dict)
        else None
        for item in sidecar
    ]
    if (
        episode_ids != _expected_episode_ids(config)
        or any(not isinstance(item, str) or not item for item in annotation_paths)
        or len(set(annotation_paths)) != FORMAL_EPISODE_COUNT
    ):
        raise ValueError("formal sidecar episode IDs/order or paths are not canonical")
    expected_pointer_paths = {f"data/{path}" for path in annotation_paths}
    if set(source_pointers) != expected_pointer_paths:
        raise ValueError("formal source pointers do not exactly cover the sidecar")
    if (
        not isinstance(expected_upstream_pointer_census_sha256, str)
        or len(expected_upstream_pointer_census_sha256) != 64
        or any(
            character not in SHA256_HEX
            for character in expected_upstream_pointer_census_sha256
        )
    ):
        raise ValueError("upstream pointer census SHA-256 is invalid")
    if (
        expected_upstream_pointer_census_sha256
        != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
    ):
        raise ValueError("upstream pointer census differs from the trusted identity")
    statuses = (
        {episode_id: "pending" for episode_id in episode_ids}
        if privacy_statuses is None
        else dict(privacy_statuses)
    )
    if set(statuses) != set(episode_ids):
        raise ValueError("formal privacy statuses do not exactly cover the sidecar")
    if any(status not in FORMAL_PRIVACY_STATUSES for status in statuses.values()):
        raise ValueError(
            "formal episode evidence v1 accepts only pending privacy status; "
            "approval/exclusion requires a future independently evidenced schema"
        )
    episodes = tuple(
        formal_episode_record_from_sidecar(
            sidecar_record,
            source_pointer=source_pointers[f"data/{annotation_path}"],
            privacy_status=statuses[episode_id],
        )
        for sidecar_record, episode_id, annotation_path in zip(
            sidecar, episode_ids, annotation_paths
        )
    )
    pilot_matches = [
        item for item in episodes if item.episode_id == config.episode_id
    ]
    if len(pilot_matches) != 1 or (
        pilot_matches[0].source_pointer.sha256,
        pilot_matches[0].source_pointer.size_bytes,
    ) != (config.expected_sha256, config.expected_size_bytes):
        raise ValueError("formal Pilot episode pointer differs from its frozen lock")
    privacy_counts = {
        status: sum(item.privacy_status == status for item in episodes)
        for status in ("pending", "approved", "excluded")
    }
    value: dict[str, Any] = {
        "schema_version": FORMAL_EPISODE_EVIDENCE_SCHEMA,
        "task": _task_record(config),
        "source_repository": config.source_repository,
        "source_revision": config.source_revision,
        "official_sidecar": {
            "relative_path": config.annotation_raw_relative_path,
            "sha256": config.expected_annotation_sha256,
            "size_bytes": config.expected_annotation_size_bytes,
        },
        "upstream_pointer_census_sha256": (
            expected_upstream_pointer_census_sha256
        ),
        "episode_count": len(episodes),
        "privacy_counts": privacy_counts,
        "episodes": [item.safe_record() for item in episodes],
        "formal_ready": False,
        "formal_blockers": _formal_blockers(episodes),
        "valid": True,
    }
    value["formal_episode_evidence_sha256"] = canonical_sha256(value)
    return value


def load_formal_episode_evidence(
    path: str | Path,
    *,
    annotation_path: str | Path,
    upstream_pointer_census: Any,
    expected_upstream_pointer_census_sha256: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], tuple[FormalEpisodeRecord, ...]]:
    """Load and independently rebind formal evidence to the pinned sidecar."""
    if config != DEFAULT_CONFIG:
        raise ValueError(
            "formal episode configuration must be the frozen Task 279 contract"
        )
    value = _load_regular_json(path, label="formal episode evidence")
    expected_root = {
        "schema_version",
        "task",
        "source_repository",
        "source_revision",
        "official_sidecar",
        "upstream_pointer_census_sha256",
        "episode_count",
        "privacy_counts",
        "episodes",
        "formal_ready",
        "formal_blockers",
        "valid",
        "formal_episode_evidence_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_root:
        raise ValueError("formal episode evidence has unexpected root fields")
    digest_input = dict(value)
    observed_digest = digest_input.pop("formal_episode_evidence_sha256", None)
    if (
        not isinstance(observed_digest, str)
        or canonical_sha256(digest_input) != observed_digest
    ):
        raise ValueError("formal episode evidence SHA-256 mismatch")
    if (
        value["schema_version"] != FORMAL_EPISODE_EVIDENCE_SCHEMA
        or value["task"] != _task_record(config)
        or value["source_repository"] != config.source_repository
        or value["source_revision"] != config.source_revision
        or value["official_sidecar"]
        != {
            "relative_path": config.annotation_raw_relative_path,
            "sha256": config.expected_annotation_sha256,
            "size_bytes": config.expected_annotation_size_bytes,
        }
        or value["upstream_pointer_census_sha256"]
        != expected_upstream_pointer_census_sha256
    ):
        raise ValueError("formal episode evidence identity mismatch")
    raw_episodes = value["episodes"]
    if not isinstance(raw_episodes, list) or len(raw_episodes) != FORMAL_EPISODE_COUNT:
        raise ValueError("formal episode evidence must contain exactly 197 episodes")
    episodes = tuple(FormalEpisodeRecord.from_record(item) for item in raw_episodes)
    if [item.episode_id for item in episodes] != _expected_episode_ids(config):
        raise ValueError("formal episode evidence IDs/order are not canonical")
    if (
        value["episode_count"] != FORMAL_EPISODE_COUNT
        or len({item.episode_id for item in episodes}) != FORMAL_EPISODE_COUNT
        or len({item.annotation_relative_path for item in episodes})
        != FORMAL_EPISODE_COUNT
        or len({item.source_pointer.relative_path for item in episodes})
        != FORMAL_EPISODE_COUNT
    ):
        raise ValueError("formal episode evidence coverage is incomplete or duplicated")
    census_pointers = formal_source_pointers_from_census(
        upstream_pointer_census,
        expected_sha256=expected_upstream_pointer_census_sha256,
        config=config,
    )
    if any(
        census_pointers.get(item.source_pointer.relative_path)
        != item.source_pointer
        for item in episodes
    ):
        raise ValueError("formal episode source pointers differ from the bound census")
    sidecar = _locked_sidecar(annotation_path, config=config)
    expected = tuple(
        formal_episode_record_from_sidecar(
            sidecar_record,
            source_pointer=episode.source_pointer,
            privacy_status=episode.privacy_status,
        )
        for sidecar_record, episode in zip(sidecar, episodes)
    )
    if expected != episodes:
        raise ValueError("formal episode evidence differs from the pinned sidecar order")
    privacy_counts = {
        status: sum(item.privacy_status == status for item in episodes)
        for status in ("pending", "approved", "excluded")
    }
    if (
        value["privacy_counts"] != privacy_counts
        or value["formal_ready"] is not False
        or value["formal_blockers"] != _formal_blockers(episodes)
        or value["valid"] is not True
    ):
        raise ValueError("formal episode evidence readiness fields are inconsistent")
    pilot_matches = [item for item in episodes if item.episode_id == config.episode_id]
    if len(pilot_matches) != 1 or (
        pilot_matches[0].source_pointer.sha256,
        pilot_matches[0].source_pointer.size_bytes,
    ) != (config.expected_sha256, config.expected_size_bytes):
        raise ValueError("formal Pilot episode pointer differs from its frozen lock")
    return value, episodes


def build_formal_source_plan(
    evidence: dict[str, Any],
    episodes: Iterable[FormalEpisodeRecord],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Build a read-only source plan; no S3 identity or application is claimed."""
    if config != DEFAULT_CONFIG:
        raise ValueError(
            "formal source-plan configuration must be the frozen Task 279 contract"
        )
    records = tuple(episodes)
    if len(records) != FORMAL_EPISODE_COUNT:
        raise ValueError("formal source plan requires exactly 197 episodes")
    if [item.episode_id for item in records] != _expected_episode_ids(config):
        raise ValueError("formal source plan episode order is not canonical")
    expected_evidence_fields = {
        "schema_version",
        "task",
        "source_repository",
        "source_revision",
        "official_sidecar",
        "upstream_pointer_census_sha256",
        "episode_count",
        "privacy_counts",
        "episodes",
        "formal_ready",
        "formal_blockers",
        "valid",
        "formal_episode_evidence_sha256",
    }
    if not isinstance(evidence, dict) or set(evidence) != expected_evidence_fields:
        raise ValueError("formal source-plan evidence has unexpected fields")
    digest_input = dict(evidence)
    evidence_digest = digest_input.pop("formal_episode_evidence_sha256", None)
    privacy_counts = {
        status: sum(item.privacy_status == status for item in records)
        for status in ("pending", "approved", "excluded")
    }
    if (
        not isinstance(evidence_digest, str)
        or canonical_sha256(digest_input) != evidence_digest
        or evidence_digest != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256
        or evidence["schema_version"] != FORMAL_EPISODE_EVIDENCE_SCHEMA
        or evidence["task"] != _task_record(config)
        or evidence["source_repository"] != config.source_repository
        or evidence["source_revision"] != config.source_revision
        or evidence["official_sidecar"]
        != {
            "relative_path": config.annotation_raw_relative_path,
            "sha256": config.expected_annotation_sha256,
            "size_bytes": config.expected_annotation_size_bytes,
        }
        or evidence["upstream_pointer_census_sha256"]
        != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
        or evidence["episode_count"] != FORMAL_EPISODE_COUNT
        or evidence["privacy_counts"] != privacy_counts
        or evidence["episodes"] != [item.safe_record() for item in records]
        or evidence["formal_ready"] is not False
        or evidence["formal_blockers"] != _formal_blockers(records)
        or evidence["valid"] is not True
    ):
        raise ValueError("formal source-plan evidence is not fully bound")
    objects = [
        {
            "episode_id": item.episode_id,
            "relative_path": item.source_pointer.relative_path,
            "sha256": item.source_pointer.sha256,
            "size_bytes": item.source_pointer.size_bytes,
            "planned_raw_relative_path": (
                f"{config.source_repository}/{config.source_revision}/"
                f"{item.source_pointer.relative_path}"
            ),
        }
        for item in records
    ]
    value: dict[str, Any] = {
        "schema_version": FORMAL_SOURCE_PLAN_SCHEMA,
        "task": _task_record(config),
        "source_repository": config.source_repository,
        "source_revision": config.source_revision,
        "formal_episode_evidence_sha256": evidence[
            "formal_episode_evidence_sha256"
        ],
        "upstream_pointer_census_sha256": evidence[
            "upstream_pointer_census_sha256"
        ],
        "object_count": len(objects),
        "source_bytes": sum(item["size_bytes"] for item in objects),
        "objects": objects,
        "applied": False,
        "formal_ready": False,
        "formal_blockers": _formal_blockers(records),
        "valid": True,
    }
    value["formal_source_plan_sha256"] = canonical_sha256(value)
    return value


def load_formal_source_plan(
    path: str | Path,
    *,
    evidence: dict[str, Any],
    episodes: Iterable[FormalEpisodeRecord],
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    if config != DEFAULT_CONFIG:
        raise ValueError(
            "formal source-plan configuration must be the frozen Task 279 contract"
        )
    value = _load_regular_json(path, label="formal source plan")
    expected_root = {
        "schema_version",
        "task",
        "source_repository",
        "source_revision",
        "formal_episode_evidence_sha256",
        "upstream_pointer_census_sha256",
        "object_count",
        "source_bytes",
        "objects",
        "applied",
        "formal_ready",
        "formal_blockers",
        "valid",
        "formal_source_plan_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_root:
        raise ValueError("formal source plan has unexpected root fields")
    digest_input = dict(value)
    observed_digest = digest_input.pop("formal_source_plan_sha256", None)
    if (
        not isinstance(observed_digest, str)
        or canonical_sha256(digest_input) != observed_digest
    ):
        raise ValueError("formal source plan SHA-256 mismatch")
    expected = build_formal_source_plan(evidence, episodes, config=config)
    if value != expected:
        raise ValueError("formal source plan differs from the episode evidence")
    return value


def _intersects(start: int, stop: int, blocked: tuple[int, int]) -> bool:
    return start < blocked[1] and blocked[0] < stop


def validate_privacy_selection(candidates: Iterable[Candidate]) -> None:
    for candidate in candidates:
        for blocked in PRIVACY_BLACKLIST_SAMPLED_HALF_OPEN:
            if _intersects(candidate.input_start, candidate.target_end, blocked):
                raise ValueError(
                    f"candidate intersects privacy blacklist: {candidate.sample_id}"
                )


def load_candidate_inventory(
    path: str | Path,
    *,
    require_formal: bool,
) -> dict[str, Any]:
    """Load the sealed Pilot inventory and fail closed for formal use."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_root = {
        "schema_version",
        "task",
        "scope",
        "source_audit",
        "selection",
        "expected_full_units",
        "formal_ready",
        "formal_blockers",
        "candidate_count",
        "candidates",
        "candidate_inventory_sha256",
        "valid",
    }
    if not isinstance(value, dict) or set(value) != expected_root:
        raise ValueError("candidate inventory has unexpected root fields")
    digest_input = dict(value)
    observed_digest = digest_input.pop("candidate_inventory_sha256", None)
    if (
        not isinstance(observed_digest, str)
        or canonical_sha256(digest_input) != observed_digest
    ):
        raise ValueError("candidate inventory SHA-256 mismatch")
    if value.get("schema_version") != "task279-candidate-inventory/1":
        raise ValueError("unsupported candidate inventory schema")
    if value.get("task") != {
        "id": DEFAULT_CONFIG.task_id,
        "name": DEFAULT_CONFIG.task_name,
        "modality": "v2v",
    }:
        raise ValueError("candidate inventory task identity mismatch")
    records = [candidate.inventory_record() for candidate in CANDIDATES]
    if value.get("candidates") != records or value.get("candidate_count") != len(
        records
    ):
        raise ValueError("candidate inventory differs from the frozen implementation")
    validate_privacy_selection(CANDIDATES)
    if value.get("valid") is not True:
        raise ValueError("candidate inventory is not valid")
    if require_formal:
        raise ValueError(
            "candidate inventory is Pilot-only; formal use remains hard-disabled "
            "until a separate census/privacy schema binds the complete source "
            "inventory and expected-Full derivation"
        )
    return value


def select_candidates(
    *,
    num_samples: int | None = None,
    indexes: Iterable[int] = (),
) -> list[Candidate]:
    requested = sorted(set(int(value) for value in indexes))
    if num_samples is not None and requested:
        raise ValueError("num_samples and explicit indexes are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        selected = list(CANDIDATES[:num_samples])
    elif requested:
        if requested[0] < 0 or requested[-1] >= len(CANDIDATES):
            raise ValueError("candidate index is outside the frozen inventory")
        selected = [CANDIDATES[index] for index in requested]
    else:
        selected = list(CANDIDATES)
    validate_privacy_selection(selected)
    return selected
