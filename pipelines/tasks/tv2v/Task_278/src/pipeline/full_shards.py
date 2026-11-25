"""Digest-bound immutable shard plans for Task 278 Full generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from . import config
from .sources import SourceDescriptor
from .training_selection import validate_selected_ledger


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _validate_complete_catalog(descriptors: list[SourceDescriptor]) -> None:
    if len(descriptors) != config.EXPECTED_SOURCE_EPISODES:
        raise ValueError("Full plan does not bind the complete Raw catalog")
    if [row.ordinal for row in descriptors] != list(range(len(descriptors))):
        raise ValueError("Raw catalog source ordinals are not contiguous")
    episode_ids = [row.episode_id for row in descriptors]
    if episode_ids != sorted(episode_ids) or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Raw catalog episode identity/order is not canonical")


def load_episode_audit(*, client) -> list[dict[str, Any]]:
    """Read the exact immutable complete-census episode ledger."""

    bucket, key = _parse_s3_uri(config.FULL_CENSUS_EPISODE_AUDIT_URI)
    response = client.get_object(
        Bucket=bucket,
        Key=key,
        VersionId=config.FULL_CENSUS_EPISODE_AUDIT_VERSION_ID,
    )
    body = response["Body"].read()
    if hashlib.sha256(body).hexdigest() != config.FULL_CENSUS_EPISODE_AUDIT_SHA256:
        raise ValueError("complete-census episode audit SHA-256 mismatch")
    if response.get("VersionId") != config.FULL_CENSUS_EPISODE_AUDIT_VERSION_ID:
        raise ValueError("complete-census episode audit VersionId mismatch")
    rows = [json.loads(line) for line in body.splitlines() if line]
    if len(rows) != config.EXPECTED_SOURCE_EPISODES:
        raise ValueError("complete-census episode audit row count mismatch")
    return rows


def _validate_episode_audit(
    descriptors: list[SourceDescriptor], episode_audit: list[dict[str, Any]]
) -> None:
    if len(episode_audit) != len(descriptors):
        raise ValueError("episode audit does not cover the complete Raw catalog")
    candidates = structural = blocked = incompatible = 0
    for descriptor, row in zip(descriptors, episode_audit, strict=True):
        if (
            row.get("source_ordinal") != descriptor.ordinal
            or row.get("episode_id") != descriptor.episode_id
        ):
            raise ValueError("episode audit identity/order disagrees with Raw catalog")
        eligible = int(row["eligible_windows"])
        row_structural = int(row["structural_windows"])
        row_blocked = int(row["blocked_windows"])
        row_incompatible = int(row["prompt_incompatible_windows"])
        if min(eligible, row_structural, row_blocked, row_incompatible) < 0:
            raise ValueError("episode audit contains a negative count")
        if eligible + row_blocked != row_structural:
            raise ValueError("episode audit structural count does not balance")
        candidates += eligible
        structural += row_structural
        blocked += row_blocked
        incompatible += row_incompatible
    if (
        candidates != config.EXPECTED_FULL_CANDIDATES
        or structural != config.EXPECTED_STRUCTURAL_WINDOWS
        or blocked != config.EXPECTED_BLOCKED_WINDOWS
        or incompatible != 0
    ):
        raise ValueError("episode audit disagrees with the frozen complete census")


def shard_bounds(total: int, shard_count: int, shard_index: int) -> tuple[int, int]:
    if total < 1:
        raise ValueError("catalog must contain at least one episode")
    if not 2 <= shard_count <= config.MAX_FULL_SHARDS:
        raise ValueError(
            f"Full shard count must be between 2 and {config.MAX_FULL_SHARDS}"
        )
    if not 0 <= shard_index < shard_count:
        raise ValueError("Full shard index is outside the plan")
    return total * shard_index // shard_count, total * (shard_index + 1) // shard_count


def _selection_binding(
    manifest: dict[str, Any], selected_rows: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    selected = validate_selected_ledger(manifest, selected_rows)
    if not selected:
        raise ValueError("training selection contains no candidates")
    indices = [int(row["candidate_index"]) for row in selected]
    return {
        "selection_id": manifest["selection_id"],
        "policy_version": manifest["policy_version"],
        "selected_ledger_sha256": manifest["selected_ledger"]["sha256"],
        "selected_candidate_count": len(indices),
        "candidate_indices": indices,
    }


def _build_shards(
    ordered: list[SourceDescriptor],
    audit: list[dict[str, Any]],
    *,
    shard_count: int,
    selected_indices: list[int],
) -> list[dict[str, Any]]:
    selected_by_source: dict[int, int] = {}
    for candidate_index in selected_indices:
        source_ordinal = candidate_index // config.SAMPLE_INDEX_EPISODE_FACTOR
        if not 0 <= source_ordinal < len(ordered):
            raise ValueError("training selection candidate is outside the Raw catalog")
        selected_by_source[source_ordinal] = (
            selected_by_source.get(source_ordinal, 0) + 1
        )
    shards: list[dict[str, Any]] = []
    for shard_index in range(shard_count):
        start, end = shard_bounds(len(ordered), shard_count, shard_index)
        rows = audit[start:end]
        shards.append(
            {
                "shard_index": shard_index,
                "source_ordinal_start_inclusive": start,
                "source_ordinal_end_exclusive": end,
                "episode_count": end - start,
                "first_episode_id": ordered[start].episode_id,
                "last_episode_id": ordered[end - 1].episode_id,
                "candidate_count": sum(
                    selected_by_source.get(ordinal, 0) for ordinal in range(start, end)
                ),
                "census_candidate_count": sum(
                    int(row["eligible_windows"]) for row in rows
                ),
                "structural_window_count": sum(
                    int(row["structural_windows"]) for row in rows
                ),
                "blocked_window_count": sum(
                    int(row["blocked_windows"]) for row in rows
                ),
            }
        )
    return shards


def build_full_plan(
    descriptors: Iterable[SourceDescriptor],
    episode_audit: Iterable[dict[str, Any]],
    *,
    selection_manifest: dict[str, Any],
    selected_candidates: Iterable[dict[str, Any]],
    source_inventory_sha256: str,
    producing_commit: str,
    shard_count: int,
    workers_per_shard: int,
) -> dict[str, Any]:
    ordered = sorted(descriptors, key=lambda row: row.ordinal)
    audit = list(episode_audit)
    _validate_complete_catalog(ordered)
    _validate_episode_audit(ordered, audit)
    if len(source_inventory_sha256) != 64:
        raise ValueError("source inventory SHA-256 is invalid")
    if len(producing_commit) != 40:
        raise ValueError("producing commit is invalid")
    if not 1 <= workers_per_shard <= config.MAX_GENERATION_WORKERS:
        raise ValueError(
            "workers per Full shard must be between 1 and "
            f"{config.MAX_GENERATION_WORKERS}"
        )
    selection = _selection_binding(selection_manifest, selected_candidates)
    shards = _build_shards(
        ordered,
        audit,
        shard_count=shard_count,
        selected_indices=selection["candidate_indices"],
    )
    identity = {
        "schema": "task278-full-plan/2",
        "task_id": config.TASK_ID,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "source_inventory_sha256": source_inventory_sha256,
        "raw_bundle_sha256": config.RAW_BUNDLE_SHA256,
        "census_run_id": config.FULL_CENSUS_RUN_ID,
        "episode_audit": {
            "uri": config.FULL_CENSUS_EPISODE_AUDIT_URI,
            "sha256": config.FULL_CENSUS_EPISODE_AUDIT_SHA256,
            "version_id": config.FULL_CENSUS_EPISODE_AUDIT_VERSION_ID,
        },
        "training_selection": selection,
        "final_s3_uri": config.FINAL_S3_URI,
        "raw_episode_count": len(ordered),
        "candidate_count": selection["selected_candidate_count"],
        "census_candidate_count": config.EXPECTED_FULL_CANDIDATES,
        "structural_window_count": config.EXPECTED_STRUCTURAL_WINDOWS,
        "blocked_window_count": config.EXPECTED_BLOCKED_WINDOWS,
        "partition_rule": "contiguous-source-ordinal-v1",
        "shard_count": shard_count,
        "workers_per_shard": workers_per_shard,
        "shards": shards,
    }
    return {
        **identity,
        "plan_id": hashlib.sha256(_canonical_json_bytes(identity)).hexdigest(),
    }


def select_full_shard(
    descriptors: Iterable[SourceDescriptor],
    episode_audit: Iterable[dict[str, Any]],
    plan: dict[str, Any],
    shard_index: int,
) -> tuple[list[SourceDescriptor], list[dict[str, Any]], tuple[int, ...]]:
    ordered = sorted(descriptors, key=lambda row: row.ordinal)
    audit = list(episode_audit)
    _validate_complete_catalog(ordered)
    _validate_episode_audit(ordered, audit)
    if plan.get("schema") != "task278-full-plan/2":
        raise ValueError("unexpected Full plan schema")
    identity = {key: value for key, value in plan.items() if key != "plan_id"}
    if hashlib.sha256(_canonical_json_bytes(identity)).hexdigest() != plan.get(
        "plan_id"
    ):
        raise ValueError("Full plan content or plan identity drifted")
    if (
        plan.get("task_id") != config.TASK_ID
        or plan.get("raw_bundle_sha256") != config.RAW_BUNDLE_SHA256
        or plan.get("census_run_id") != config.FULL_CENSUS_RUN_ID
        or plan.get("episode_audit")
        != {
            "uri": config.FULL_CENSUS_EPISODE_AUDIT_URI,
            "sha256": config.FULL_CENSUS_EPISODE_AUDIT_SHA256,
            "version_id": config.FULL_CENSUS_EPISODE_AUDIT_VERSION_ID,
        }
        or plan.get("final_s3_uri") != config.FINAL_S3_URI
        or int(plan.get("raw_episode_count", -1)) != len(ordered)
        or int(plan.get("census_candidate_count", -1))
        != config.EXPECTED_FULL_CANDIDATES
        or int(plan.get("structural_window_count", -1))
        != config.EXPECTED_STRUCTURAL_WINDOWS
        or int(plan.get("blocked_window_count", -1)) != config.EXPECTED_BLOCKED_WINDOWS
    ):
        raise ValueError("Full plan disagrees with the frozen Task/Raw/census scope")
    selection = plan.get("training_selection")
    if not isinstance(selection, dict):
        raise ValueError("Full plan has no bound training selection")
    indices = selection.get("candidate_indices")
    selection_id = selection.get("selection_id")
    ledger_sha256 = selection.get("selected_ledger_sha256")
    if (
        not isinstance(indices, list)
        or not indices
        or not _is_sha256(selection_id)
        or not _is_sha256(ledger_sha256)
        or any(
            isinstance(index, bool) or not isinstance(index, int) for index in indices
        )
        or indices != sorted(set(indices))
        or int(selection.get("selected_candidate_count", -1)) != len(indices)
        or int(plan.get("candidate_count", -1)) != len(indices)
    ):
        raise ValueError("Full plan training selection is invalid")
    expected_shards = _build_shards(
        ordered,
        audit,
        shard_count=int(plan["shard_count"]),
        selected_indices=indices,
    )
    if plan.get("shards") != expected_shards:
        raise ValueError("Full plan shard boundaries or counts drifted")
    start, end = shard_bounds(len(ordered), int(plan["shard_count"]), shard_index)
    shard_indices = tuple(
        index
        for index in indices
        if start <= index // config.SAMPLE_INDEX_EPISODE_FACTOR < end
    )
    return ordered[start:end], audit[start:end], shard_indices


def load_full_plan(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Full plan must be a JSON object")
    return value
