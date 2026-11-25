"""Content-addressed planning for the complete Task 278 feature census."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from . import config


PLAN_SCHEMA = "task278-training-feature-census-plan/1"


def _is_lowercase_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _validate_candidate_scope(candidate_rows: list[dict[str, Any]]) -> list[int]:
    if len(candidate_rows) != config.EXPECTED_FULL_CANDIDATES:
        raise ValueError("training feature plan requires the frozen candidate census")
    counts = [0] * config.EXPECTED_SOURCE_EPISODES
    previous_index = -1
    sample_ids: set[str] = set()
    for row in candidate_rows:
        candidate_index = int(row["candidate_index"])
        source_ordinal = int(row["source_ordinal"])
        sample_id = str(row["sample_id"])
        if (
            candidate_index <= previous_index
            or not 0 <= source_ordinal < config.EXPECTED_SOURCE_EPISODES
            or candidate_index // config.SAMPLE_INDEX_EPISODE_FACTOR
            != source_ordinal
            or sample_id in sample_ids
        ):
            raise ValueError("candidate ledger identity or ordering drifted")
        previous_index = candidate_index
        sample_ids.add(sample_id)
        counts[source_ordinal] += 1
    return counts


def build_training_feature_plan(
    candidate_rows: Iterable[dict[str, Any]],
    *,
    source_inventory_sha256: str,
    producing_commit: str,
    screening_policy_id: str,
    shard_count: int,
    workers_per_shard: int,
) -> dict[str, Any]:
    """Freeze exact contiguous source ranges and their verified candidate weights."""

    rows = list(candidate_rows)
    counts_by_source = _validate_candidate_scope(rows)
    if not _is_lowercase_sha256(source_inventory_sha256):
        raise ValueError("source inventory SHA-256 is invalid")
    if len(producing_commit) != 40 or any(
        character not in "0123456789abcdef" for character in producing_commit
    ):
        raise ValueError("producing commit is invalid")
    if not _is_lowercase_sha256(screening_policy_id):
        raise ValueError("screening policy ID is invalid")
    if not 1 <= shard_count <= min(
        config.MAX_FULL_SHARDS, config.EXPECTED_SOURCE_EPISODES
    ):
        raise ValueError("training feature shard count is outside the supported range")
    if not 1 <= workers_per_shard <= config.MAX_GENERATION_WORKERS:
        raise ValueError("training feature worker count is outside the supported range")

    shards = []
    for shard_index in range(shard_count):
        start = config.EXPECTED_SOURCE_EPISODES * shard_index // shard_count
        end = config.EXPECTED_SOURCE_EPISODES * (shard_index + 1) // shard_count
        shards.append(
            {
                "shard_index": shard_index,
                "source_ordinal_start_inclusive": start,
                "source_ordinal_end_exclusive": end,
                "source_episode_count": end - start,
                "candidate_count": sum(counts_by_source[start:end]),
            }
        )
    if sum(int(shard["candidate_count"]) for shard in shards) != len(rows):
        raise ValueError("training feature shard weights do not cover the candidate ledger")

    identity = {
        "schema": PLAN_SCHEMA,
        "task_id": config.TASK_ID,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "source_inventory_sha256": source_inventory_sha256,
        "raw_bundle_sha256": config.RAW_BUNDLE_SHA256,
        "candidate_ledger": {
            "uri": config.FULL_CENSUS_CANDIDATE_LEDGER_URI,
            "sha256": config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
            "version_id": config.FULL_CENSUS_CANDIDATE_LEDGER_VERSION_ID,
            "rows": config.EXPECTED_FULL_CANDIDATES,
        },
        "screening_policy_id": screening_policy_id,
        "partition_rule": "contiguous-source-ordinal-v1",
        "source_episode_count": config.EXPECTED_SOURCE_EPISODES,
        "candidate_count": len(rows),
        "shard_count": shard_count,
        "workers_per_shard": workers_per_shard,
        "shards": shards,
    }
    run_id = hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()
    return {
        **identity,
        "run_id": run_id,
        "s3_uri": f"{config.TRAINING_FEATURE_CENSUS_S3_ROOT}/{run_id}",
    }


def select_training_feature_shard(
    plan: dict[str, Any], shard_index: int
) -> tuple[int, int]:
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("unexpected training feature plan schema")
    shards = plan.get("shards")
    if (
        not isinstance(shards, list)
        or not 0 <= shard_index < len(shards)
        or int(plan.get("shard_count", -1)) != len(shards)
    ):
        raise ValueError("training feature shard index is outside the plan")
    shard = shards[shard_index]
    if not isinstance(shard, dict) or int(shard.get("shard_index", -1)) != shard_index:
        raise ValueError("training feature shard identity drifted")
    start = int(shard["source_ordinal_start_inclusive"])
    end = int(shard["source_ordinal_end_exclusive"])
    if not 0 <= start < end <= config.EXPECTED_SOURCE_EPISODES:
        raise ValueError("training feature shard bounds are invalid")
    return start, end
