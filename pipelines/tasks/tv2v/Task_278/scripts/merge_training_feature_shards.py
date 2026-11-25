#!/usr/bin/env python3
"""Merge complete Task 278 training-feature shards in exact candidate order."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def _load_result(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"shard result must be an object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ledger", type=Path, required=True)
    parser.add_argument("--shard-result", action="append", type=Path, required=True)
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--publish-s3", action="store_true")
    parser.add_argument("--aws-profile")
    args = parser.parse_args()
    if len(args.expected_run_id) != 64 or any(
        character not in "0123456789abcdef" for character in args.expected_run_id
    ):
        parser.error("--expected-run-id must be a lowercase SHA-256")

    from src.pipeline import config
    from src.pipeline.census_shards import publish_file_create_only
    from src.pipeline.sources import create_s3_client
    from src.pipeline.training_features import FEATURE_ROW_SCHEMA, METRIC_ROW_SCHEMA
    from src.pipeline.training_selection import (
        canonical_jsonl_bytes,
        load_jsonl,
        sha256_file,
    )

    candidate_rows = load_jsonl(
        args.candidate_ledger,
        expected_sha256=config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
    )
    if len(candidate_rows) != config.EXPECTED_FULL_CANDIDATES:
        raise ValueError("candidate ledger does not contain the frozen complete census")
    shards = [(_load_result(path), path) for path in args.shard_result]
    shards.sort(key=lambda item: int(item[0]["scope"]["start_inclusive"]))
    expected_start = 0
    expected_shard_index = 0
    expected_shard_count: int | None = None
    policy_ids: set[str] = set()
    producing_commits: set[str] = set()
    source_inventories: set[str] = set()
    workers: set[int] = set()
    for result, path in shards:
        scope = result.get("scope")
        if (
            result.get("schema") != "task278-training-feature-census-result/1"
            or result.get("result") != "PASS"
            or result.get("pipeline_version") != config.PIPELINE_VERSION
            or result.get("training_feature_census_run_id")
            != args.expected_run_id
            or not isinstance(scope, dict)
            or scope.get("kind") != "frozen-contiguous-source-ordinal-shard"
            or scope.get("training_feature_census_run_id")
            != args.expected_run_id
            or int(scope.get("shard_index", -1)) != expected_shard_index
            or int(scope.get("start_inclusive", -1)) != expected_start
            or int(scope.get("end_exclusive", -1)) <= expected_start
            or result.get("candidate_ledger", {}).get("sha256")
            != config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256
            or result.get("raw_bundle_sha256") != config.RAW_BUNDLE_SHA256
        ):
            raise ValueError(f"feature shard scope or frozen identity drifted: {path}")
        shard_count = int(scope.get("shard_count", -1))
        if expected_shard_count is None:
            expected_shard_count = shard_count
        elif shard_count != expected_shard_count:
            raise ValueError("feature shards do not bind one shard count")
        expected_start = int(scope["end_exclusive"])
        expected_shard_index += 1
        policy_ids.add(str(result.get("screening_policy_id", "")))
        producing_commits.add(str(result.get("producing_commit", "")))
        source_inventories.add(str(result.get("source_inventory_sha256", "")))
        workers.add(int(result.get("workers", 0)))
    if expected_start != config.EXPECTED_SOURCE_EPISODES:
        raise ValueError("feature shards do not cover the complete Raw catalog")
    if expected_shard_count != len(shards):
        raise ValueError("feature shard result count does not match the frozen plan")
    if len(policy_ids) != 1 or len(next(iter(policy_ids), "")) != 64:
        raise ValueError("feature shards do not bind one screening policy")
    if len(producing_commits) != 1 or len(next(iter(producing_commits), "")) != 40:
        raise ValueError("feature shards do not bind one producing commit")
    if len(source_inventories) != 1 or len(next(iter(source_inventories), "")) != 64:
        raise ValueError("feature shards do not bind one source inventory")
    if len(workers) != 1 or next(iter(workers), 0) < 1:
        raise ValueError("feature shards do not bind one worker count")
    policy_id = next(iter(policy_ids))
    producing_commit = next(iter(producing_commits))

    args.output_root.mkdir(parents=True, exist_ok=False)
    metric_output = args.output_root / "training-metrics.jsonl"
    feature_output = args.output_root / "training-features.jsonl"
    candidate_position = 0
    with (
        metric_output.open("xb") as metric_handle,
        feature_output.open("xb") as feature_handle,
    ):
        for result, result_path in shards:
            metric_record = result["metric_ledger"]
            feature_record = result["feature_ledger"]
            metric_path = result_path.parent / str(metric_record["path"])
            feature_path = result_path.parent / str(feature_record["path"])
            if (
                sha256_file(metric_path) != metric_record["sha256"]
                or metric_path.stat().st_size != int(metric_record["bytes"])
                or sha256_file(feature_path) != feature_record["sha256"]
                or feature_path.stat().st_size != int(feature_record["bytes"])
            ):
                raise ValueError(
                    f"feature shard artifact identity drifted: {result_path}"
                )
            shard_rows = 0
            with (
                metric_path.open("rb") as metric_input,
                feature_path.open("rb") as feature_input,
            ):
                for metric_line, feature_line in zip(
                    metric_input, feature_input, strict=True
                ):
                    metric = json.loads(metric_line)
                    feature = json.loads(feature_line)
                    if (
                        metric.get("schema") != METRIC_ROW_SCHEMA
                        or feature.get("schema") != FEATURE_ROW_SCHEMA
                        or feature.get("screening_policy_id") != policy_id
                    ):
                        raise ValueError("feature shard row schema/policy drifted")
                    expected = candidate_rows[candidate_position]
                    for key in (
                        "candidate_index",
                        "sample_id",
                        "episode_id",
                        "source_ordinal",
                    ):
                        if metric.get(key) != expected.get(key) or feature.get(
                            key
                        ) != expected.get(key):
                            raise ValueError(
                                f"feature shard candidate identity drifted: {key}"
                            )
                    canonical_metric = canonical_jsonl_bytes([metric])
                    canonical_feature = canonical_jsonl_bytes([feature])
                    if (
                        metric_line != canonical_metric
                        or feature_line != canonical_feature
                    ):
                        raise ValueError("feature shard JSONL is not canonical")
                    metric_handle.write(metric_line)
                    feature_handle.write(feature_line)
                    candidate_position += 1
                    shard_rows += 1
            if (
                shard_rows != int(result["candidate_count"])
                or shard_rows != int(metric_record["rows"])
                or shard_rows != int(feature_record["rows"])
            ):
                raise ValueError("feature shard row count drifted")
    if candidate_position != config.EXPECTED_FULL_CANDIDATES:
        raise ValueError("merged feature ledger does not cover every frozen candidate")

    identity = {
        "schema": "task278-training-feature-merge/1",
        "task_id": config.TASK_ID,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "raw_bundle_sha256": config.RAW_BUNDLE_SHA256,
        "source_inventory_sha256": next(iter(source_inventories)),
        "candidate_ledger": {
            "uri": config.FULL_CENSUS_CANDIDATE_LEDGER_URI,
            "sha256": config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
            "version_id": config.FULL_CENSUS_CANDIDATE_LEDGER_VERSION_ID,
            "rows": config.EXPECTED_FULL_CANDIDATES,
        },
        "screening_policy_id": policy_id,
        "training_feature_census_run_id": args.expected_run_id,
        "workers_per_shard": next(iter(workers)),
        "source_episode_count": config.EXPECTED_SOURCE_EPISODES,
        "candidate_count": candidate_position,
        "metric_ledger": {
            "path": metric_output.name,
            "bytes": metric_output.stat().st_size,
            "rows": candidate_position,
            "sha256": sha256_file(metric_output),
        },
        "feature_ledger": {
            "path": feature_output.name,
            "bytes": feature_output.stat().st_size,
            "rows": candidate_position,
            "sha256": sha256_file(feature_output),
        },
        "shard_run_ids": [str(result["run_id"]) for result, _path in shards],
    }
    client = None
    if args.publish_s3:
        client = create_s3_client(args.aws_profile)
        merged_root = (
            f"{config.TRAINING_FEATURE_CENSUS_S3_ROOT}/"
            f"{args.expected_run_id}/merged"
        )
        identity["published_artifacts"] = {
            "metric_ledger": publish_file_create_only(
                metric_output,
                f"{merged_root}/{metric_output.name}",
                client=client,
                content_type="application/x-ndjson",
            ),
            "feature_ledger": publish_file_create_only(
                feature_output,
                f"{merged_root}/{feature_output.name}",
                client=client,
                content_type="application/x-ndjson",
            ),
        }
    result = {
        **identity,
        "merge_id": hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "result": "PASS",
    }
    result_path = args.output_root / "result.json"
    with result_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    printable_result = result
    if args.publish_s3:
        result_receipt = publish_file_create_only(
            result_path,
            f"{merged_root}/{result_path.name}",
            client=client,
            content_type="application/json",
        )
        printable_result = {**result, "result_publication": result_receipt}
    print(json.dumps(printable_result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
