#!/usr/bin/env python3
"""Measure and screen an explicit immutable Task 278 source-ordinal scope."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ledger", type=Path, required=True)
    parser.add_argument("--screening-policy", type=Path)
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Benchmark/calibrate raw metrics without assigning screening outcomes",
    )
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--source-ordinal",
        action="append",
        type=nonnegative_int,
        help="Exact source ordinal; repeat for a bounded benchmark",
    )
    scope.add_argument(
        "--shard-count",
        type=nonnegative_int,
        help="Number of contiguous shards in the frozen formal plan",
    )
    parser.add_argument("--shard-index", type=nonnegative_int)
    parser.add_argument("--expected-run-id")
    parser.add_argument("--workers", type=nonnegative_int, default=1)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--raw-local-root", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Allow a dirty local checkout for a non-published calibration benchmark",
    )
    parser.add_argument(
        "--publish-s3",
        action="store_true",
        help="Create and verify immutable formal shard artifacts under the plan S3 URI",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a formal shard from its verified episode-boundary ledgers",
    )
    args = parser.parse_args()

    from src.pipeline import config
    from core import resolve_clean_commit
    from src.pipeline.census_shards import publish_file_create_only
    from src.pipeline.sources import (
        create_s3_client,
        load_source_catalog,
        resolve_sources,
    )
    from src.pipeline.training_feature_shards import (
        build_training_feature_plan,
        select_training_feature_shard,
    )
    from src.pipeline.training_features import (
        apply_screening_policy,
        extract_candidate_metrics,
        load_screening_policy,
    )
    from src.pipeline.training_selection import (
        canonical_jsonl_bytes,
        load_jsonl,
        sha256_file,
    )

    if args.metrics_only == bool(args.screening_policy):
        parser.error(
            "use --metrics-only or --screening-policy, but not both or neither"
        )
    if not 1 <= args.workers <= config.MAX_GENERATION_WORKERS:
        parser.error(
            f"--workers must be in [1, {config.MAX_GENERATION_WORKERS}]"
        )
    if args.expected_run_id is not None and (
        len(args.expected_run_id) != 64
        or any(
            character not in "0123456789abcdef"
            for character in args.expected_run_id
        )
    ):
        parser.error("--expected-run-id must be a lowercase SHA-256")
    if args.source_ordinal is not None:
        if not args.metrics_only or not args.local_only or args.publish_s3:
            parser.error(
                "explicit source ordinals are only for local metrics-only calibration"
            )
        if args.shard_index is not None or args.expected_run_id is not None:
            parser.error("benchmark scope cannot include formal shard arguments")
        if args.resume:
            parser.error("--resume is available only for formal shards")
        if len(set(args.source_ordinal)) != len(args.source_ordinal):
            parser.error("--source-ordinal values must be unique")
        requested_ordinals = tuple(sorted(args.source_ordinal))
        scope_record: dict[str, object] = {
            "kind": "explicit-source-ordinals",
            "source_ordinals": list(requested_ordinals),
        }
    else:
        if args.metrics_only or args.local_only:
            parser.error("formal shards require a screening policy and clean checkout")
        if args.shard_index is None or args.expected_run_id is None:
            parser.error(
                "formal shards require --shard-index and --expected-run-id"
            )
        if args.shard_count < 1:
            parser.error("--shard-count must be positive")
        requested_ordinals = ()
        scope_record = {}

    policy = None if args.metrics_only else load_screening_policy(args.screening_policy)
    if args.local_only:
        producing_commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
    else:
        producing_commit = resolve_clean_commit(REPOSITORY_ROOT)
    candidate_rows = load_jsonl(
        args.candidate_ledger,
        expected_sha256=config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
    )
    client = create_s3_client(args.aws_profile)
    catalog, source_inventory_sha256 = load_source_catalog(client=client)
    formal_plan = None
    if policy is not None:
        formal_plan = build_training_feature_plan(
            candidate_rows,
            source_inventory_sha256=source_inventory_sha256,
            producing_commit=producing_commit,
            screening_policy_id=str(policy["policy_id"]),
            shard_count=args.shard_count,
            workers_per_shard=args.workers,
        )
        if formal_plan["run_id"] != args.expected_run_id:
            raise ValueError(
                f"expected run ID {args.expected_run_id}, "
                f"computed {formal_plan['run_id']}"
            )
        start, end = select_training_feature_shard(formal_plan, args.shard_index)
        requested_ordinals = tuple(range(start, end))
        scope_record = {
            "kind": "frozen-contiguous-source-ordinal-shard",
            "training_feature_census_run_id": formal_plan["run_id"],
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "start_inclusive": start,
            "end_exclusive": end,
        }

    candidates_by_source: dict[int, list[dict[str, object]]] = defaultdict(list)
    requested_set = set(requested_ordinals)
    for row in candidate_rows:
        source_ordinal = int(row["source_ordinal"])
        if source_ordinal in requested_set:
            candidates_by_source[source_ordinal].append(row)

    by_ordinal = {descriptor.ordinal: descriptor for descriptor in catalog}
    args.output_root.mkdir(parents=True, exist_ok=args.resume)
    args.cache_root.mkdir(parents=True, exist_ok=True)
    metric_path = args.output_root / "training-metrics.jsonl"
    feature_path = args.output_root / "training-features.jsonl"
    progress_path = args.output_root / "progress.json"
    result_path = args.output_root / "result.json"
    shard_root = (
        None
        if formal_plan is None
        else f"{formal_plan['s3_uri']}/shards/shard-{args.shard_index:03d}"
    )
    if args.resume and result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            result.get("schema") != "task278-training-feature-census-result/1"
            or result.get("result") != "PASS"
            or result.get("training_feature_census_run_id")
            != formal_plan["run_id"]
            or result.get("producing_commit") != producing_commit
            or result.get("screening_policy_id") != policy["policy_id"]
            or result.get("scope", {}).get("shard_index") != args.shard_index
        ):
            raise ValueError("completed formal resume result identity drifted")
        for label, path in (
            ("metric_ledger", metric_path),
            ("feature_ledger", feature_path),
        ):
            record = result.get(label, {})
            if (
                not path.exists()
                or sha256_file(path) != record.get("sha256")
                or path.stat().st_size != int(record.get("bytes", -1))
            ):
                raise ValueError("completed formal resume ledger identity drifted")
        printable_result = result
        if args.publish_s3:
            publications = {
                "metric_ledger": publish_file_create_only(
                    metric_path,
                    f"{shard_root}/{metric_path.name}",
                    client=client,
                    content_type="application/x-ndjson",
                ),
                "feature_ledger": publish_file_create_only(
                    feature_path,
                    f"{shard_root}/{feature_path.name}",
                    client=client,
                    content_type="application/x-ndjson",
                ),
            }
            if publications != result.get("published_artifacts"):
                raise ValueError("completed formal resume publication identity drifted")
            result_receipt = publish_file_create_only(
                result_path,
                f"{shard_root}/{result_path.name}",
                client=client,
                content_type="application/json",
            )
            printable_result = {**result, "result_publication": result_receipt}
        print(json.dumps(printable_result, ensure_ascii=False, indent=2))
        return 0
    completed_episode_count = 0
    metric_count = feature_count = 0
    previous_elapsed = 0.0
    if args.resume and metric_path.exists():
        if policy is None or not feature_path.exists():
            raise ValueError("formal resume artifact set is incomplete or already final")
        from src.pipeline.training_features import FEATURE_ROW_SCHEMA, METRIC_ROW_SCHEMA

        expected_rows = (
            row
            for ordinal in requested_ordinals
            for row in candidates_by_source.get(ordinal, [])
        )
        with metric_path.open("rb") as metric_input, feature_path.open(
            "rb"
        ) as feature_input:
            for metric_line, feature_line in zip(
                metric_input, feature_input, strict=True
            ):
                metric = json.loads(metric_line)
                feature = json.loads(feature_line)
                expected = next(expected_rows, None)
                if (
                    expected is None
                    or metric.get("schema") != METRIC_ROW_SCHEMA
                    or feature.get("schema") != FEATURE_ROW_SCHEMA
                    or feature.get("screening_policy_id") != policy["policy_id"]
                    or metric_line != canonical_jsonl_bytes([metric])
                    or feature_line != canonical_jsonl_bytes([feature])
                    or any(
                        metric.get(key) != expected.get(key)
                        or feature.get(key) != expected.get(key)
                        for key in (
                            "candidate_index",
                            "sample_id",
                            "episode_id",
                            "source_ordinal",
                        )
                    )
                ):
                    raise ValueError("formal resume ledger identity drifted")
                metric_count += 1
                feature_count += 1
        cumulative = 0
        for ordinal in requested_ordinals:
            next_count = cumulative + len(candidates_by_source.get(ordinal, []))
            if next_count > metric_count:
                break
            cumulative = next_count
            completed_episode_count += 1
        if cumulative != metric_count:
            raise ValueError("formal resume ledger stops inside a source episode")
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if (
                progress.get("training_feature_census_run_id")
                != formal_plan["run_id"]
                or progress.get("shard_index") != args.shard_index
                or progress.get("completed_source_episode_count")
                != completed_episode_count
                or progress.get("completed_candidate_count") != metric_count
            ):
                raise ValueError("formal resume progress identity drifted")
            previous_elapsed = float(progress.get("elapsed_seconds", 0.0))
    elif args.resume and any(
        path.exists() for path in (feature_path, progress_path, result_path)
    ):
        raise ValueError("formal resume artifact set is incomplete")
    started = time.monotonic()
    metric_file = metric_path.open("ab" if args.resume else "xb")
    feature_file = (
        None
        if args.metrics_only
        else feature_path.open("ab" if args.resume else "xb")
    )

    def write_progress() -> None:
        if formal_plan is None:
            return
        elapsed = previous_elapsed + max(time.monotonic() - started, 0.0)
        progress = {
            "schema": "task278-training-feature-census-progress/1",
            "training_feature_census_run_id": formal_plan["run_id"],
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "completed_source_episode_count": completed_episode_count,
            "total_source_episode_count": len(requested_ordinals),
            "completed_candidate_count": metric_count,
            "total_candidate_count": sum(
                len(candidates_by_source.get(ordinal, []))
                for ordinal in requested_ordinals
            ),
            "elapsed_seconds": round(elapsed, 6),
        }
        temporary = progress_path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(progress, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(progress_path)

    def measure_episode(
        source_ordinal: int,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        descriptor = by_ordinal[source_ordinal]
        episode_candidates = candidates_by_source.get(source_ordinal, [])
        if not episode_candidates:
            return [], []
        if args.raw_local_root is None:
            scratch = tempfile.TemporaryDirectory(
                prefix=f"task278-feature-{source_ordinal:05d}-",
                dir=args.cache_root,
            )
            source_root = Path(scratch.name)
        else:
            scratch = None
            source_root = args.cache_root / "raw"
        try:
            source = resolve_sources(
                [descriptor],
                client=client,
                cache_root=source_root,
                raw_local_root=args.raw_local_root,
            )[0]
            metrics = extract_candidate_metrics(source.video_path, episode_candidates)
            features = [] if policy is None else apply_screening_policy(metrics, policy)
            return metrics, features
        finally:
            if scratch is not None:
                scratch.cleanup()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            remaining_ordinals = requested_ordinals[completed_episode_count:]
            for batch_start in range(0, len(remaining_ordinals), args.workers):
                batch = remaining_ordinals[batch_start : batch_start + args.workers]
                futures = [executor.submit(measure_episode, ordinal) for ordinal in batch]
                for future in futures:
                    metrics, features = future.result()
                    metric_file.write(canonical_jsonl_bytes(metrics))
                    if feature_file is not None:
                        feature_file.write(canonical_jsonl_bytes(features))
                    metric_count += len(metrics)
                    feature_count += len(features)
                metric_file.flush()
                if feature_file is not None:
                    feature_file.flush()
                completed_episode_count += len(batch)
                write_progress()
    finally:
        metric_file.close()
        if feature_file is not None:
            feature_file.close()
    expected_candidates = sum(
        len(candidates_by_source.get(ordinal, [])) for ordinal in requested_ordinals
    )
    if metric_count != expected_candidates or (
        policy is not None and metric_count != feature_count
    ):
        raise ValueError("feature census did not cover the exact candidate scope")
    elapsed = previous_elapsed + max(time.monotonic() - started, 0.000001)
    identity = {
        "schema": (
            "task278-training-metric-benchmark/1"
            if policy is None
            else "task278-training-feature-census-result/1"
        ),
        "task_id": config.TASK_ID,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "raw_bundle_sha256": config.RAW_BUNDLE_SHA256,
        "source_inventory_sha256": source_inventory_sha256,
        "candidate_ledger": {
            "uri": config.FULL_CENSUS_CANDIDATE_LEDGER_URI,
            "sha256": config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
            "version_id": config.FULL_CENSUS_CANDIDATE_LEDGER_VERSION_ID,
            "rows": config.EXPECTED_FULL_CANDIDATES,
        },
        "screening_policy_id": None if policy is None else policy["policy_id"],
        "training_feature_census_run_id": (
            None if formal_plan is None else formal_plan["run_id"]
        ),
        "workers": args.workers,
        "scope": scope_record,
        "source_episode_count": len(requested_ordinals),
        "candidate_count": metric_count,
        "metric_ledger": {
            "path": metric_path.name,
            "bytes": metric_path.stat().st_size,
            "rows": metric_count,
            "sha256": sha256_file(metric_path),
        },
    }
    if policy is not None:
        identity["feature_ledger"] = {
            "path": feature_path.name,
            "bytes": feature_path.stat().st_size,
            "rows": feature_count,
            "sha256": sha256_file(feature_path),
        }
    if args.publish_s3:
        identity["published_artifacts"] = {
            "metric_ledger": publish_file_create_only(
                metric_path,
                f"{shard_root}/{metric_path.name}",
                client=client,
                content_type="application/x-ndjson",
            ),
            "feature_ledger": publish_file_create_only(
                feature_path,
                f"{shard_root}/{feature_path.name}",
                client=client,
                content_type="application/x-ndjson",
            ),
        }
    result = {
        **identity,
        "run_id": hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "elapsed_seconds": round(elapsed, 6),
        "episodes_per_second": round(len(requested_ordinals) / elapsed, 9),
        "candidates_per_second": round(metric_count / elapsed, 9),
        "result": "PASS",
    }
    with result_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    printable_result = result
    if args.publish_s3:
        result_receipt = publish_file_create_only(
            result_path,
            f"{shard_root}/{result_path.name}",
            client=client,
            content_type="application/json",
        )
        printable_result = {**result, "result_publication": result_receipt}
    print(json.dumps(printable_result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
