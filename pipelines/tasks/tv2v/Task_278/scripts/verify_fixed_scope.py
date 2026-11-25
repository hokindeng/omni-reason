#!/usr/bin/env python3
"""Verify the exact read-only Task 278 training-screening benchmark scope."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
EXPECTED_SOURCE_ORDINALS = (5319, 20496, 22087, 26530)
EXPECTED_ROWS_BY_SOURCE = {5319: 22, 20496: 22, 22087: 22, 26530: 21}
EXPECTED_CANDIDATE_ROWS = 672_511
EXPECTED_CANDIDATE_LEDGER_SHA256 = (
    "fd1f4456031c28cee05b59779ac496db83e278293c2e4c211b63cb86485d02bb"
)
EXPECTED_RAW_BUNDLE_SHA256 = (
    "57078a6ed2d599a915d8d8c7c2adb691e47fc47b4ad413b15c377d3665ab1276"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_head() -> str:
    head = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    task_relative = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
    tree_rows = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "ls-tree", "-r", head, "--", task_relative],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    expected: dict[str, tuple[str, str]] = {}
    for line in tree_rows.splitlines():
        metadata, path = line.split("\t", 1)
        mode, object_type, object_id = metadata.split(" ")
        if object_type != "blob":
            raise ValueError("fixed-scope Task tree contains a non-blob leaf")
        expected[path] = (mode, object_id)
    actual: dict[str, tuple[str, str]] = {}
    for path in TASK_ROOT.rglob("*"):
        relative_parts = path.relative_to(TASK_ROOT).parts
        if (
            not path.is_file()
            or any(
                part in {"__pycache__", ".pytest_cache", ".ruff_cache"}
                for part in relative_parts
            )
            or path.suffix == ".pyc"
        ):
            continue
        relative = path.relative_to(REPOSITORY_ROOT).as_posix()
        mode = "100755" if os.access(path, os.X_OK) else "100644"
        object_id = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "hash-object", str(path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
        actual[relative] = (mode, object_id)
    if actual != expected:
        raise ValueError("fixed-scope Task tree does not match the exact producing commit")
    return head


def _verify_candidate_ledger(path: Path) -> None:
    if _sha256_file(path) != EXPECTED_CANDIDATE_LEDGER_SHA256:
        raise ValueError("fixed-scope candidate ledger SHA-256 drifted")
    total_rows = 0
    counts: Counter[int] = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            total_rows += 1
            source_ordinal = int(row["source_ordinal"])
            if source_ordinal in EXPECTED_ROWS_BY_SOURCE:
                counts[source_ordinal] += 1
    if total_rows != EXPECTED_CANDIDATE_ROWS or dict(counts) != EXPECTED_ROWS_BY_SOURCE:
        raise ValueError("fixed-scope candidate ledger count or source scope drifted")


def _verify_after(output_root: Path, *, producing_commit: str, workers: int) -> None:
    result_path = output_root / "result.json"
    metric_path = output_root / "training-metrics.jsonl"
    feature_path = output_root / "training-features.jsonl"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        result.get("schema") != "task278-training-metric-benchmark/1"
        or result.get("task_id") != "Task_278"
        or result.get("producing_commit") != producing_commit
        or result.get("raw_bundle_sha256") != EXPECTED_RAW_BUNDLE_SHA256
        or result.get("candidate_ledger", {}).get("sha256")
        != EXPECTED_CANDIDATE_LEDGER_SHA256
        or result.get("screening_policy_id") is not None
        or result.get("training_feature_census_run_id") is not None
        or result.get("workers") != workers
        or result.get("scope")
        != {
            "kind": "explicit-source-ordinals",
            "source_ordinals": list(EXPECTED_SOURCE_ORDINALS),
        }
        or result.get("source_episode_count") != len(EXPECTED_SOURCE_ORDINALS)
        or result.get("candidate_count") != sum(EXPECTED_ROWS_BY_SOURCE.values())
        or result.get("result") != "PASS"
        or "published_artifacts" in result
        or "feature_ledger" in result
        or feature_path.exists()
    ):
        raise ValueError("fixed-scope benchmark result identity drifted")
    metric_record = result.get("metric_ledger", {})
    if (
        metric_record.get("path") != metric_path.name
        or metric_record.get("rows") != sum(EXPECTED_ROWS_BY_SOURCE.values())
        or metric_record.get("bytes") != metric_path.stat().st_size
        or metric_record.get("sha256") != _sha256_file(metric_path)
    ):
        raise ValueError("fixed-scope metric ledger identity drifted")
    measured_counts: Counter[int] = Counter()
    with metric_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            measured_counts[int(row["source_ordinal"])] += 1
    if dict(measured_counts) != EXPECTED_ROWS_BY_SOURCE:
        raise ValueError("fixed-scope metric rows drifted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--candidate-ledger", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--producing-commit", required=True)
    args = parser.parse_args()

    if not 1 <= args.workers <= 64:
        parser.error("--workers must be in [1, 64]")
    if len(args.producing_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.producing_commit
    ):
        parser.error("--producing-commit must be a lowercase Git SHA")
    if args.candidate_ledger.is_symlink():
        raise ValueError("fixed-scope candidate ledger must not be a symlink")
    if str(args.output_root).startswith("s3://") or str(args.cache_root).startswith(
        "s3://"
    ):
        raise ValueError("fixed-scope benchmark paths must be local")
    head = _clean_head()
    if head != args.producing_commit:
        raise ValueError("fixed-scope producing commit drifted")
    _verify_candidate_ledger(args.candidate_ledger)
    if args.phase == "before":
        if args.output_root.exists():
            raise FileExistsError("fixed-scope output root must be fresh")
    else:
        _verify_after(
            args.output_root,
            producing_commit=args.producing_commit,
            workers=args.workers,
        )
    print(
        json.dumps(
            {
                "schema": "task278-training-benchmark-fixed-scope-verification/1",
                "phase": args.phase,
                "result": "PASS",
                "producing_commit": args.producing_commit,
                "candidate_ledger_sha256": EXPECTED_CANDIDATE_LEDGER_SHA256,
                "source_ordinals": list(EXPECTED_SOURCE_ORDINALS),
                "candidate_count": sum(EXPECTED_ROWS_BY_SOURCE.values()),
                "workers": args.workers,
                "mode": ["--metrics-only", "--local-only"],
                "publication_allowed": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
