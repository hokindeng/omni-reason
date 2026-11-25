#!/usr/bin/env python3
"""Audit Task_450 four-file samples and exact decoded Input prefixes."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample_directory
from src import config
from src.assets import (
    asset_record,
    canonical_raw_uri,
    load_population,
    resolve_asset,
)
from src.render import (
    assert_exact_decoded_prefix,
    assert_runtime_versions,
    probe_video,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--asset-inventory", required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--failure-root")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    assert_runtime_versions()

    output_root = Path(args.output_root)
    sample_dirs = sorted(
        path for path in output_root.iterdir()
        if path.is_dir()
        and path.name.startswith(f"{config.TASK_ID}_{config.TASK_NAME}_")
    )
    failure_paths = (
        sorted(Path(args.failure_root).glob("*.json")) if args.failure_root else []
    )
    if not sample_dirs and not failure_paths:
        raise ValueError("audit found no Task_450 samples or failures")
    seen_candidates: set[int] = set()
    seen_fingerprints: set[str] = set()
    population = load_population(
        str(Path(args.source_root).resolve()),
        str(Path(args.asset_inventory).resolve()),
    )
    rows = []
    for sample_dir in sample_dirs:
        metadata = validate_sample_directory(
            sample_dir,
            expected_commit=args.expected_commit,
            expected_prompt=config.PROMPT,
        )
        candidate = metadata["optional"]["candidate_index"]
        record = asset_record(population, candidate)
        variant = config.trajectory_variant_for_uid(record.uid)
        _, asset = resolve_asset(args.asset_root, record)
        if metadata["source"]["sample_id"] != asset["uid"]:
            raise ValueError("metadata source UID differs from candidate mapping")
        if metadata["source"]["uri"] != canonical_raw_uri(record):
            raise ValueError("metadata source URI differs from candidate mapping")
        if metadata["optional"]["asset_sha256"] != asset["sha256"]:
            raise ValueError("metadata source hash differs from retained asset")
        if metadata["optional"]["trajectory"]["variant"] != variant:
            raise ValueError("trajectory variant differs from candidate mapping")
        if probe_video(sample_dir / "input_video.mp4") != metadata["media"]["input"]:
            raise ValueError("Input media probe differs from metadata")
        if probe_video(sample_dir / "target_video.mp4") != metadata["media"]["target"]:
            raise ValueError("Target media probe differs from metadata")
        assert_exact_decoded_prefix(
            sample_dir / "input_video.mp4",
            sample_dir / "target_video.mp4",
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if candidate in seen_candidates or fingerprint in seen_fingerprints:
            raise ValueError("duplicate candidate or fingerprint")
        seen_candidates.add(candidate)
        seen_fingerprints.add(fingerprint)
        rows.append(
            OrderedDict(
                [
                    ("sample_id", sample_dir.name),
                    ("candidate_index", candidate),
                    ("asset_uid", asset["uid"]),
                    ("trajectory_variant", variant),
                    ("sample_fingerprint", fingerprint),
                    ("valid", True),
                ]
            )
        )
    failure_rows = []
    failure_counts: Counter[str] = Counter()
    for failure_path in failure_paths:
        failure = json.loads(failure_path.read_text(encoding="utf-8"))
        if failure.get("schema") != "task450-generation-failure/1":
            raise ValueError("failure record schema differs from contract")
        candidate = failure.get("candidate_index")
        config.validate_candidate_index(candidate)
        record = asset_record(population, candidate)
        expected = {
            "sample_id": config.sample_id(candidate),
            "source_uid": record.uid,
            "source_object_path": record.object_path,
            "trajectory_variant": config.trajectory_variant_for_uid(record.uid),
            "pipeline_commit": args.expected_commit,
        }
        for key, value in expected.items():
            if failure.get(key) != value:
                raise ValueError(f"failure record has mismatched {key}")
        if candidate in seen_candidates:
            raise ValueError("candidate has both a sample and a failure record")
        error_code = failure.get("error_code")
        if not isinstance(error_code, str) or error_code.startswith("unclassified_"):
            raise ValueError("failure record has unclassified error code")
        if not isinstance(failure.get("detail"), dict):
            raise TypeError("failure record detail differs from contract")
        seen_candidates.add(candidate)
        failure_counts[error_code] += 1
        failure_rows.append(
            OrderedDict(
                [
                    ("sample_id", failure["sample_id"]),
                    ("candidate_index", candidate),
                    ("asset_uid", record.uid),
                    ("trajectory_variant", expected["trajectory_variant"]),
                    ("error_code", error_code),
                    ("valid", True),
                ]
            )
        )
    attempt_count = len(rows) + len(failure_rows)
    complete = attempt_count == config.EXPECTED_FULL_SAMPLES
    if args.require_complete and not complete:
        raise ValueError(
            f"complete audit expected {config.EXPECTED_FULL_SAMPLES} attempts, "
            f"found {attempt_count}"
        )
    report = OrderedDict(
        [
            ("schema", "task450-audit/2"),
            ("task", f"{config.TASK_ID}_{config.TASK_NAME}"),
            ("expected_commit", args.expected_commit),
            ("sample_count", len(rows)),
            ("failure_count", len(failure_rows)),
            ("attempt_count", attempt_count),
            ("expected_attempt_count", config.EXPECTED_FULL_SAMPLES),
            ("complete", complete),
            (
                "failure_counts",
                OrderedDict(sorted(failure_counts.items())),
            ),
            ("samples", [] if args.summary_only else rows),
            ("failures", [] if args.summary_only else failure_rows),
            ("valid", True),
        ]
    )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8", newline="")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
