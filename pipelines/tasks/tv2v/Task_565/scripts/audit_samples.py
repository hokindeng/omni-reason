#!/usr/bin/env python3
"""Audit Task_565 samples against exact Raw versions and Metadata 1.2."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import FULL_COMMIT, validate_sample
from src.pipeline.config import (
    CENSUS_SHA256,
    DRAWING_FRAMES,
    FRAMES_PER_SAMPLE,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.render import (
    normalized_strokes,
    progressive_schedule,
    stroke_event_count,
    validate_pair,
)
from src.pipeline.source import derived_split, iter_candidates, load_census, source_uri

SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_(\d{{9}})$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_one(
    directory: Path,
    ordinal: int,
    locator: dict,
    record: dict,
    expected_commit: str,
) -> dict:
    match = SAMPLE_ID.fullmatch(directory.name)
    if match is None or int(match.group(1)) != ordinal:
        raise ValueError("sample directory does not match its frozen source ordinal")
    validate_sample(directory, expected_commit)
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt bytes do not match the frozen task Prompt")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    expected_source = {
        "dataset": "Google Quick, Draw! raw moderated dataset",
        "split": derived_split(record["key_id"]),
        "sample_id": record["key_id"],
        "uri": source_uri(
            locator["source_name"],
            locator["source_version_id"],
            locator["source_line_number"],
        ),
    }
    if metadata["source"] != expected_source:
        raise ValueError("metadata source identity does not match exact Raw")
    optional = metadata["optional"]
    strokes = normalized_strokes(record)
    event_count = sum(stroke_event_count(stroke) for stroke in strokes)
    expected = {
        "category": record["word"],
        "recognized": bool(record.get("recognized")),
        "stroke_count": len(strokes),
        "point_count": sum(len(stroke) for stroke in strokes),
        "contains_single_point_stroke": any(len(stroke) == 1 for stroke in strokes),
        "source_object_name": locator["source_name"],
        "source_object_version_id": locator["source_version_id"],
        "source_object_sha256": locator["source_sha256"],
        "source_line_number": locator["source_line_number"],
        "drawing_frame_count": DRAWING_FRAMES,
        "total_frame_count": FRAMES_PER_SAMPLE,
        "source_event_count": event_count,
        "stroke_schedule_mode": (
            "dedicated-stroke-intervals" if len(strokes) <= DRAWING_FRAMES
            else "contiguous-complete-stroke-batches"
        ),
        "temporal_resampling_policy": "stroke-aware-equal-sequence-budget-63-frame",
        "input_temporal_mode": "source_complete_strokes_progressive_stroke_aware_81",
        "target_temporal_mode": "reversed_complete_strokes_progressive_stroke_aware_81",
        "normalization_scope": "complete_source_drawing",
    }
    for key, value in expected.items():
        if optional.get(key) != value:
            raise ValueError(f"metadata optional.{key} does not match exact Raw")
    input_ranges = optional.get("input_stroke_frame_ranges")
    target_ranges = optional.get("target_stroke_frame_ranges")
    _, expected_input_ranges, expected_input_checkpoints = progressive_schedule(
        strokes, list(range(len(strokes)))
    )
    _, expected_target_ranges, expected_target_checkpoints = progressive_schedule(
        strokes, list(reversed(range(len(strokes))))
    )
    if input_ranges != expected_input_ranges:
        raise ValueError("Input stroke ranges do not match the exact stroke-aware schedule")
    if target_ranges != expected_target_ranges:
        raise ValueError("Target stroke ranges do not match the exact reversed schedule")
    if optional.get("input_event_checkpoints") != expected_input_checkpoints:
        raise ValueError("Input event checkpoints do not cover the exact source-order stream")
    if optional.get("target_event_checkpoints") != expected_target_checkpoints:
        raise ValueError("Target event checkpoints do not cover the exact reverse-order stream")
    if len(strokes) <= DRAWING_FRAMES:
        for ranges in (input_ranges, target_ranges):
            if any(
                left["end_frame"] >= right["start_frame"]
                for left, right in zip(ranges, ranges[1:])
            ):
                raise ValueError("adjacent strokes share a frame despite available frame budget")
    validate_pair(
        directory / "input_video.mp4",
        directory / "target_video.mp4",
        FRAMES_PER_SAMPLE,
    )
    files = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(directory.iterdir())
    }
    return {
        "sample_id": directory.name,
        "ordinal": ordinal,
        "source_id": record["key_id"],
        "category": record["word"],
        "recognized": bool(record.get("recognized")),
        "stroke_count": len(strokes),
        "point_count": sum(len(stroke) for stroke in strokes),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")
    if args.output.exists():
        parser.error("refusing to overwrite an existing audit report")
    census = load_census(args.census)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if (
        selection.get("schema_version") != "task565-validation-selection/1"
        or selection.get("task") != {"id": TASK_ID, "name": TASK_NAME}
        or selection.get("source_census_sha256") != CENSUS_SHA256
    ):
        raise ValueError("selection does not bind the frozen Task_565 census")
    selected = selection.get("samples")
    resolved = list(
        iter_candidates(census, selection=selected, raw_root=args.raw_root)
    )
    expected_names = [
        f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}" for ordinal, _, _ in resolved
    ]
    actual = {
        path.name: path
        for path in args.sample_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    failures = []
    results = []
    if set(actual) != set(expected_names):
        failures.append(
            {
                "error_type": "SelectionDirectoryMismatch",
                "missing": sorted(set(expected_names) - set(actual)),
                "unexpected": sorted(set(actual) - set(expected_names)),
            }
        )
    for ordinal, locator, record in resolved:
        name = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        if name not in actual:
            continue
        try:
            results.append(
                audit_one(actual[name], ordinal, locator, record, args.expected_commit)
            )
        except Exception as exc:
            failures.append(
                {"sample_id": name, "error_type": type(exc).__name__, "error": str(exc)}
            )
    fingerprints = [item["sample_fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        failures.append({"error_type": "DuplicateFingerprint"})
    report = {
        "schema_version": "task565-sample-audit/1",
        "pipeline_commit": args.expected_commit,
        "source_census_sha256": CENSUS_SHA256,
        "selection_sha256": sha256_file(args.selection),
        "sample_count": len(actual),
        "valid_count": len(results),
        "failure_count": len(failures),
        "unique_source_count": len({item["source_id"] for item in results}),
        "unique_fingerprint_count": len(set(fingerprints)),
        "category_counts": dict(sorted(Counter(item["category"] for item in results).items())),
        "results": results,
        "failures": failures,
        "status": "PASS" if results and not failures else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
