#!/usr/bin/env python3
"""Audit Task_238 samples against the selected Raw manifest and Metadata 1.2."""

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
    INPUT_KEYFRAME_STRIDE_FRAMES,
    MANIFEST_URI,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.render import (
    _input_keyframe_indices,
    _normalized_strokes,
    _start_cue_frames,
    validate_pair,
)
from src.pipeline.source import derived_split, load_manifest

SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_(\d{{9}})$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_sample(sample_dir: Path, records: list[dict], expected_commit: str) -> dict:
    match = SAMPLE_ID.fullmatch(sample_dir.name)
    if match is None:
        raise ValueError("non-canonical sample directory name")
    ordinal = int(match.group(1))
    if ordinal >= len(records):
        raise ValueError("sample ordinal is outside the selected Raw manifest")
    record = records[ordinal]
    validate_sample(sample_dir, expected_commit)
    validate_pair(sample_dir / "input_video.mp4", sample_dir / "target_video.mp4")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt bytes do not match the frozen task Prompt")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    expected_source = {
        "dataset": "Google Quick, Draw! raw moderated dataset",
        "split": derived_split(record["key_id"]),
        "sample_id": record["key_id"],
        "uri": f"{MANIFEST_URI}#key_id={record['key_id']}",
    }
    if metadata["source"] != expected_source:
        raise ValueError("metadata source does not match the manifest ordinal")
    expected_optional = {
        "category": record["word"],
        "recognized": True,
        "stroke_count": len(record["drawing"]),
        "point_count": sum(len(stroke[0]) for stroke in record["drawing"]),
        "source_duration_ms": int(
            record["drawing"][-1][2][-1] - record["drawing"][0][2][0]
        ),
        "selection_score_sha256": record["selection_score_sha256"],
        "selection_rank_in_category": int(record["selection_rank_in_category"]),
        "input_temporal_mode": "start_cued_six_frame_stride_step_hold",
        "target_temporal_mode": "continuous_interpolation_after_start_cue",
        "input_keyframe_stride_frames": INPUT_KEYFRAME_STRIDE_FRAMES,
        "input_start_point_xy": list(_normalized_strokes(record)[0][0][:2]),
    }
    for key, value in expected_optional.items():
        if metadata["optional"].get(key) != value:
            raise ValueError(f"metadata optional.{key} does not match the manifest")
    drawing_frames = int(metadata["optional"]["drawing_frame_count"])
    drawing_start_frame = _start_cue_frames(drawing_frames)
    if metadata["optional"].get("drawing_start_frame") != drawing_start_frame:
        raise ValueError("metadata optional.drawing_start_frame is not canonical")
    if metadata["optional"].get("input_start_cue_frames") != drawing_start_frame:
        raise ValueError("metadata optional.input_start_cue_frames is not canonical")
    expected_keyframes = _input_keyframe_indices(drawing_frames, drawing_start_frame)
    if metadata["optional"].get("input_keyframe_indices") != expected_keyframes:
        raise ValueError("metadata optional.input_keyframe_indices is not canonical")
    if metadata["optional"].get("input_keyframe_count") != len(expected_keyframes):
        raise ValueError("metadata optional.input_keyframe_count is not canonical")
    files = {}
    for path in sorted(sample_dir.iterdir()):
        files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {
        "sample_id": sample_dir.name,
        "ordinal": ordinal,
        "source_id": record["key_id"],
        "category": record["word"],
        "split": expected_source["split"],
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")
    if args.output.exists():
        parser.error("refusing to overwrite an existing audit report")
    records = load_manifest(args.manifest)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    manifest_digest = sha256_file(args.manifest)
    if (
        selection.get("schema_version") != "task238-validation-selection/1"
        or selection.get("task") != {"id": TASK_ID, "name": TASK_NAME}
        or selection.get("manifest_sha256") != manifest_digest
    ):
        raise ValueError("selection identity does not match this task and manifest")
    expected_ids = selection.get("source_ids")
    if (
        not isinstance(expected_ids, list)
        or not expected_ids
        or not all(isinstance(source_id, str) and source_id for source_id in expected_ids)
        or len(expected_ids) != len(set(expected_ids))
        or selection.get("sample_count") != len(expected_ids)
    ):
        raise ValueError("selection report has invalid source_ids")
    actual_dirs = {
        path.name: path
        for path in args.sample_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    ordinal_by_source_id = {
        record["key_id"]: index for index, record in enumerate(records)
    }
    unknown_ids = [
        source_id for source_id in expected_ids if source_id not in ordinal_by_source_id
    ]
    if unknown_ids:
        raise ValueError(
            f"selection contains source IDs absent from the manifest: {unknown_ids}"
        )
    expected_names = [
        f"{TASK_ID}_{TASK_NAME}_{ordinal_by_source_id[source_id]:09d}"
        for source_id in expected_ids
    ]
    sample_dirs = [actual_dirs[name] for name in expected_names if name in actual_dirs]
    results = []
    failures = []
    if set(actual_dirs) != set(expected_names):
        failures.append(
            {
                "error_type": "SelectionDirectoryMismatch",
                "error": "sample directories differ from the exact selection",
                "missing": sorted(set(expected_names) - set(actual_dirs)),
                "unexpected": sorted(set(actual_dirs) - set(expected_names)),
            }
        )
    for sample_dir in sample_dirs:
        try:
            results.append(audit_sample(sample_dir, records, args.expected_commit))
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_dir.name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    observed_ids = [result["source_id"] for result in results]
    if observed_ids != expected_ids:
        failures.append(
            {"error_type": "SelectionMismatch", "error": "sample order differs from selection"}
        )
    fingerprints = [result["sample_fingerprint"] for result in results]
    if len(fingerprints) != len(set(fingerprints)):
        failures.append(
            {"error_type": "DuplicateFingerprint", "error": "duplicate sample fingerprint"}
        )
    report = {
        "schema_version": "task238-sample-audit/1",
        "pipeline_commit": args.expected_commit,
        "manifest_sha256": manifest_digest,
        "selection_sha256": sha256_file(args.selection),
        "sample_count": len(actual_dirs),
        "valid_count": len(results),
        "failure_count": len(failures),
        "unique_source_count": len(set(observed_ids)),
        "unique_fingerprint_count": len(set(fingerprints)),
        "category_counts": dict(
            sorted(Counter(result["category"] for result in results).items())
        ),
        "split_counts": dict(sorted(Counter(result["split"] for result in results).items())),
        "results": results,
        "failures": failures,
        "status": "PASS" if results and not failures else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
