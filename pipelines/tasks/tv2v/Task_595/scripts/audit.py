#!/usr/bin/env python3
"""Audit Task 595 four-file samples and Input+Prompt functional identity."""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src import config  # noqa: E402
from src.files import sha256_file  # noqa: E402
from src.generator import validate_existing_sample, verify_source  # noqa: E402
from src.media import compare_boundary_frames, inspect_video, validate_boundary_similarity  # noqa: E402
from src.source import inspect_row, load_rows  # noqa: E402
from src.text_first import ORDER_POLICY  # noqa: E402


def parse_rows(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-rows", type=parse_rows)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify_source(args.source_jsonl)
    rows = load_rows(args.source_jsonl)
    sample_dirs = sorted(
        path for path in args.output_root.iterdir()
        if path.is_dir() and path.name.startswith(config.TASK_PREFIX + "_")
    )
    if not sample_dirs:
        raise ValueError("audit found no Task 595 samples")
    seen_rows: set[int] = set()
    seen_fingerprints: set[str] = set()
    conditions: dict[str, str] = {}
    report_rows = []
    for sample_dir in sample_dirs:
        metadata_raw = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        row_index = int(metadata_raw["optional"]["source_binding"]["row_index"])
        inspection = inspect_row(row_index, rows[row_index])
        if inspection.candidate is None:
            raise ValueError(f"sample binds an ineligible source row: {row_index}")
        metadata = validate_existing_sample(
            sample_dir,
            candidate=inspection.candidate,
            expected_commit=args.expected_commit,
        )
        if sample_dir.name != config.sample_id(row_index):
            raise ValueError("sample directory does not match the source row identity")
        if row_index in seen_rows:
            raise ValueError("duplicate source row")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in seen_fingerprints:
            raise ValueError("duplicate sample fingerprint")
        seen_rows.add(row_index)
        seen_fingerprints.add(fingerprint)
        condition = metadata["optional"]["condition_key_sha256"]
        target_digest = metadata["optional"]["decoded_media"]["target"]["decoded_sequence_sha256"]
        previous = conditions.get(condition)
        if previous is not None and previous != target_digest:
            raise ValueError("the same Input+Prompt condition maps to multiple Targets")
        if previous is not None:
            raise ValueError("duplicate Input+Prompt condition")
        conditions[condition] = target_digest
        input_media, input_facts = inspect_video(sample_dir / "input_video.mp4")
        target_media, target_facts = inspect_video(sample_dir / "target_video.mp4")
        if metadata["optional"]["render_order"]["policy"] != ORDER_POLICY:
            raise ValueError("sample render-order policy mismatch")
        boundary_similarity = compare_boundary_frames(
            sample_dir / "input_video.mp4", sample_dir / "target_video.mp4"
        )
        validate_boundary_similarity(boundary_similarity)
        if boundary_similarity != metadata["optional"]["split"]["boundary_similarity"]:
            raise ValueError("boundary-similarity facts differ from metadata")
        if input_facts["decoded_sequence_sha256"] == target_facts["decoded_sequence_sha256"]:
            raise ValueError("Input and Target decoded sequences are identical")
        report_rows.append(
            OrderedDict(
                [
                    ("sample_id", sample_dir.name),
                    ("row_index", row_index),
                    ("condition_key_sha256", condition),
                    ("sample_fingerprint", fingerprint),
                    ("payload_sha256", OrderedDict((name, sha256_file(sample_dir / name)) for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"))),
                    ("valid", True),
                ]
            )
        )
    actual_rows = [row["row_index"] for row in report_rows]
    if args.expected_rows is not None and actual_rows != args.expected_rows:
        raise ValueError(f"sample rows {actual_rows} differ from expected rows {args.expected_rows}")
    report = OrderedDict(
        [
            ("schema", "task595-dataset-audit/1"),
            ("task", config.TASK_PREFIX),
            ("expected_commit", args.expected_commit),
            ("source_file_sha256", config.SOURCE_SHA256),
            ("sample_count", len(report_rows)),
            ("payload_object_count", len(report_rows) * 4),
            ("samples", report_rows),
            ("valid", True),
        ]
    )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists() and args.output.read_text(encoding="utf-8") != text:
            raise FileExistsError("refusing to overwrite a mismatched audit report")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(text.encode("utf-8"))
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
