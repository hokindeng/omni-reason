#!/usr/bin/env python3
"""Create the deterministic full source-row eligibility census."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src import config  # noqa: E402
from src.generator import verify_source  # noqa: E402
from src.source import PROMPT_POLICY, canonical_row_bytes, inspect_row, load_rows  # noqa: E402


EXPECTED_EXCLUSIONS = OrderedDict(
    [
        ("SOURCE_TASK_CODE_REPAIR", 2688),
        ("SOURCE_TASK_STORYBOARD_TO_CODE", 680),
        ("SOURCE_TASK_OTHER", 629),
        ("NO_COMPLETE_MANIM_CODE", 2),
        ("UNVERIFIED_VISUAL_CONTEXT", 40),
    ]
)


def write_create_only(path: Path, content: bytes) -> str:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"refusing to replace mismatched census artifact: {path}")
        return "validated-existing"
    path.write_bytes(content)
    return "written"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    verify_source(args.source_jsonl)
    rows = load_rows(args.source_jsonl)
    eligible = []
    excluded = []
    reason_counts: dict[str, int] = {}
    for row_index, row in enumerate(rows):
        inspection = inspect_row(row_index, row)
        if inspection.candidate is not None:
            eligible.append(inspection.candidate.to_dict())
            continue
        for reason in inspection.reason_codes:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        excluded.append(
            OrderedDict(
                [
                    ("row_index", row_index),
                    ("row_sha256", hashlib.sha256(canonical_row_bytes(row)).hexdigest()),
                    ("reason_codes", list(inspection.reason_codes)),
                ]
            )
        )
    if len(rows) != 6023 or len(eligible) != 1984 or reason_counts != EXPECTED_EXCLUSIONS:
        raise ValueError("source census differs from the reviewed frozen census")
    summary = OrderedDict(
        [
            ("schema", "task595-source-census/2"),
            ("prompt_policy", PROMPT_POLICY),
            ("dataset", config.SOURCE_DATASET),
            ("revision", config.SOURCE_REVISION),
            ("source_file", config.SOURCE_FILE),
            ("source_file_bytes", config.SOURCE_BYTES),
            ("source_file_sha256", config.SOURCE_SHA256),
            ("rows_observed", len(rows)),
            ("eligible_count", len(eligible)),
            ("excluded_count", len(excluded)),
            ("reason_counts", reason_counts),
        ]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary.json": (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        "eligible.jsonl": b"".join(
            (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            for row in eligible
        ),
        "excluded.jsonl": b"".join(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            for row in excluded
        ),
    }
    status = {name: write_create_only(args.output_dir / name, content) for name, content in outputs.items()}
    print(json.dumps({"summary": summary, "outputs": status}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
