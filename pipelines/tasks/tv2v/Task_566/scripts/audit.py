#!/usr/bin/env python3
"""Independently audit every declared Task 566 sample directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.media import audit_pair  # noqa: E402
from pipeline.pipeline import Task566Pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--allow-smoke-only", action="store_true")
    arguments = parser.parse_args()
    pipeline = Task566Pipeline(
        arguments.inventory,
        arguments.samples / "_source-unused",
        arguments.samples,
        commit=arguments.commit,
        allow_smoke_only=arguments.allow_smoke_only,
    )
    records = []
    answer_positions: dict[str, int] = {label: 0 for label in ("A", "B", "C", "D")}
    for directory in sorted(
        path
        for path in arguments.samples.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    ):
        pipeline.validate_task_sample(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        result = audit_pair(
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            metadata["optional"]["caption_layout"]["band_height"],
        )
        correct_label = metadata["optional"]["correct_option_label"]
        answer_positions[correct_label] += 1
        records.append(
            {
                "sample_id": directory.name,
                "caption_sha256": metadata["optional"]["caption_sha256"],
                "choice_set_sha256": metadata["optional"]["choice_set_sha256"],
                "correct_option_label": correct_label,
                "option_count": len(metadata["optional"]["caption_options"]),
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                **result,
            }
        )
    if not records:
        raise ValueError("audit found no samples")
    print(
        json.dumps(
            {
                "schema_version": "task566-audit/1",
                "sample_count": len(records),
                "correct_option_position_counts": answer_positions,
                "samples": records,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
