#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.full import FULL_SPLITS, validate_full_census
from src.pipeline.pipeline import generate
from src.pipeline.source import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census", type=Path, required=True)
    for split in FULL_SPLITS:
        parser.add_argument(f"--{split}-root", type=Path, required=True)
        parser.add_argument(f"--{split}-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    args = parser.parse_args()
    if args.result.exists():
        raise SystemExit(f"refusing to overwrite existing Full result: {args.result}")
    dirty = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    if dirty:
        raise SystemExit("formal Full generation requires a clean worktree")
    head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if args.pipeline_commit != head:
        raise SystemExit("--pipeline-commit must equal clean git HEAD")
    census = json.loads(args.census.read_text(encoding="utf-8"))
    validate_full_census(census, expected_commit=head)
    split_results = {}
    expected_sample_ids: set[str] = set()
    for split in FULL_SPLITS:
        report = census["splits"][split]
        manifest_path = getattr(args, f"{split}_manifest")
        if sha256_file(manifest_path) != report["raw_manifest_sha256"]:
            raise ValueError(f"Raw manifest digest differs from frozen {split} census")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("files") != report["raw_identity"]:
            raise ValueError(f"Raw identity differs from frozen {split} census")
        requested = [
            (int(row["image_index"]), int(row["question_id"]))
            for row in report["eligible"]
        ]
        result = generate(
            raw_root=getattr(args, f"{split}_root"),
            output_root=args.output_dir,
            commit=head,
            split=split,
            requested_pairs=requested,
            raw_manifest=manifest_path,
            start_ordinal=int(report["ordinal_start"]),
        )
        observed = [
            (row["sample_id"], int(row["image_index"]), int(row["question_id"]))
            for row in result["selected"]
        ]
        expected = [
            (
                f"Task_240_scientific_plot_reasoning_visualization_{int(row['global_ordinal']):09d}",
                int(row["image_index"]),
                int(row["question_id"]),
            )
            for row in report["eligible"]
        ]
        if observed != expected:
            raise ValueError(f"Full generation differs from frozen {split} census")
        expected_sample_ids.update(row[0] for row in expected)
        split_results[split] = {
            "selected_count": result["selected_count"],
            "written": result["written"],
            "skipped": result["skipped"],
            "start_ordinal": result["start_ordinal"],
            "stop_ordinal_exclusive": result["stop_ordinal_exclusive"],
        }
    observed_entries = {path.name for path in args.output_dir.iterdir()}
    if observed_entries != expected_sample_ids:
        missing = sorted(expected_sample_ids - observed_entries)[:10]
        extra = sorted(observed_entries - expected_sample_ids)[:10]
        raise ValueError(
            f"Full output inventory mismatch: missing={missing!r} extra={extra!r}"
        )
    summary = {
        "schema": "task240-plotqa-full-result/1",
        "pipeline_commit": head,
        "census_sha256": census["identity"]["census_sha256"],
        "publisher_plot_count": census["publisher_plot_count"],
        "selected_count": census["eligible_count"],
        "excluded_count": census["excluded_count"],
        "output_sample_count": len(observed_entries),
        "splits": split_results,
    }
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
