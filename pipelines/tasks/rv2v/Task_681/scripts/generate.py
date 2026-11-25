#!/usr/bin/env python3
"""List or create the frozen Gate B Task 681 Validation samples."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import generate  # noqa: E402
from src.source import ROOT as TASK_ROOT, candidates, sha256_file, source_lock  # noqa: E402


def exact_clean_head(commit: str) -> None:
    repo = ROOT.parents[2]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if head != commit:
        raise ValueError("expected producing commit differs from live HEAD")
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    if status:
        raise ValueError("formal generation requires a clean exact commit")


def frozen_selection(census: Path) -> list[dict]:
    path = TASK_ROOT / "source_manifests/gate-b-selection.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    requested = {row["candidate_id"]: row for row in frozen["selected"]}
    if len(requested) != len(frozen["selected"]):
        raise ValueError("duplicate selected candidate ID")
    observed = []
    for row in candidates(census):
        selected = requested.get(row["candidate_id"])
        if selected is not None:
            if selected != row:
                raise ValueError("selected exact-version source candidate differs")
            observed.append(selected)
    if len(observed) != len(requested):
        raise ValueError("selected candidate is absent from source census")
    lock = source_lock()
    selected_sources = {(row["task_id"], row["episode_id"]): row for row in lock["selected_source_objects"]}
    for row in observed:
        source = selected_sources[(row["task_id"], row["episode_id"])]
        if source["key"] != row["source_key"] or source["sha256"] != row["source_sha256"]:
            raise ValueError("selected source differs from S3 Raw lock")
    return observed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["list", "generate"], required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expected-commit")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    rows = frozen_selection(args.census)
    if args.mode == "list":
        print(json.dumps(rows, indent=2))
        return
    if not all((args.video_root, args.output_root, args.expected_commit, args.report)):
        parser.error("generate requires --video-root, --output-root, --expected-commit and --report")
    exact_clean_head(args.expected_commit)
    results = []
    for row in rows:
        video = args.video_root / str(row["task_id"]) / str(row["episode_id"]) / "head_color.mp4"
        result = generate(row, video, args.output_root, args.expected_commit)
        results.append(result)
        print(result, flush=True)
    report = {"schema": "task681-validation-generation-audit/1",
              "producing_commit": args.expected_commit,
              "selection_sha256": sha256_file(TASK_ROOT / "source_manifests/gate-b-selection.json"),
              "sample_count": len(results), "samples": results}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        existing = json.loads(args.report.read_text(encoding="utf-8"))
        if existing["producing_commit"] != report["producing_commit"] or existing["selection_sha256"] != report["selection_sha256"] or existing["sample_count"] != len(results):
            raise ValueError("existing report identity differs")
    else:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
