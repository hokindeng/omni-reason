#!/usr/bin/env python3
"""Audit a local Task_171 batch against the frozen candidate manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.sample_io import validate_task_sample  # noqa: E402
from src.pipeline.sources import (  # noqa: E402
    enumerate_candidates,
    load_selection,
    verify_local_artifact,
)


def _head_commit() -> str:
    repository_root = TASK_ROOT.parents[2]
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit local Task_171 four-file samples")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pairing-audit", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    expected_commit = args.expected_commit or _head_commit()
    pairing_audit = verify_local_artifact(
        args.pairing_audit,
        expected_bytes=config.PAIRING_AUDIT_BYTES,
        expected_sha256=config.PAIRING_AUDIT_SHA256,
    )
    candidates = enumerate_candidates(pairing_audit)
    if args.selection_file:
        selected = load_selection(args.selection_file, candidates)
    else:
        selected = []
        for path in sorted(args.output_root.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            try:
                index = int(path.name.rsplit("_", 1)[1])
                candidate = candidates[index]
            except (IndexError, ValueError) as error:
                raise ValueError(f"unexpected sample directory: {path.name}") from error
            if candidate.sample_id != path.name:
                raise ValueError(f"unexpected sample directory: {path.name}")
            selected.append(candidate)
    expected_ids = [candidate.sample_id for candidate in selected]
    observed_ids = sorted(
        path.name
        for path in args.output_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if set(observed_ids) != set(expected_ids):
        raise ValueError("output-root sample set does not match the requested audit set")

    records = []
    fingerprints: set[str] = set()
    source_windows: set[tuple[str, int, int]] = set()
    aggregate = {
        "drawable_joint_slots": 0,
        "omitted_joint_slots": 0,
        "confidence_below_0_5_slots": 0,
        "nonfinite_annotation_slots": 0,
        "out_of_frame_conf_ge_0_5_slots": 0,
        "drawn_bones": 0,
        "frames_with_no_drawable_joints": 0,
    }
    total_bytes = 0
    for candidate in selected:
        sample_dir = args.output_root / candidate.sample_id
        audit = validate_task_sample(
            sample_dir,
            expected_commit=expected_commit,
            candidate=candidate,
        )
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_window = (
            metadata["source"]["uri"],
            metadata["optional"]["window_start_frame"],
            metadata["optional"]["window_end_frame_exclusive"],
        )
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint in audited batch")
        if source_window in source_windows:
            raise ValueError("duplicate source window in audited batch")
        fingerprints.add(fingerprint)
        source_windows.add(source_window)
        summary = metadata["optional"]["annotation_summary"]
        for key in aggregate:
            aggregate[key] += summary[key]
        if (
            audit["input_video_sha256"] == audit["target_video_sha256"]
            and summary["drawable_joint_slots"] > 0
        ):
            raise ValueError("sample with drawable joints has identical Input and Target")
        sample_bytes = sum(path.stat().st_size for path in sample_dir.iterdir())
        total_bytes += sample_bytes
        records.append(
            {
                "candidate_index": candidate.index,
                "sample_id": candidate.sample_id,
                "split": candidate.split,
                "view": candidate.view,
                "window_start_frame": candidate.window_start_frame,
                "window_end_frame_exclusive": candidate.window_end_frame_exclusive,
                "sample_bytes": sample_bytes,
                **audit,
                "sample_fingerprint": fingerprint,
                "annotation_summary": summary,
            }
        )
    report = {
        "schema": "task171-local-implementation-audit/1",
        "result": "PASS",
        "formal_gate_b_evidence": False,
        "expected_commit": expected_commit,
        "pipeline_version": config.PIPELINE_VERSION,
        "candidate_capacity": len(candidates),
        "sample_count": len(records),
        "four_file_object_count": len(records) * 4,
        "total_bytes": total_bytes,
        "views": sorted({record["view"] for record in records}),
        "splits": sorted({record["split"] for record in records}),
        "aggregate_annotation_summary": aggregate,
        "records": records,
    }
    body = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
