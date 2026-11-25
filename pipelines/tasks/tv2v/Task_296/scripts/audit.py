#!/usr/bin/env python3
"""Independent inventory, four-file, Metadata, media, and selection audit for Task 296."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config
from src.pipeline.sample_io import validate_task_sample
from src.pipeline.sources import (
    build_inventory,
    load_selection,
    verify_local_artifact,
)


def full_decode(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        check=True,
        capture_output=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pairing-audit", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    pairing = verify_local_artifact(
        args.pairing_audit,
        expected_bytes=config.PAIRING_AUDIT_BYTES,
        expected_sha256=config.PAIRING_AUDIT_SHA256,
    )
    inventory = build_inventory(pairing)
    if args.selection_file:
        candidates = load_selection(args.selection_file, inventory.candidates)
    else:
        candidates = list(inventory.candidates)
    expected_dirs = {candidate.sample_id for candidate in candidates}
    observed_dirs = {path.name for path in args.output_root.iterdir() if path.is_dir()}
    if observed_dirs != expected_dirs:
        raise ValueError(f"sample directory set mismatch: {sorted(observed_dirs ^ expected_dirs)}")

    results = []
    total_frames = 0
    total_replaced_positions = 0
    for candidate in candidates:
        sample_dir = args.output_root / candidate.sample_id
        record = validate_task_sample(
            sample_dir,
            expected_commit=args.expected_commit,
            candidate=candidate,
        )
        for role in ("input", "target"):
            full_decode(sample_dir / f"{role}_video.mp4")
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        total_frames += candidate.window_frames
        total_replaced_positions += int(
            metadata["optional"]["sparse_frame_summary"]["replaced_position_count"]
        )
        results.append(record)
    audit = {
        "schema": "task296-local-audit/1",
        "result": "PASS",
        "expected_commit": args.expected_commit,
        "inventory_sha256": inventory.structural_manifest_sha256,
        "sample_count": len(results),
        "four_file_count": len(results) * 4,
        "fully_decoded_video_count": len(results) * 2,
        "sample_frames": total_frames,
        "video_frames": total_frames * 2,
        "replaced_input_positions": total_replaced_positions,
        "samples": results,
    }
    body = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
