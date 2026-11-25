#!/usr/bin/env python3
"""Audit a complete local Task 314 TV2V Gate B roster."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import av


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import validate_metadata_set  # noqa: E402
from src import config  # noqa: E402
from src.contracts import EXPECTED_FILES, sha256_file, validate_packet  # noqa: E402
from src.selection import load_gate_b_selection  # noqa: E402


def probe(path: Path) -> dict[str, Any]:
    with av.open(str(path)) as container:
        stream_types = [stream.type for stream in container.streams]
        streams = [stream for stream in container.streams if stream.type == "video"]
        if len(streams) != 1:
            raise ValueError(f"expected one video stream: {path}")
        stream = streams[0]
        frames = list(container.decode(stream))
        return {
            "stream_types": stream_types,
            "width": int(stream.codec_context.width),
            "height": int(stream.codec_context.height),
            "fps": float(stream.average_rate),
            "time_base": str(stream.time_base),
            "start_time": int(stream.start_time or 0),
            "duration": int(stream.duration or 0),
            "num_frames": len(frames),
            "pts": [int(frame.pts) for frame in frames],
        }


def audit_sample(root: Path, window, expected_commit: str) -> dict[str, Any]:
    contract = validate_packet(root, window=window, expected_commit=expected_commit)
    names = {path.name for path in root.iterdir()}
    if names != EXPECTED_FILES:
        raise ValueError(f"non-four-file payload: {window.sample_id}")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["optional"]["rendering"]["reference_media"] is not False:
        raise ValueError("TV2V sample declares reference media")
    input_facts = probe(root / "input_video.mp4")
    target_facts = probe(root / "target_video.mp4")
    paired_keys = ("width", "height", "fps", "time_base", "start_time", "duration", "num_frames", "pts")
    if not all(input_facts[key] == target_facts[key] for key in paired_keys):
        raise ValueError(f"paired media timing differs: {window.sample_id}")
    for facts in (input_facts, target_facts):
        if facts["stream_types"] != ["video"]:
            raise ValueError(f"non-video stream found: {window.sample_id}")
        if (facts["width"], facts["height"], facts["num_frames"], facts["fps"]) != (
            config.WIDTH, config.HEIGHT, config.WINDOW_FRAMES, config.FPS
        ):
            raise ValueError(f"formal media contract differs: {window.sample_id}")
    return {
        "sample_id": window.sample_id,
        "sample_index": window.sample_index,
        "demo": window.demo,
        "start_step": window.start_step,
        "stop_step_exclusive": window.stop_step_exclusive,
        "strata": list(window.strata),
        "payload_object_count": contract["payload_object_count"],
        "paired_timing_exact": True,
        "four_file_tv2v": True,
        "payload_sha256": {name: sha256_file(root / name) for name in sorted(EXPECTED_FILES)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=PIPELINE_ROOT / "gate_b_selection.json")
    parser.add_argument("--source-inventory", type=Path, default=PIPELINE_ROOT / "eval" / "source-inventory.json")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--first-n", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("--expected-commit must be full lowercase 40-hex")
    windows = load_gate_b_selection(
        args.selection, args.source_inventory, first_n=args.first_n
    )
    expected = {window.sample_id for window in windows}
    observed = {path.name for path in args.sample_root.iterdir() if path.is_dir()}
    if observed != expected:
        raise ValueError("local sample inventory differs from frozen Gate B selection")
    records = [
        audit_sample(args.sample_root / window.sample_id, window, args.expected_commit)
        for window in windows
    ]
    metadata_audit = validate_metadata_set(
        [args.sample_root / window.sample_id / "metadata.json" for window in windows],
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    report = {
        "schema_version": "tv2v-task314-local-validation-audit/1",
        "expected_commit": args.expected_commit,
        "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "source_inventory_sha256": hashlib.sha256(args.source_inventory.read_bytes()).hexdigest(),
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "metadata_audit": metadata_audit,
        "records": records,
        "checks": {
            "exact_requested_roster": len(records) == len(windows),
            "four_files_per_sample": all(item["payload_object_count"] == 4 for item in records),
            "fixed_81_frame_tv2v": True,
            "reference_absent": True,
            "metadata_1_2_single_commit": metadata_audit["valid"],
        },
        "formal_gate_b_complete": len(records) == config.FORMAL_VALIDATION_COUNT,
    }
    report["status"] = "PASS" if all(report["checks"].values()) else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sample_count": len(records), "status": report["status"]}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
