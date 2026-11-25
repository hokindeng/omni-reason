#!/usr/bin/env python3
"""Reconstruct and audit all formal Gate B samples."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from core.base import validate_sample_directory  # noqa: E402
from src.config import FPS, HEIGHT, NUM_FRAMES, WIDTH  # noqa: E402
from src.output import reconstruct_and_compare  # noqa: E402
from src.selection import canonical_digest, load_selection  # noqa: E402
from src.source import replay_states, sha256_file  # noqa: E402


def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    value = streams[0]
    expected = {
        "codec_name": "h264",
        "width": WIDTH,
        "height": HEIGHT,
        "pix_fmt": "yuv420p",
        "r_frame_rate": f"{FPS}/1",
        "nb_frames": str(NUM_FRAMES),
    }
    if value != expected:
        raise ValueError(f"media contract mismatch for {path}: {value}")
    return value


def first_frame(path: Path) -> Image.Image:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        check=True,
        capture_output=True,
    )
    return Image.open(io.BytesIO(result.stdout)).convert("RGB")


def mean_absolute_difference(left: Image.Image, right: Image.Image) -> float:
    return sum(ImageStat.Stat(ImageChops.difference(left, right)).mean) / 3.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--selection", type=Path, default=TASK_ROOT / "design" / "gate_b_selection.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = load_selection(args.selection)
    reconstruction = reconstruct_and_compare(TASK_ROOT, args.validation_root, args.selection, args.commit)
    by_id = {item["sample_id"]: item for item in reconstruction}
    samples: list[dict[str, Any]] = []
    prompt = (TASK_ROOT / "prompt_v1.txt").read_text(encoding="utf-8")
    for record in selection["formal_validation"]:
        sid = f"Task_452_reference_guided_analogical_chess_puzzle_solving_{int(record['ordinal']):09d}"
        root = args.validation_root / sid
        validate_sample_directory(root, expected_commit=args.commit)
        if (root / "prompt.txt").read_text(encoding="utf-8") != prompt:
            raise ValueError(f"prompt mismatch: {sid}")
        media = {
            "input": probe(root / "input_video.mp4"),
            "target": probe(root / "target_video.mp4"),
            "reference": probe(root / "reference" / "reference_video.mp4"),
        }
        initial = {role: first_frame(path) for role, path in {
            "input": root / "input_video.mp4",
            "target": root / "target_video.mp4",
        }.items()}
        initial_difference = mean_absolute_difference(initial["input"], initial["target"])
        if initial_difference > 0.20:
            raise ValueError(f"Input and Target do not begin at same presented board: {sid}")
        _, target_states = replay_states(record["target"])
        _, reference_states = replay_states(record["reference"])
        samples.append({
            "sample_id": sid,
            "motif": record["motif"],
            "orientation": record["target"]["orientation"],
            "target_solution_plies": len(target_states) - 1,
            "reference_solution_plies": len(reference_states) - 1,
            "media": media,
            "initial_position_match": "PASS",
            "initial_frame_mean_absolute_difference": initial_difference,
            "byte_reconstruction": by_id[sid]["byte_reconstruction"],
            "objects": by_id[sid]["objects"],
        })
    audit: dict[str, Any] = {
        "schema_version": "task452-gate-b-validation-audit/1",
        "task": selection["task"],
        "pipeline_commit": args.commit,
        "selection_sha256": selection["selection_sha256"],
        "sample_count": len(samples),
        "core_object_count": len(samples) * 4,
        "reference_object_count": len(samples),
        "payload_object_count": len(samples) * 5,
        "payload_bytes": sum(
            item["bytes"] for sample in samples for item in sample["objects"]
        ),
        "checks": {
            "metadata_1_0": "PASS",
            "five_part_layout": "PASS",
            "legal_uci_replay": "PASS",
            "same_motif_nonself_pairing": "PASS",
            "formal_role_leakage": "PASS",
            "media_contract": "PASS",
            "input_target_initial_position": "PASS",
            "byte_reconstruction": "PASS",
        },
        "coverage": selection["coverage"],
        "samples": samples,
        "audit_sha256": "",
    }
    audit["audit_sha256"] = canonical_digest(audit, "audit_sha256")
    encoded = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != encoded:
        raise ValueError("existing audit differs; refusing overwrite")
    if not args.output.exists():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, args.output)
    print(json.dumps({"status": "PASS", "audit_sha256": audit["audit_sha256"], "samples": len(samples)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
