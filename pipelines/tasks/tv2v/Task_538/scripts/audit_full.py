#!/usr/bin/env python3
"""Audit a staged Task 538 Full payload without touching S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata_set  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_generation_manifest(
    output: Path, *, run_id: str, commit: str, sample_count: int,
) -> dict[str, Any]:
    manifest = read_json(output / "_FULL_GENERATION_RUN.json")
    digest = manifest.get("manifest_digest")
    expected = canonical_sha256({key: value for key, value in manifest.items() if key != "manifest_digest"})
    if digest != expected:
        raise ValueError("Full generation manifest digest mismatch")
    if (
        manifest.get("schema") != "task538-full-generation-run/1"
        or manifest.get("run_id") != run_id
        or manifest.get("producing_commit") != commit
        or manifest.get("candidate_count") != sample_count
        or manifest.get("output") != str(output)
    ):
        raise ValueError("Full generation manifest identity mismatch")
    return manifest


def expected_sample_ids(depth_census: dict[str, Any]) -> list[str]:
    accepted = [window for window in depth_census["windows"] if window.get("accepted") is True]
    accepted.sort(key=lambda item: int(item["provisional_ordinal"]))
    result = []
    for ordinal, window in enumerate(accepted):
        sample_id = f"Task_538_stereo_rgb_to_metric_depth_video_{ordinal:09d}"
        if window.get("sample_id") != sample_id:
            raise ValueError(f"depth census sample ordering drift at ordinal {ordinal}")
        result.append(sample_id)
    return result


def ffprobe_path() -> str:
    path = shutil.which("ffprobe")
    if path:
        return path
    raise RuntimeError("ffprobe is required for the Full media audit")


def probe(path: Path) -> dict[str, Any]:
    command = [
        ffprobe_path(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
        "-of", "json", str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    return streams[0]


def assert_media(sample_dir: Path, role: str, expected: dict[str, Any]) -> None:
    path = sample_dir / expected["file"]
    observed = probe(path)
    if (observed.get("width"), observed.get("height")) != (expected["width"], expected["height"]):
        raise ValueError(f"{role} geometry drift: {sample_dir.name}")
    rate_num, rate_den = (int(value) for value in str(observed.get("r_frame_rate", "0/1")).split("/", 1))
    if rate_den == 0 or abs(rate_num / rate_den - float(expected["fps"])) > 1e-6:
        raise ValueError(f"{role} FPS drift: {sample_dir.name}")
    if observed.get("nb_frames") is None or int(observed["nb_frames"]) != expected["num_frames"]:
        raise ValueError(f"{role} frame-count drift: {sample_dir.name}")
    if role == "target" and (observed.get("codec_name"), observed.get("pix_fmt")) != ("h264", "gbrp"):
        raise ValueError(f"Target codec/pixel format drift: {sample_dir.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-census", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    DEFAULT_CONFIG.validate()
    if len(args.expected_commit) != 40 or args.expected_commit != args.expected_commit.lower():
        raise ValueError("--expected-commit must be a full lowercase commit SHA")
    depth_census = read_json(args.depth_census)
    if depth_census.get("schema") != "task538-depth-validity-census/1":
        raise ValueError("depth census schema mismatch")
    sample_ids = expected_sample_ids(depth_census)
    if depth_census["summary"]["eligible_window_count"] != len(sample_ids):
        raise ValueError("depth census eligible count drift")
    generation = verify_generation_manifest(
        args.output, run_id=args.run_id, commit=args.expected_commit,
        sample_count=len(sample_ids),
    )
    if generation.get("depth_census_digest") != depth_census.get("depth_census_digest"):
        raise ValueError("Full generation manifest depth census mismatch")

    actual_dirs = sorted(
        item for item in args.output.iterdir()
        if item.is_dir() and item.name.startswith("Task_538_stereo_rgb_to_metric_depth_video_")
    )
    unexpected_dirs = [
        item.name for item in args.output.iterdir()
        if item.is_dir() and item.name not in set(sample_ids)
    ]
    if unexpected_dirs:
        raise ValueError(f"unexpected directories in Full output: {sorted(unexpected_dirs)[:5]}")
    if [item.name for item in actual_dirs] != sample_ids:
        raise ValueError("Full output sample IDs are not continuous or complete")
    metadata_paths = []
    for sample_dir in actual_dirs:
        files = {item.name for item in sample_dir.iterdir() if item.is_file()}
        if files != {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
            raise ValueError(f"sample file set drift: {sample_dir}")
        metadata = read_json(sample_dir / "metadata.json")
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != DEFAULT_CONFIG.prompt + "\n":
            raise ValueError(f"Prompt drift: {sample_dir.name}")
        metadata_paths.append(sample_dir / "metadata.json")
        assert_media(sample_dir, "input", metadata["media"]["input"])
        assert_media(sample_dir, "target", metadata["media"]["target"])
    metadata_audit = validate_metadata_set(metadata_paths, expected_commit=args.expected_commit, require_1_2=True)
    audit = {
        "schema": "task538-full-audit/1",
        "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name, "modality": "v2v"},
        "run_id": args.run_id,
        "generation_commit": args.expected_commit,
        "generation_manifest_digest": generation["manifest_digest"],
        "sample_count": len(sample_ids),
        "objects_per_sample": 4,
        "metadata_audit": metadata_audit,
        "output": str(args.output),
    }
    audit["audit_digest"] = canonical_sha256(audit)
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    if args.audit_output.exists() and args.audit_output.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"refusing to overwrite changed audit: {args.audit_output}")
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(payload, encoding="utf-8")
    print(json.dumps({"status": "PASS", "sample_count": len(sample_ids), "audit_digest": audit["audit_digest"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
