#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import assert_clean_worktree, validate_metadata, validate_metadata_set
from src.pipeline.config import EXPECTED_FILES, FPS, PROMPT, SUPPORTED_FRAME_SIZES, sample_id
from src.pipeline.media import probe_video
from src.pipeline.physics import inspect_source, load_frame, rigid_convex_penetration_summary
from src.pipeline.source import load_inventory, sha256_file, verify_source


def repository_root() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True,
        text=True, encoding="utf-8", cwd=ROOT,
    )
    return Path(result.stdout.strip())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_physics(source: Path, info: dict[str, Any]) -> dict[str, Any]:
    speeds = []
    flex = False
    with h5py.File(source, "r") as handle:
        penetration = rigid_convex_penetration_summary(handle, info)
        for key in info["frame_keys"]:
            frame = handle[f"frames/{key}"]
            flex = flex or ("particles" in frame and str(info["target_id"]) in frame["particles"])
            speeds.append(load_frame(handle, info, key).speed)
    values = np.asarray(speeds, dtype=np.float64)
    return {
        "flex_target": flex,
        "relative_speed_mps_min": round(float(values.min()), 9),
        "relative_speed_mps_mean": round(float(values.mean()), 9),
        "relative_speed_mps_max": round(float(values.max()), 9),
        "moving_frame_count": int(np.count_nonzero(values >= 0.01)),
        **penetration,
    }


def validate_one(row: dict[str, Any], source_root: Path, output_root: Path, expected_commit: str) -> dict[str, Any]:
    sid = sample_id(row["candidate_index"])
    directory = output_root / sid
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    names = {item.name for item in directory.iterdir()}
    if names != EXPECTED_FILES:
        raise ValueError(f"{sid} must contain exactly four canonical files, got {sorted(names)}")
    if any(not (directory / name).is_file() or (directory / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError(f"{sid} contains an empty or non-file artifact")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"{sid} prompt is not byte-canonical")
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sid, expected_commit=expected_commit, require_1_2=True)
    source = verify_source(source_root / row["relative_path"], row)
    info = inspect_source(str(source))
    expected_size = (info["frame_width"], info["frame_height"])
    if expected_size not in SUPPORTED_FRAME_SIZES:
        raise ValueError(f"{sid} unsupported native source frame size: {expected_size}")
    if metadata["source"]["uri"] != row["s3_uri"] or metadata["source"]["sample_id"] != row["upstream_member"]:
        raise ValueError(f"{sid} source identity mismatch")
    if metadata["optional"]["source_sha256"] != row["sha256"] or metadata["optional"]["source_s3_version_id"] != row["s3_version_id"]:
        raise ValueError(f"{sid} version-pinned source provenance mismatch")
    if (
        metadata["optional"].get("source_frame_width"),
        metadata["optional"].get("source_frame_height"),
    ) != expected_size:
        raise ValueError(f"{sid} native source dimensions mismatch")
    physics = expected_physics(source, info)
    for key, value in physics.items():
        if metadata["optional"].get(key) != value:
            raise ValueError(f"{sid} physics summary mismatch for {key}")
    probes = {}
    for role in ("input", "target"):
        path = directory / f"{role}_video.mp4"
        probe = probe_video(path)
        probes[role] = probe
        expected_frames = len(info["frame_keys"])
        if (probe["width"], probe["height"], probe["num_frames"], probe["decoded_frames"]) != (*expected_size, expected_frames, expected_frames):
            raise ValueError(f"{sid} {role} dimensions/frame count mismatch: {probe}")
        if abs(float(probe["fps"]) - FPS) > 0.01:
            raise ValueError(f"{sid} {role} FPS mismatch")
        if probe["codec"] != "h264" or not probe["pixel_format"].startswith("yuv420p"):
            raise ValueError(f"{sid} {role} must be H.264/yuv420p")
        declared = metadata["media"][role]
        if (declared["width"], declared["height"], declared["fps"], declared["num_frames"]) != (*expected_size, FPS, expected_frames):
            raise ValueError(f"{sid} declared {role} media mismatch")
    if probes["input"]["num_frames"] != probes["target"]["num_frames"]:
        raise ValueError(f"{sid} Input/Target are not frame-aligned")
    hashes = {name: file_sha256(directory / name) for name in sorted(EXPECTED_FILES)}
    if hashes["input_video.mp4"] == hashes["target_video.mp4"]:
        raise ValueError(f"{sid} Target is byte-identical to Input")
    return {
        "sample_id": sid, "scenario": row["scenario"], "frame_count": len(info["frame_keys"]),
        "frame_width": expected_size[0], "frame_height": expected_size[1],
        "source_sha256": sha256_file(source), "artifact_sha256": hashes,
        "relative_speed_mps": {
            "min": physics["relative_speed_mps_min"], "mean": physics["relative_speed_mps_mean"],
            "max": physics["relative_speed_mps_max"], "moving_frames": physics["moving_frame_count"],
        },
        "flex_target": physics["flex_target"],
        "rigid_convex_penetration": {
            "checked": physics["rigid_convex_penetration_checked"],
            "method": physics["rigid_convex_penetration_method"],
            "limit_m": physics["rigid_convex_penetration_limit_m"],
            "max_m": physics["max_rigid_convex_penetration_m"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Task 351 outputs against version-pinned Physion sources")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if len(args.expected_commit) != 40 or any(c not in "0123456789abcdef" for c in args.expected_commit):
        raise ValueError("--expected-commit must be a lowercase 40-character SHA")
    if args.formal:
        assert_clean_worktree(repository_root())
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
            encoding="utf-8", cwd=repository_root(),
        ).stdout.strip()
        if head != args.expected_commit:
            raise ValueError("formal validation expected commit does not equal clean git HEAD")
    rows = load_inventory(args.manifest.resolve())
    count = args.num_samples if args.num_samples is not None else len(rows)
    if count <= 0 or count > len(rows):
        raise ValueError("invalid --num-samples")
    expected_dirs = {sample_id(row["candidate_index"]) for row in rows[:count]}
    actual_dirs = {item.name for item in args.output_root.resolve().iterdir() if item.is_dir()}
    if actual_dirs != expected_dirs:
        raise ValueError(f"output sample set mismatch: expected {sorted(expected_dirs)}, got {sorted(actual_dirs)}")
    samples = [
        validate_one(row, args.source_root.resolve(), args.output_root.resolve(), args.expected_commit)
        for row in rows[:count]
    ]
    metadata_audit = validate_metadata_set(
        [args.output_root.resolve() / item["sample_id"] / "metadata.json" for item in samples],
        expected_commit=args.expected_commit, require_1_2=True,
    )
    metadata = [json.loads((args.output_root.resolve() / item["sample_id"] / "metadata.json").read_text(encoding="utf-8")) for item in samples]
    fingerprints = [item["identity"]["sample_fingerprint"] for item in metadata]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("duplicate sample_fingerprint detected")
    report = {
        "schema": "task-351-validation-report/1", "valid": True,
        "expected_commit": args.expected_commit, "sample_count": len(samples),
        "metadata_audit": metadata_audit, "samples": samples,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
