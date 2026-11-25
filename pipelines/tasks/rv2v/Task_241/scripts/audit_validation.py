#!/usr/bin/env python3
"""Audit canonical bytes, temporal continuation, and Reference isolation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample
from src.pipeline.config import CLRS_30_ALGORITHMS, INPUT_FRAME_COUNT, TARGET_FRAME_COUNT, TASK_ID, TASK_NAME
from src.pipeline.semantics import build_prompt
from src.pipeline.timeline import validate_frame_map
from src.pipeline.full import load_full_manifest, sha256_file


def _decode(path: Path) -> tuple[dict[str, object], list[Image.Image]]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        frames = [Image.frombytes("RGB", metadata["size"], payload) for payload in reader]
    finally:
        reader.close()
    return metadata, frames


def _mean_difference(left: Image.Image, right: Image.Image) -> float:
    return sum(ImageStat.Stat(ImageChops.difference(left, right)).mean) / 3


def wrong_reference_plan(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Pair every row with the first deterministic row from another algorithm."""
    first_by_algorithm = {
        row["algorithm"]: row
        for row in reversed(rows)
    }
    algorithms = [algorithm for algorithm in CLRS_30_ALGORITHMS if algorithm in first_by_algorithm]
    if len(algorithms) < 2:
        return []
    successor = {
        algorithm: algorithms[(index + 1) % len(algorithms)]
        for index, algorithm in enumerate(algorithms)
    }
    plan = []
    for row in rows:
        wrong = first_by_algorithm[successor[row["algorithm"]]]
        plan.append({
            "sample_id": row["sample_id"],
            "correct_reference": row["reference_source_sample_id"],
            "wrong_algorithm": wrong["algorithm"],
            "wrong_reference": wrong["reference_source_sample_id"],
        })
    return plan


def media_audit(sample_dir: Path) -> dict[str, float | int]:
    _, inputs = _decode(sample_dir / "input_video.mp4")
    _, targets = _decode(sample_dir / "target_video.mp4")
    if len(inputs) != INPUT_FRAME_COUNT or len(targets) != TARGET_FRAME_COUNT:
        raise ValueError("Input/Target decoded frame count differs")
    input_motion = max(_mean_difference(inputs[0], frame) for frame in inputs[6:])
    boundary_difference = max(_mean_difference(inputs[-1], frame) for frame in targets[:6])
    target_motion = max(_mean_difference(targets[0], frame) for frame in targets[6:])
    if input_motion < 0.25:
        raise ValueError("Input is static; RV2V requires a dynamic observed prefix")
    if boundary_difference > 2.0:
        raise ValueError("Target boundary does not continue from the final Input state")
    if target_motion < 0.25:
        raise ValueError("Target does not contain an unseen continuation")
    return {
        "input_frames": len(inputs),
        "target_frames": len(targets),
        "input_motion_max_mean_abs_rgb": input_motion,
        "boundary_max_mean_abs_rgb": boundary_difference,
        "target_motion_max_mean_abs_rgb": target_motion,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--full-manifest", type=Path)
    args = parser.parse_args()
    samples = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if not samples:
        raise SystemExit("no sample directories found")
    rows = []
    source_ids: set[str] = set()
    ratios: set[int] = set()
    algorithms: set[str] = set()
    for directory in samples:
        metadata = validate_sample(directory, args.expected_commit)
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}:
            raise ValueError("task identity differs")
        optional = metadata["optional"]
        algorithm = optional["algorithm"]
        cut = optional["semantic_cut"]
        expected_prompt = build_prompt(algorithm, cut["boundary_hint"])
        if (directory / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError("Prompt differs from frozen semantics")
        source_id = metadata["source"]["sample_id"]
        if source_id in source_ids:
            raise ValueError("duplicate target source identity")
        source_ids.add(source_id)
        isolation = optional["reference_isolation"]
        if not all(isolation.values()):
            raise ValueError("Reference isolation assertion failed")
        if optional["reference_anchor"]["source_sample_id"] == source_id:
            raise ValueError("sample self-references its complete trace")
        validate_frame_map(optional["frame_maps"]["input"], INPUT_FRAME_COUNT)
        validate_frame_map(optional["frame_maps"]["target"], TARGET_FRAME_COUNT)
        ratios.add(cut["ratio_percent"])
        algorithms.add(algorithm)
        rows.append({
            "sample_id": metadata["sample_id"],
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "algorithm": algorithm,
            "source_sample_id": source_id,
            "reference_source_sample_id": optional["reference_anchor"]["source_sample_id"],
            "ratio_percent": cut["ratio_percent"],
            "trajectory_length": optional["trajectory_length"],
            **media_audit(directory),
        })

    ordered = sorted(
        rows,
        key=lambda row: (CLRS_30_ALGORITHMS.index(row["algorithm"]), row["sample_id"]),
    )
    wrong_reference_ablation = wrong_reference_plan(ordered)
    if args.full_manifest:
        manifest = load_full_manifest(args.full_manifest)
        expected_ids = [row["sample_id"] for row in manifest["samples"]]
        observed_ids = [row["sample_id"] for row in sorted(rows, key=lambda row: row["sample_id"])]
        if observed_ids != sorted(expected_ids):
            raise ValueError("audited sample set differs from complete Full manifest")
        if len(algorithms) != len(CLRS_30_ALGORITHMS):
            raise ValueError("Full audit does not cover every algorithm")
    report = {
        "schema": "task241-rv2v-validation-audit/1",
        "valid": True,
        "expected_commit": args.expected_commit,
        "sample_count": len(rows),
        "algorithm_count": len(algorithms),
        "cut_ratios_percent": sorted(ratios),
        "samples": rows,
        "wrong_reference_ablation_plan": wrong_reference_ablation,
        "wrong_reference_result": "pending model and Owner media comparison",
        "full_manifest": str(args.full_manifest) if args.full_manifest else None,
        "full_manifest_sha256": sha256_file(args.full_manifest) if args.full_manifest else None,
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
