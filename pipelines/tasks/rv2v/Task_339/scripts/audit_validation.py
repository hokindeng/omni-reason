#!/usr/bin/env python3
"""Audit Task 339's twelve real-source full-scope Gate B samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from core import validate_sample_directory  # noqa: E402
from src.pipeline import probe_video, sha256_file  # noqa: E402


def full_decode(path: Path) -> bool:
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
    ).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    roots = sorted(item for item in args.validation_root.iterdir() if item.is_dir())
    if len(roots) != 12:
        raise ValueError("formal Validation must contain exactly twelve sample directories")
    samples = []
    for root in roots:
        validate_sample_directory(root, expected_commit=args.expected_commit)
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        optional = metadata["optional"]
        mapping = optional["source_index_map"]
        target_frames = metadata["media"]["target"]["num_frames"]
        mapping_ok = (
            len(mapping) == target_frames and mapping[0] == 0
            and mapping[-1] == target_frames - 1
            and all(a <= b for a, b in zip(mapping, mapping[1:]))
            and max(b - a for a, b in zip(mapping, mapping[1:])) <= 2
        )
        paths = {
            "input": root / "input_video.mp4",
            "target": root / "target_video.mp4",
            "reference": root / "reference" / "reference_video.mp4",
        }
        probes = {role: probe_video(path) for role, path in paths.items()}
        media_equal = all(
            probes["input"][key] == probes["target"][key]
            for key in ("width", "height", "fps", "num_frames")
        )
        browser_ok = all(
            probe["codec"] == "h264" and probe["codec_tag"] == "avc1"
            and probe["pixel_format"] == "yuv420p"
            for probe in probes.values()
        )
        decode = {role: full_decode(path) for role, path in paths.items()}
        timing_ok = optional["target_reference_phase_l1"] < optional["input_reference_phase_l1"]
        timing_margin = (
            optional["input_reference_phase_l1"]
            - optional["target_reference_phase_l1"]
        )
        visible_frames = max(
            optional.get("maximum_phase_boundary_shift_frames") or 0,
            optional["pause_frames"],
        )
        anomaly = optional["anomaly"]
        duration_ratio = optional.get("primary_duration_ratio")
        speed_ratio_ok = (
            anomaly not in {"speed-up", "mixed"}
            or (duration_ratio is not None and duration_ratio <= 0.6)
        ) and (
            anomaly != "slow-down"
            or (duration_ratio is not None and duration_ratio >= 1.9)
        )
        strong_contrast = (
            optional.get("strength_version") in {
                "obvious-contrast-v3", "semantic-topology-v4", "semantic-full-max-v5",
            }
            and timing_margin >= 0.08
            and visible_frames >= 30
            and (optional.get("cumulative_lead_lag_frames") or 0) >= 30
            and speed_ratio_ok
            and (
                anomaly not in {"pause", "mixed"}
                or optional["pause_frames"] == 30
            )
        )
        episode_ok = optional["target_episode"] != optional["reference_episode"]
        same_task_block = (
            optional["target_episode"] // 550
            == optional["reference_episode"] // 550
            == optional["task_block"]
        )
        quality = optional.get("source_pair_quality") or {}
        screening = optional.get("source_pair_screening") or {}
        semantic_topology = optional.get("major_action_topology") or []
        semantic_pair_ok = (
            optional.get("strength_version") in {
                "semantic-topology-v4", "semantic-full-max-v5",
            }
            and quality.get("pass") is True
            and quality.get("duration_ratio", 999) <= 1.05
            and quality.get("normalized_trajectory_rmse", 999) <= 0.12
            and quality.get("path_efficiency_ratio", 999) <= 1.10
            and quality.get("reversal_count_difference", 999) <= 4
            and len(semantic_topology) == 5
            and screening.get("decision") in {"PASS", "PASS_AUTOMATED"}
            and screening.get("major_action_sequence_matches") is True
            and screening.get("gratuitous_motion_observed") is False
            and screening.get("independent_extra_major_action_observed") is False
        )
        passed = (
            mapping_ok and media_equal and browser_ok and all(decode.values())
            and timing_ok and strong_contrast and episode_ok and same_task_block
            and semantic_pair_ok
        )
        samples.append({
            "sample_id": root.name,
            "pass": passed,
            "anomaly": optional["anomaly"],
            "mapping_monotonic_endpoints_and_step": mapping_ok,
            "input_target_media_equal": media_equal,
            "browser_h264_avc1_yuv420p": browser_ok,
            "full_decode": decode,
            "target_closer_to_reference_timing": timing_ok,
            "strong_visual_contrast": strong_contrast,
            "primary_duration_ratio": duration_ratio,
            "timing_distance_margin": round(timing_margin, 9),
            "visible_difference_frames": visible_frames,
            "different_reference_episode": episode_ok,
            "same_task_block": same_task_block,
            "semantic_source_pair": semantic_pair_ok,
            "major_action_topology": semantic_topology,
            "source_pair_quality": quality,
            "task_block": optional["task_block"],
            "task_family_id": optional["task_family_id"],
            "action_archetype": optional["action_archetype"],
            "objects": {
                relative: {
                    "bytes": (root / relative).stat().st_size,
                    "sha256": sha256_file(root / relative),
                }
                for relative in (
                    "input_video.mp4", "target_video.mp4", "prompt.txt",
                    "metadata.json", "reference/reference_video.mp4",
                )
            },
        })
    task_blocks = sorted(item["task_block"] for item in samples)
    archetypes = sorted({item["action_archetype"] for item in samples})
    anomalies = Counter(item["anomaly"] for item in samples)
    coverage_ok = (
        len(set(task_blocks)) == 12
        and len(archetypes) >= 11
        and anomalies == Counter({
            "speed-up": 3, "slow-down": 3, "pause": 3, "mixed": 3,
        })
    )
    report = {
        "schema_version": "task-339-full-scope-local-validation-audit/1",
        "expected_commit": args.expected_commit,
        "pass": all(item["pass"] for item in samples) and coverage_ok,
        "formal_validation_unit_count": len(samples),
        "machine_passed_unit_count": sum(item["pass"] for item in samples),
        "machine_failed_unit_count": sum(not item["pass"] for item in samples),
        "coverage": {
            "pass": coverage_ok,
            "task_blocks": task_blocks,
            "action_archetypes": archetypes,
            "anomaly_distribution": dict(sorted(anomalies.items())),
            "full_census": (
                "27,500 candidates / 11,556 accepted episodes / "
                "35 covered task blocks"
            ),
        },
        "samples": samples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
