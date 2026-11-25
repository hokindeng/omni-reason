#!/usr/bin/env python3
"""Audit one deterministic shard of Task 339 strict-semantic Full output."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT), str(TASK_ROOT / "scripts")]

from generate_full import (  # noqa: E402
    EXPECTED_FILES,
    load_full_manifest,
    sample_id,
    validate_full_identity,
    verify_reviewed_checkout,
    write_new_json,
)
from src.pipeline.generation import (  # noqa: E402
    REFERENCE_NAME,
    build_mapping,
    canonical_sha256,
    probe_video,
    sha256_file,
)


def full_decode(path: Path) -> bool:
    return subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(path), "-f", "null", "-",
        ],
        capture_output=True,
    ).returncode == 0


def audit_one(payload: dict[str, Any]) -> dict[str, Any]:
    record = payload["record"]
    root = Path(payload["output_root"]) / sample_id(record["ordinal"])
    metadata = validate_full_identity(
        root,
        record,
        pipeline_commit=payload["pipeline_commit"],
        manifest_digest=payload["manifest_digest"],
    )
    paths = {
        "input": root / "input_video.mp4",
        "target": root / "target_video.mp4",
        "reference": root / "reference" / REFERENCE_NAME,
    }
    probes = {role: probe_video(path) for role, path in paths.items()}
    browser = all(
        probe["codec"] == "h264"
        and probe["codec_tag"] == "avc1"
        and probe["pixel_format"] == "yuv420p"
        for probe in probes.values()
    )
    timeline = all(
        probes["input"][key] == probes["target"][key]
        for key in ("width", "height", "fps", "num_frames")
    ) and probes["input"]["num_frames"] == record["target_frames"] \
        and probes["reference"]["num_frames"] == record["reference_frames"]
    decoded = {role: full_decode(path) for role, path in paths.items()}
    mapping = metadata["optional"]["source_index_map"]
    rebuilt_mapping = build_mapping(record)
    mapping_ok = (
        mapping == rebuilt_mapping
        and mapping[0] == 0
        and mapping[-1] == record["target_frames"] - 1
        and all(left <= right for left, right in zip(mapping, mapping[1:]))
        and max(right - left for left, right in zip(mapping, mapping[1:])) <= 2
    )
    quality = record["source_pair_quality"]
    semantic = (
        quality["pass"] is True
        and quality["duration_ratio"] <= 1.05
        and quality["normalized_trajectory_rmse"] <= 0.12
        and quality["path_efficiency_ratio"] <= 1.10
        and quality["reversal_count_difference"] <= 4
        and record["source_pair_screening"]["decision"] == "PASS_AUTOMATED"
        and record["target_episode"] != record["reference_episode"]
        and record["target_episode"] // 550 == record["reference_episode"] // 550
    )
    visible = (
        max(record["maximum_phase_boundary_shift_frames"], record["pause_frames"]) >= 30
        and record["cumulative_lead_lag_frames"] >= 30
    )
    passed = browser and timeline and all(decoded.values()) and mapping_ok and semantic and visible
    return {
        "sample_id": root.name,
        "ordinal": record["ordinal"],
        "target_episode": record["target_episode"],
        "reference_episode": record["reference_episode"],
        "task_block": record["task_block"],
        "action_archetype": record["action_archetype"],
        "anomaly": record["anomaly"],
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "browser_media": browser,
        "timeline": timeline,
        "full_decode": decoded,
        "mapping": mapping_ok,
        "semantic_pair": semantic,
        "visible_timing_difference": visible,
        "objects": [
            {
                "relative": relative,
                "bytes": (root / relative).stat().st_size,
                "sha256": sha256_file(root / relative),
            }
            for relative in EXPECTED_FILES
        ],
        "pass": passed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--record-ordinal",
        type=int,
        action="append",
        default=[],
        help="diagnostic-only: audit only these ordinals from the selected shard",
    )
    parser.add_argument("--audit-report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.shard_index < args.shard_count or args.workers < 1:
        raise ValueError("invalid shard or worker configuration")
    control_commit = verify_reviewed_checkout(args.pipeline_commit)
    manifest = load_full_manifest(args.manifest)
    records = [
        record for record in manifest["records"]
        if (record["ordinal"] - 1) % args.shard_count == args.shard_index
    ]
    diagnostic_ordinals = sorted(set(args.record_ordinal))
    if diagnostic_ordinals:
        available = {record["ordinal"] for record in records}
        missing = sorted(set(diagnostic_ordinals) - available)
        if missing:
            raise ValueError(
                f"diagnostic ordinal is not in the selected shard: {missing[0]}"
            )
        records = [
            record for record in records if record["ordinal"] in diagnostic_ordinals
        ]
    payloads = [{
        "record": record,
        "output_root": str(args.output_root),
        "pipeline_commit": args.pipeline_commit,
        "manifest_digest": manifest["manifest_digest"],
    } for record in records]
    if args.workers == 1:
        samples = [audit_one(payload) for payload in payloads]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            samples = list(executor.map(audit_one, payloads))
    report: dict[str, Any] = {
        "schema_version": "task-339-full-local-audit-shard/1",
        "pipeline_commit": args.pipeline_commit,
        "control_commit": control_commit,
        "manifest_digest": manifest["manifest_digest"],
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "execution_scope": (
            "diagnostic-selected-records" if diagnostic_ordinals else "formal-full-shard"
        ),
        "diagnostic_only": bool(diagnostic_ordinals),
        "selected_record_ordinals": diagnostic_ordinals,
        "sample_count": len(samples),
        "payload_object_count": sum(len(sample["objects"]) for sample in samples),
        "payload_bytes": sum(
            item["bytes"] for sample in samples for item in sample["objects"]
        ),
        "task_block_count": len({sample["task_block"] for sample in samples}),
        "action_archetype_count": len({sample["action_archetype"] for sample in samples}),
        "anomaly_distribution": {
            anomaly: sum(sample["anomaly"] == anomaly for sample in samples)
            for anomaly in ("speed-up", "slow-down", "pause", "mixed")
        },
        "samples": samples,
        "pass": len(samples) == len(records) and all(sample["pass"] for sample in samples),
    }
    unsigned = dict(report)
    report["report_digest"] = canonical_sha256(unsigned)
    write_new_json(args.audit_report, report)
    print(json.dumps({
        "status": "PASS" if report["pass"] else "FAIL",
        "shard": f"{args.shard_index}/{args.shard_count}",
        "samples": len(samples),
        "objects": report["payload_object_count"],
        "bytes": report["payload_bytes"],
        "report_digest": report["report_digest"],
    }, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
