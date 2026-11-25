#!/usr/bin/env python3
"""Audit Task 376's exact eight-sample Gate B packet and resume proof."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sample import FILES, validate_sample
from src.pipeline.candidates import build_candidates
from src.pipeline.config import (
    FPS,
    GATE_B_ORDINALS,
    HEIGHT,
    PROMPT,
    RAW_STORE_URI,
    TASK,
    TIME_STEPS,
    WIDTH,
)

STRATA = {
    0: ["train-start", "source-history-boundary"],
    4072: ["train-extreme", "2003-europe-heatwave"],
    5295: ["train-end", "split-boundary"],
    5296: ["validation-start", "split-boundary"],
    5438: ["validation-extreme", "2018-northern-hemisphere-heatwave"],
    5478: ["test-start", "split-boundary", "post-2019-guard"],
    5580: ["test-extreme", "2021-north-america-cold-wave"],
    5751: ["test-end", "source-history-boundary"],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--generation-report", type=Path, required=True)
    parser.add_argument("--resume-report", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--source-inventory-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = {item.ordinal: item for item in build_candidates()}
    expected = [candidates[ordinal] for ordinal in GATE_B_ORDINALS]
    observed_dirs = sorted(path.name for path in args.sample_root.iterdir())
    expected_ids = [item.sample_id for item in expected]
    if observed_dirs != sorted(expected_ids):
        raise ValueError("Gate B sample root is not the frozen eight-sample selection")

    generated = load_report(args.generation_report)
    resumed = load_report(args.resume_report)
    if (
        generated.get("processed") != len(expected)
        or generated.get("skipped") != 0
        or generated.get("failed") != 0
        or generated.get("sample_ids") != expected_ids
    ):
        raise ValueError("first formal generation report is incomplete or reordered")
    if (
        resumed.get("processed") != 0
        or resumed.get("skipped") != len(expected)
        or resumed.get("failed") != 0
        or resumed.get("sample_ids") != expected_ids
    ):
        raise ValueError("resume report does not prove exact eight-sample skip")

    records = []
    fingerprints: set[str] = set()
    input_frame_digests: set[str] = set()
    target_frame_digests: set[str] = set()
    for candidate in expected:
        directory = args.sample_root / candidate.sample_id
        metadata = validate_sample(directory, args.pipeline_commit, candidate.sample_id)
        if metadata["task"] != TASK:
            raise ValueError(f"wrong task identity: {candidate.sample_id}")
        if metadata["source"] != {
            "dataset": "WeatherBench 2 / ERA5 1.5 degree conservative regrid",
            "split": candidate.split,
            "sample_id": candidate.logical_sample_id,
            "uri": RAW_STORE_URI,
        }:
            raise ValueError(f"wrong source identity: {candidate.sample_id}")
        optional = metadata["optional"]
        if optional["source_inventory_sha256"] != args.source_inventory_sha256:
            raise ValueError(f"wrong source inventory: {candidate.sample_id}")
        if optional["timestamps_utc"] != list(candidate.timestamps_utc):
            raise ValueError(f"timestamp drift: {candidate.sample_id}")
        if len(optional["raw_chunk_receipts"]) != 4:
            raise ValueError(f"window must bind exactly four Zarr chunks: {candidate.sample_id}")
        for role in ("input", "target"):
            media = metadata["media"][role]
            if media != {
                "file": f"{role}_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": FPS,
                "num_frames": TIME_STEPS,
            }:
                raise ValueError(f"wrong {role} media contract: {candidate.sample_id}")
            stats = optional[f"{role}_field_stats"]
            if stats["invalid_fraction"] != 0.0:
                raise ValueError(f"non-finite values in {role}: {candidate.sample_id}")
            if stats["below_display_fraction"] > 0.001 or stats["above_display_fraction"] > 0.001:
                raise ValueError(f"misleading display clipping in {role}: {candidate.sample_id}")
        prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
        if prompt != PROMPT + "\n":
            raise ValueError(f"Prompt drift: {candidate.sample_id}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate logical sample fingerprint")
        fingerprints.add(fingerprint)
        input_frame_digests.add(optional["renderer_frame_digest_input"])
        target_frame_digests.add(optional["renderer_frame_digest_target"])
        files = {
            name: {
                "bytes": (directory / name).stat().st_size,
                "sha256": sha256_file(directory / name),
            }
            for name in sorted(FILES)
        }
        records.append(
            {
                "ordinal": candidate.ordinal,
                "sample_id": candidate.sample_id,
                "split": candidate.split,
                "start_utc": candidate.start_utc,
                "end_utc": candidate.end_utc,
                "strata": STRATA[candidate.ordinal],
                "files": files,
                "input_stats": optional["input_field_stats"],
                "target_stats": optional["target_field_stats"],
            }
        )
    if len(input_frame_digests) != len(expected) or len(target_frame_digests) != len(expected):
        raise ValueError("Gate B selection contains duplicate rendered fields")

    report = {
        "schema_version": "task376-gate-b-audit/1",
        "result": "PASS",
        "pipeline_commit": args.pipeline_commit,
        "source_inventory_sha256": args.source_inventory_sha256,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "resume_verified": True,
        "selection_ordinals": GATE_B_ORDINALS,
        "samples": records,
        "checks": {
            "four_file_contract": "PASS",
            "metadata_1_2_and_commit_binding": "PASS",
            "input_target_media_alignment": "PASS",
            "source_timestamp_and_chunk_binding": "PASS",
            "fixed_scale_clipping_threshold": "PASS",
            "deterministic_selection_and_resume": "PASS",
            "unique_logical_and_rendered_samples": "PASS",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
