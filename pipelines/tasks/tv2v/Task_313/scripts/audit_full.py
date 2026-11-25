#!/usr/bin/env python3
"""Complete local/Final/resume audit for Task 313 Full."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT / "scripts"))
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from full_generate import output_hashes
from publish_final import load_full_inventory
from src import config
from src.contracts import validate_sample_directory


def load_receipt(path: Path, expected_mode: str) -> dict:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (
        receipt.get("schema_version") != "tv2v-task313-final-readback/1"
        or receipt.get("mode") != expected_mode
        or receipt.get("pass") is not True
        or not isinstance(receipt.get("objects"), list)
    ):
        raise ValueError(f"invalid Final {expected_mode} receipt: {path}")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--generation-commit", required=True)
    parser.add_argument("--apply-receipt", type=Path, required=True)
    parser.add_argument("--resume-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not re.fullmatch(r"[0-9a-f]{40}", args.generation_commit):
        raise ValueError("generation commit must be full lowercase Git SHA")
    inventory = load_full_inventory(args.candidate_inventory)
    apply_receipt = load_receipt(args.apply_receipt, "create-only-apply")
    resume_receipt = load_receipt(args.resume_receipt, "verify-only-resume")
    expected_samples = inventory["accepted_sample_count"]
    expected_objects = expected_samples * 4
    for receipt in (apply_receipt, resume_receipt):
        if (
            receipt.get("generation_commit") != args.generation_commit
            or receipt.get("sample_count") != expected_samples
            or receipt.get("payload_object_count") != expected_objects
            or receipt.get("core_object_count") != expected_objects
            or len(receipt["objects"]) != expected_objects
        ):
            raise ValueError("Final receipt identity/counts differ")
    if (
        apply_receipt.get("created_count") != expected_objects
        or apply_receipt.get("resumed_count") != 0
        or resume_receipt.get("created_count") != 0
        or resume_receipt.get("resumed_count") != expected_objects
    ):
        raise ValueError("Final create-only or zero-create resume counts differ")
    identity_fields = (
        "relative",
        "key",
        "bytes",
        "sha256",
        "version_id",
        "etag",
        "sse",
    )
    apply_objects = [
        tuple(item[field] for field in identity_fields)
        for item in apply_receipt["objects"]
    ]
    resume_objects = [
        tuple(item[field] for field in identity_fields)
        for item in resume_receipt["objects"]
    ]
    if apply_objects != resume_objects:
        raise ValueError("Final exact-version readback identity differs on resume")

    sample_roots = sorted(path for path in args.source_root.iterdir() if path.is_dir())
    expected_ids = [item["sample_id"] for item in inventory["samples"]]
    if [path.name for path in sample_roots] != expected_ids:
        raise ValueError("local Full sample sequence differs from the sealed inventory")
    sources: set[tuple[str, int, int, int]] = set()
    fingerprints: set[str] = set()
    environment_counts: Counter[str] = Counter()
    repeat_policy_counts: Counter[str] = Counter()
    final_phase_counts: Counter[str] = Counter()
    for candidate, sample_root in zip(inventory["samples"], sample_roots, strict=True):
        validate_sample_directory(sample_root, expected_commit=args.generation_commit)
        metadata = json.loads(
            (sample_root / "metadata.json").read_text(encoding="utf-8")
        )
        source_window = metadata["optional"]["source_window"]
        env_slug = candidate["env_slug"]
        episode_id = int(candidate["episode_id"])
        source_key = (
            env_slug,
            episode_id,
            int(candidate["start_step"]),
            int(candidate["stop_step_exclusive"]),
        )
        if (
            metadata["source"]["split"] != env_slug
            or source_window["episode_id"] != episode_id
            or source_window["start_step"] != candidate["start_step"]
            or source_window["stop_step_exclusive"] != candidate["stop_step_exclusive"]
            or source_key in sources
        ):
            raise ValueError(
                f"Full source identity differs or repeats: {sample_root.name}"
            )
        sources.add(source_key)
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"Full fingerprint repeats: {sample_root.name}")
        fingerprints.add(fingerprint)
        audit_path = args.audit_root / f"{sample_root.name}.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if (
            audit.get("schema") != "tv2v-task313-full-sample-audit/1"
            or audit.get("pass") is not True
            or audit.get("env_slug") != env_slug
            or audit.get("episode_id") != episode_id
            or audit.get("source_window_id") != candidate["source_window_id"]
            or audit.get("repeated_frame_count") != candidate["repeated_frame_count"]
            or audit.get("minimum_repeated_frame_count")
            != candidate["repeated_frame_count"]
            or audit.get("output_sha256") != output_hashes(sample_root)
            or audit.get("final_phase_index")
            not in range(len(config.STATE_PHASE_LABELS))
        ):
            raise ValueError(f"Full replay/output audit differs: {sample_root.name}")
        environment_counts[env_slug] += 1
        repeat_policy_counts[
            "zero-repeat"
            if candidate["repeated_frame_count"] == 0
            else "minimum-repeat"
        ] += 1
        final_phase_counts[config.STATE_PHASE_LABELS[audit["final_phase_index"]]] += 1
    report = {
        "schema_version": "tv2v-task313-full-audit/1",
        "generation_commit": args.generation_commit,
        "source_unit_count": inventory["source_unit_count"],
        "sample_count": expected_samples,
        "excluded_source_unit_count": inventory["excluded_source_unit_count"],
        "payload_object_count": expected_objects,
        "payload_bytes": apply_receipt["payload_bytes"],
        "unique_source_window_count": len(sources),
        "unique_fingerprint_count": len(fingerprints),
        "environment_counts": dict(sorted(environment_counts.items())),
        "repeat_policy_counts": dict(sorted(repeat_policy_counts.items())),
        "final_phase_counts": dict(sorted(final_phase_counts.items())),
        "exact_version_readback": True,
        "zero_create_resume": True,
        "audited_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "pass": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
