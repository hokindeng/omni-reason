#!/usr/bin/env python3
"""Completely audit Task_454 Full outputs and a deterministic reproduction set."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import boto3
import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import FULL_COMMIT, validate_metadata  # noqa: E402
from src.pipeline.config import CAMERA_DATASET, INPUT_FRAMES  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    decode_video,
    decoded_psnr,
    file_inventory,
    generate_sample,
    load_and_validate_raw_manifest,
    load_selection,
    load_selection_document,
    open_source,
    resolve_ffmpeg,
    sha256_file,
    stage_sources,
    validate_full_population_against_manifest,
)


def write_new_or_exact(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise FileExistsError(f"refusing to overwrite different Full audit record: {path}")
    with path.open("xb") as handle:
        handle.write(payload)


def duration_stratum(frames: int) -> str:
    if frames <= 100:
        return "duration-short"
    if frames <= 250:
        return "duration-medium"
    return "duration-long"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--reproduction-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--output-inventory", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ffmpeg")
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")

    selection_path = args.selection.resolve()
    scope, selections, exclusions, document = load_selection_document(selection_path)
    if scope != "full":
        raise ValueError("Full audit requires a complete Full selection")
    s3 = boto3.client("s3", region_name="us-east-2")
    manifest = load_and_validate_raw_manifest(s3)
    validate_full_population_against_manifest(selections, exclusions, manifest)
    staged = stage_sources(selections, cache_root=args.cache_root.resolve(), s3=s3)
    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    sample_root = args.sample_root.resolve()
    observed_ids = sorted(
        item.name
        for item in sample_root.iterdir()
        if item.is_dir() and not item.name.startswith(".")
    )
    expected_ids = sorted(selection.sample_id for selection in selections)
    if observed_ids != expected_ids:
        raise ValueError("sample-root identities differ from the complete Full selection")

    reproduction_root = args.reproduction_root.resolve()
    if reproduction_root.exists():
        if any(reproduction_root.iterdir()):
            raise ValueError("reproduction-root must start empty")
    else:
        reproduction_root.mkdir(parents=True)

    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    suite_counts: Counter[str] = Counter()
    duration_counts: Counter[str] = Counter()
    prompts: set[str] = set()
    minimum_psnr = float("inf")
    payload_bytes = 0
    inventory_rows: list[dict[str, Any]] = []
    for index, selection in enumerate(selections, start=1):
        sample_dir = sample_root / selection.sample_id
        before_resume = file_inventory(sample_dir)
        generate_sample(
            selection,
            hdf5_path=staged[selection.source_path],
            output_root=sample_root,
            commit=args.expected_commit,
            ffmpeg=ffmpeg,
        )
        if file_inventory(sample_dir) != before_resume:
            raise ValueError(f"resume changed sample bytes: {selection.sample_id}")
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=selection.sample_id,
            expected_commit=args.expected_commit,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate sample fingerprint: {selection.sample_id}")
        if source_id in source_ids:
            raise ValueError(f"duplicate source demonstration: {selection.sample_id}")
        fingerprints.add(fingerprint)
        source_ids.add(source_id)
        prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
        if prompt != selection.instruction + "\n":
            raise ValueError(f"Prompt differs from publisher instruction: {selection.sample_id}")
        prompts.add(prompt)
        suite_counts[selection.suite] += 1
        duration_counts[duration_stratum(selection.frames)] += 1

        root, context = open_source(selection, staged[selection.source_path])
        try:
            rgb = root["data"][selection.demo]["obs"][CAMERA_DATASET]
            for role, (start, end) in {
                "input": (0, INPUT_FRAMES),
                "target": (INPUT_FRAMES, context.total_frames),
            }.items():
                decoded = decode_video(sample_dir / f"{role}_video.mp4", ffmpeg=ffmpeg)
                source = np.flip(np.asarray(rgb[start:end], dtype=np.uint8), axis=1)
                psnr = decoded_psnr(source, decoded)
                if psnr < 35.0:
                    raise ValueError(f"decoded {role} source PSNR below 35 dB")
                if len(decoded) < 2 or not np.any(decoded[1:] != decoded[0]):
                    raise ValueError(f"decoded {role} is frozen: {selection.sample_id}")
                minimum_psnr = min(minimum_psnr, psnr)
        finally:
            root.close()
        for name, record in sorted(before_resume.items()):
            row = {"sample_id": selection.sample_id, "file": name, **record}
            inventory_rows.append(row)
            payload_bytes += record["bytes"]
        if index == 1 or index % 100 == 0 or index == len(selections):
            print(
                json.dumps(
                    {
                        "event": "full_audit_progress",
                        "completed_samples": index,
                        "total_samples": len(selections),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    inventory_payload = (
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for row in inventory_rows
        )
        + "\n"
    ).encode("utf-8")
    inventory_path = args.output_inventory.resolve()
    write_new_or_exact(inventory_path, inventory_payload)

    by_ordinal = {selection.candidate_ordinal: selection for selection in selections}
    reproduction_ordinals = {
        selections[position].candidate_ordinal
        for position in {
            0,
            len(selections) // 4,
            len(selections) // 2,
            (len(selections) * 3) // 4,
            len(selections) - 1,
        }
    }
    seen_suites: set[str] = set()
    for selection in selections:
        if selection.suite not in seen_suites:
            reproduction_ordinals.add(selection.candidate_ordinal)
            seen_suites.add(selection.suite)
    for gate_b in load_selection(PIPELINE_ROOT / "verification/gate_b_selection.json"):
        if gate_b.candidate_ordinal in by_ordinal:
            reproduction_ordinals.add(gate_b.candidate_ordinal)
    reproduced_ids: list[str] = []
    for ordinal in sorted(reproduction_ordinals):
        selection = by_ordinal[ordinal]
        reproduced = generate_sample(
            selection,
            hdf5_path=staged[selection.source_path],
            output_root=reproduction_root,
            commit=args.expected_commit,
            ffmpeg=ffmpeg,
        )
        if file_inventory(reproduced) != file_inventory(sample_root / selection.sample_id):
            raise ValueError(f"reproduction is not byte-identical: {selection.sample_id}")
        reproduced_ids.append(selection.sample_id)
    shutil.rmtree(reproduction_root)

    report = {
        "schema_version": "task454-full-audit/1",
        "scope": "full-final",
        "generation_commit": args.expected_commit,
        "raw_manifest_version_id": document["raw_manifest_version_id"],
        "raw_manifest_digest_sha256": document["raw_manifest_digest_sha256"],
        "selection_sha256": sha256_file(selection_path),
        "candidate_count": document["candidate_count"],
        "sample_count": len(selections),
        "exclusion_count": len(exclusions),
        "exclusions": exclusions,
        "payload_object_count": len(inventory_rows),
        "payload_bytes": payload_bytes,
        "output_inventory_sha256": hashlib.sha256(inventory_payload).hexdigest(),
        "suite_counts": dict(sorted(suite_counts.items())),
        "duration_counts": dict(sorted(duration_counts.items())),
        "unique_source_count": len(source_ids),
        "unique_fingerprint_count": len(fingerprints),
        "unique_prompt_count": len(prompts),
        "minimum_source_psnr_db": minimum_psnr,
        "resume_verified": True,
        "no_overwrite_verified": True,
        "reproduction_equivalence": "byte-identical",
        "reproduced_sample_ids": reproduced_ids,
        "status": "PASS",
    }
    payload = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_new_or_exact(args.audit_output.resolve(), payload)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
