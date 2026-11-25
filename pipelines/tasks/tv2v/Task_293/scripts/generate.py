#!/usr/bin/env python3
"""Generate deterministic Task 293 samples from frozen native-source artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DEFAULT_CONFIG,
    EXPECTED_FORMAL_CANDIDATE_INVENTORY_SHA256,
    EXPECTED_FORMAL_SOURCE_MANIFEST_SHA256,
    GENERATION_AUDIT_SCHEMA,
)
from src.pipeline.manifests import (  # noqa: E402
    load_candidate_inventory,
    load_source_manifest,
    select_candidates,
)
from src.pipeline.pipeline import generate_candidate  # noqa: E402
from src.pipeline.source import SourceResolver  # noqa: E402


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def write_new_or_identical(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing audit symlink: {path}")
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different audit: {path}")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=PIPELINE_ROOT / "source_manifest.json",
    )
    parser.add_argument(
        "--candidate-inventory",
        type=Path,
        default=PIPELINE_ROOT / "candidate_inventory.json",
    )
    parser.add_argument("--raw-root", type=Path, default=PIPELINE_ROOT / "raw")
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    parser.add_argument("--audit-output", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument(
        "--sample-index", type=non_negative, action="append", default=[]
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-preflight", dest="formal", action="store_false")
    mode.add_argument("--formal", dest="formal", action="store_true")
    parser.set_defaults(formal=True)
    parser.add_argument("--expected-commit")
    parser.add_argument(
        "--expected-source-manifest-sha256",
        default=EXPECTED_FORMAL_SOURCE_MANIFEST_SHA256,
    )
    parser.add_argument(
        "--expected-candidate-inventory-sha256",
        default=EXPECTED_FORMAL_CANDIDATE_INVENTORY_SHA256,
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit does not equal clean repository HEAD")
    source_manifest = load_source_manifest(
        args.source_manifest, require_formal=args.formal
    )
    candidate_inventory = load_candidate_inventory(
        args.candidate_inventory,
        source_manifest=source_manifest,
        require_formal=args.formal,
    )
    expected_digests = (
        args.expected_source_manifest_sha256,
        args.expected_candidate_inventory_sha256,
    )
    if args.formal and any(value is None for value in expected_digests):
        parser.error(
            "--formal requires both --expected-source-manifest-sha256 and "
            "--expected-candidate-inventory-sha256"
        )
    if (
        args.expected_source_manifest_sha256 is not None
        and args.expected_source_manifest_sha256
        != source_manifest.source_manifest_sha256
    ):
        raise ValueError("source manifest differs from the expected frozen digest")
    if (
        args.expected_candidate_inventory_sha256 is not None
        and args.expected_candidate_inventory_sha256
        != candidate_inventory.candidate_inventory_sha256
    ):
        raise ValueError("candidate inventory differs from the expected frozen digest")
    selected = select_candidates(
        candidate_inventory,
        num_samples=args.num_samples,
        indexes=args.sample_index,
    )
    resolver = SourceResolver(args.raw_root, source_manifest)
    if args.output_root.is_symlink():
        raise ValueError("--output-root must not be a symlink")
    output_root = (
        args.output_root if args.formal else args.output_root / "_local-preflight"
    )
    results = [
        generate_candidate(
            candidate,
            source_manifest=source_manifest,
            resolver=resolver,
            output_root=output_root,
            commit=commit,
            ffmpeg=args.ffmpeg,
            ffprobe=args.ffprobe,
            allow_local_https_source=not args.formal,
        )
        for candidate in selected
    ]
    fingerprints = [item["sample_fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("generation produced duplicate sample fingerprints")
    schema_episode = source_manifest.episodes[0]
    schema_proprio = schema_episode.proprio
    audit = {
        "schema_version": GENERATION_AUDIT_SCHEMA,
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "formal": args.formal,
        "result_class": "formal-valid" if args.formal else "local-preflight-valid",
        "source_formal_ready": source_manifest.formal_ready,
        "candidate_formal_ready": candidate_inventory.formal_ready,
        "source_formal_blockers": list(source_manifest.formal_blockers),
        "candidate_formal_blockers": list(candidate_inventory.formal_blockers),
        "source_scope": source_manifest.scope,
        "candidate_scope": candidate_inventory.scope,
        "source_contract": {
            "dataset": DEFAULT_CONFIG.source_dataset,
            "repository": DEFAULT_CONFIG.source_repository,
            "data_revision": source_manifest.data_revision,
            "code_repository": DEFAULT_CONFIG.source_code_repository,
            "code_revision": DEFAULT_CONFIG.source_code_revision,
            "license": DEFAULT_CONFIG.source_license,
            "gated_access_verified": source_manifest.gated_access_verified,
            "gated_access_evidence_sha256": (
                source_manifest.gated_access_evidence_sha256
            ),
            "privacy_status": source_manifest.privacy_status,
            "privacy_evidence_sha256": source_manifest.privacy_evidence_sha256,
            "task_catalog_upstream_file": (
                source_manifest.task_catalog_upstream_file.safe_record()
            ),
            "task_catalog_export_file": (
                source_manifest.task_catalog_export_file.safe_record()
            ),
        },
        "conditioning_schema": {
            "rate_hz": DEFAULT_CONFIG.rate_hz,
            "views": [
                {
                    "name": view,
                    "fps": camera.fps,
                    "width": camera.width,
                    "height": camera.height,
                }
                for view, camera in schema_episode.cameras
            ],
            "timestamp": {
                "dataset": schema_proprio.timestamp_dataset,
                "dtype": schema_proprio.timestamp_dtype,
                "unit": schema_proprio.timestamp_unit,
            },
            "state": {
                "dataset": schema_proprio.state_dataset,
                "dtype": schema_proprio.state_dtype,
                "feature_order": list(schema_proprio.state_feature_order),
                "units": list(schema_proprio.state_units),
            },
            "action": {
                "dataset": schema_proprio.action_dataset,
                "dtype": schema_proprio.action_dtype,
                "index_dataset": schema_proprio.action_index_dataset,
                "index_dtype": schema_proprio.action_index_dtype,
                "index_mode": schema_proprio.action_index_mode,
                "timestamp_mode": schema_proprio.action_timestamp_mode,
                "semantics": schema_proprio.action_semantics,
                "feature_order": list(schema_proprio.action_feature_order),
                "units": list(schema_proprio.action_units),
            },
            "unconditioned_state_datasets": [
                item.safe_record()
                for item in schema_proprio.unconditioned_state_datasets
            ],
        },
        "generation_commit": commit,
        "source_manifest_sha256": source_manifest.source_manifest_sha256,
        "candidate_inventory_sha256": (candidate_inventory.candidate_inventory_sha256),
        "selection": {
            "mode": (
                "first-n"
                if args.num_samples is not None
                else "explicit-indexes"
                if args.sample_index
                else "all-frozen-candidates"
            ),
            "candidate_indexes": [item.index for item in selected],
            "sample_ids": [item.sample_id for item in selected],
        },
        "states": {
            state: sum(item["state"] == state for item in results)
            for state in ("generated", "verified-existing")
        },
        "results": results,
        "valid": True,
    }
    if args.audit_output is not None:
        write_new_or_identical(args.audit_output, audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
