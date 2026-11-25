#!/usr/bin/env python3
"""Validate and intake selected native Hypersim diffuse targets to Raw S3."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import h5py
import numpy as np
from botocore.exceptions import ClientError

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.catalog import build_candidates, validate_official_catalog  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    OFFICIAL_SCENE_BASE_URL,
    RAW_S3_URI,
    SOURCE_SIZE,
)
from src.pipeline.sources import (  # noqa: E402
    HypersimSource,
    download_raw_catalog,
    member_names,
)

UPSTREAM_TOOLKIT_COMMIT = "c85b2879c8da8ded2f4c24d2630c1ab4451999b2"


def _parse_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("indices must be integers") from error
    if not indices or len(indices) != len(set(indices)) or min(indices) < 0:
        raise argparse.ArgumentTypeError("indices must be non-negative and unique")
    return indices


def _validate_payload(payload: bytes, label: str) -> None:
    with h5py.File(io.BytesIO(payload), "r") as handle:
        if "dataset" not in handle:
            raise ValueError(f"missing dataset key: {label}")
        values = np.asarray(handle["dataset"])
    expected_shape = (SOURCE_SIZE[1], SOURCE_SIZE[0], 3)
    if values.shape != expected_shape:
        raise ValueError(f"unexpected diffuse shape for {label}: {values.shape}")
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError(f"diffuse target is not floating point: {label}")
    if not np.isfinite(values).all():
        raise ValueError(f"diffuse target contains non-finite values: {label}")


def _put_fail_closed(s3, bucket: str, key: str, payload: bytes) -> dict:
    sha256 = hashlib.sha256(payload).hexdigest()
    try:
        existing = s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey"}:
            raise
    else:
        if (
            existing.get("ContentLength") != len(payload)
            or existing.get("Metadata", {}).get("sha256") != sha256
        ):
            raise FileExistsError(f"Raw collision with unverifiable bytes: s3://{bucket}/{key}")
        return {
            "key": key,
            "bytes": len(payload),
            "sha256": sha256,
            "etag": existing["ETag"].strip('"'),
            "version_id": existing.get("VersionId"),
            "status": "verified_existing",
        }
    result = s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        Metadata={"sha256": sha256},
    )
    return {
        "key": key,
        "bytes": len(payload),
        "sha256": sha256,
        "etag": result["ETag"].strip('"'),
        "version_id": result.get("VersionId"),
        "status": "uploaded",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-indices", type=_parse_indices, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Required acknowledgement for Raw S3 writes; omit for validation only",
    )
    args = parser.parse_args()

    import boto3

    parsed = urlparse(RAW_S3_URI)
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/")
    s3 = boto3.client("s3")
    catalog_path = args.output.parent / "metadata_images_split_scene_v1.csv"
    download_raw_catalog(catalog_path)
    candidates, stats = build_candidates(catalog_path)
    validate_official_catalog(stats)
    if max(args.candidate_indices) >= len(candidates):
        raise ValueError("candidate index is outside the frozen catalog")

    selected = [candidates[index] for index in args.candidate_indices]
    frames = sorted(
        {
            (candidate.scene, candidate.camera, frame)
            for candidate in selected
            for frame in candidate.frames
        }
    )
    records: list[dict] = []
    source = HypersimSource(OFFICIAL_SCENE_BASE_URL)
    try:
        for ordinal, (scene, camera, frame) in enumerate(frames, 1):
            member = member_names(scene, camera, frame)["diffuse_reflectance"]
            payload = source._read_member(scene, member)
            _validate_payload(payload, member)
            key = f"{prefix}scenes/{member}"
            if args.upload:
                record = _put_fail_closed(s3, bucket, key, payload)
            else:
                record = {
                    "key": key,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "status": "validated_only",
                }
            records.append(record)
            print(f"{ordinal}/{len(frames)} {record['status']} {member}", flush=True)
    finally:
        source.close()

    provenance = {
        "candidate_indices": list(args.candidate_indices),
        "canonical_layout": (
            "scenes/<scene>/images/scene_<camera>_final_hdf5/"
            "<frame>.diffuse_reflectance.hdf5"
        ),
        "dataset": "Apple Hypersim v1 public image release",
        "dataset_license_status": (
            "CC BY-SA 3.0 as recorded upstream; toolkit code license tracked separately"
        ),
        "date": date.today().isoformat(),
        "intake_scope": (
            f"Gate B selected-window diffuse Raw only; {len(selected)} deterministic "
            f"candidates / {len(frames)} unique frames / {len(records)} HDF5 objects; "
            "RGB and render_entity_id reuse Task_137 Raw"
        ),
        "privacy_disposition": (
            "synthetic interiors; official public exclusions honored; residual "
            "rendered text/logo review remains required"
        ),
        "shared_raw_dependency": (
            "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
            "Task_137_video_surface_normal_estimation_data-pipeline/hypersim/v1/"
        ),
        "upstream_scene_base_url": OFFICIAL_SCENE_BASE_URL,
        "upstream_toolkit": "https://github.com/apple/ml-hypersim",
        "upstream_toolkit_commit": UPSTREAM_TOOLKIT_COMMIT,
    }
    provenance_payload = (json.dumps(provenance, indent=2) + "\n").encode()
    if args.upload:
        records.insert(
            0,
            _put_fail_closed(
                s3, bucket, f"{prefix}provenance/source.json", provenance_payload
            ),
        )
    manifest = {
        "schema": "tv2v-raw-intake-manifest/1.0",
        "task": "Task_327_video-delighting-material-recovery",
        "date": date.today().isoformat(),
        "scope": provenance["intake_scope"],
        "bucket": bucket,
        "prefix": prefix,
        "candidate_indices": list(args.candidate_indices),
        "source_frames": len(frames),
        "hdf5_objects": len(frames),
        "payload_objects_before_manifest": len(records),
        "payload_bytes_before_manifest": sum(item["bytes"] for item in records),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.upload:
        manifest_payload = args.output.read_bytes()
        manifest_key = (
            f"{prefix}manifests/{date.today().isoformat()}_task327-gate-b-"
            "raw-intake-manifest.json"
        )
        result = _put_fail_closed(s3, bucket, manifest_key, manifest_payload)
        print(f"manifest {result['status']} s3://{bucket}/{manifest_key}")


if __name__ == "__main__":
    main()
