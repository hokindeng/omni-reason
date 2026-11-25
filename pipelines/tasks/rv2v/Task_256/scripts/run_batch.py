#!/usr/bin/env python3
"""Formal Validation/Full generation, versioned upload, and S3 readback audit."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.catalog import Candidate, catalog, load_inventory  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG, REFERENCE_PATHS  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    CORE_FILES,
    generate_candidate,
    validate_sample_dir,
)
from src.pipeline.storage import S3Identity, S3Store, sha256_file  # noqa: E402

VALIDATION_ROOT = DEFAULT_CONFIG.validation_s3_root
FINAL_PREFIX = DEFAULT_CONFIG.final_s3_prefix
RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
S3_CLIENT_CONFIG = Config(
    connect_timeout=10,
    read_timeout=30,
    retries={"max_attempts": 20, "mode": "adaptive"},
    tcp_keepalive=True,
    max_pool_connections=32,
)


def _review_prefix(mode: str, run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run ID must be the 64-character generation_run_id digest")
    stage = {"validation": "gate-b", "full": "gate-c"}.get(mode)
    if stage is None:
        raise ValueError(f"unsupported mode: {mode}")
    return f"{VALIDATION_ROOT}{run_id}/{stage}/"


def _validate_output_prefix(mode: str, prefix: str, run_id: str) -> None:
    if mode == "validation":
        expected = _review_prefix(mode, run_id)
        if prefix != expected:
            raise ValueError(f"Validation output must equal {expected}")
    elif mode == "full":
        _review_prefix(mode, run_id)
        if prefix != FINAL_PREFIX:
            raise ValueError(f"Full output must equal canonical Final {FINAL_PREFIX}")
    else:
        raise ValueError(f"unsupported mode: {mode}")


def _new_readback_directory(temporary_root: Path, sample_id: str) -> Path:
    parent = Path(
        tempfile.mkdtemp(prefix=f".readback-{sample_id}.", dir=temporary_root)
    )
    readback = parent / sample_id
    readback.mkdir()
    return readback


def _require_candidate_raw_identity(candidate: Candidate) -> None:
    raw = candidate.row.get("raw_identity")
    if not isinstance(raw, dict):
        raise ValueError(f"candidate lacks versioned Raw identity: {candidate.sample_id}")
    for field in ("annotation_archive", "pose", "calibration", "camera_manifest"):
        item = raw.get(field)
        if not isinstance(item, dict) or not all(
            item.get(name) for name in ("uri", "version_id", "bytes", "sha256")
        ):
            raise ValueError(f"candidate lacks versioned Raw {field}: {candidate.sample_id}")


def _assert_canonical_final_empty(client: object) -> None:
    response = client.list_objects_v2(  # type: ignore[attr-defined]
        Bucket="__OMNI_RV2V_BUCKET__",
        Prefix="final/taxonomy/Task_256_lane_topology_annotation/",
        MaxKeys=1,
    )
    if response.get("KeyCount", 0):
        raise FileExistsError(
            "canonical Task 256 Final prefix is not empty; stop and request an exact repair plan"
        )


def _list_bucket_keys(client: object, *, bucket: str, prefix: str) -> set[str]:
    keys: set[str] = set()
    continuation: str | None = None
    while True:
        kwargs: dict[str, object] = {"Bucket": bucket, "Prefix": prefix}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        response = client.list_objects_v2(**kwargs)  # type: ignore[attr-defined]
        keys.update(str(row["Key"]) for row in response.get("Contents", []))
        if not response.get("IsTruncated"):
            return keys
        continuation = str(response["NextContinuationToken"])


def _require_matching_registration(
    store: S3Store,
    *,
    registration_uri: str,
    inventory_path: Path,
    commit: str,
) -> S3Identity:
    try:
        registration = store._existing(registration_uri, sha256_file(inventory_path))
    except (FileExistsError, ValueError) as error:
        raise FileExistsError(
            "Task 256 Full registration identity diverges; stop and request an exact repair plan"
        ) from error
    if registration is None:
        raise FileExistsError(
            "canonical Task 256 Final contains objects without this exact run registration; "
            "stop and request an exact repair plan"
        )
    registration_bucket, registration_key = registration_uri[5:].split("/", 1)
    head = store.client.head_object(  # type: ignore[attr-defined]
        Bucket=registration_bucket,
        Key=registration_key,
        VersionId=registration.version_id,
        ChecksumMode="ENABLED",
    )
    metadata = head.get("Metadata", {})
    if metadata.get("mode") != "full" or metadata.get("generation-commit") != commit:
        raise FileExistsError(
            "canonical Task 256 Final registration does not match this Full invocation; "
            "stop and request an exact repair plan"
        )
    return registration


def _final_preflight(
    store: S3Store,
    *,
    commit: str,
    inventory_path: Path,
    evidence_prefix: str,
    expected_sample_ids: set[str],
) -> str:
    """Permit only an empty Final or an exact, previously registered own run."""
    bucket_prefix = FINAL_PREFIX.removeprefix("s3://__OMNI_RV2V_BUCKET__/")
    existing_keys = _list_bucket_keys(
        store.client,
        bucket="__OMNI_RV2V_BUCKET__",
        prefix=bucket_prefix,
    )
    if not existing_keys:
        return "empty"

    _require_matching_registration(
        store,
        registration_uri=f"{evidence_prefix}source-inventory.json",
        inventory_path=inventory_path,
        commit=commit,
    )
    allowed_relative_paths = {*CORE_FILES, *REFERENCE_PATHS}
    for key in existing_keys:
        relative = key.removeprefix(bucket_prefix)
        sample_id, separator, sample_path = relative.partition("/")
        if (
            not separator
            or sample_id not in expected_sample_ids
            or sample_path not in allowed_relative_paths
        ):
            raise FileExistsError(
                "canonical Task 256 Final contains an object outside the registered run; "
                "stop and request an exact repair plan"
            )
    return "registered-resume"


def _upload_sample(
    store: S3Store,
    *,
    sample_dir: Path,
    prefix: str,
    temporary_root: Path,
) -> tuple[dict[str, Any], Path, str]:
    identities: dict[str, S3Identity] = {}
    relative_paths = [Path(filename) for filename in sorted(CORE_FILES)]
    relative_paths.extend(
        sorted(
            path.relative_to(sample_dir)
            for path in (sample_dir / "reference").rglob("*")
            if path.is_file()
        )
    )
    expected_keys = {f"{prefix}{sample_dir.name}/{path.as_posix()}" for path in relative_paths}
    response = store.client.list_objects_v2(  # type: ignore[attr-defined]
        Bucket="__OMNI_RV2V_BUCKET__",
        Prefix=f"{prefix.removeprefix('s3://__OMNI_RV2V_BUCKET__/')}{sample_dir.name}/",
        MaxKeys=len(expected_keys) + 1,
    )
    existing_keys = {str(row["Key"]) for row in response.get("Contents", [])}
    expected_bucket_keys = {
        key.removeprefix("s3://__OMNI_RV2V_BUCKET__/") for key in expected_keys
    }
    if not existing_keys.issubset(expected_bucket_keys):
        raise FileExistsError(
            f"divergent destination sample cannot resume: {sample_dir.name}"
        )
    if existing_keys == expected_bucket_keys:
        upload_status = "resumed"
    elif existing_keys:
        upload_status = "recovered"
    else:
        upload_status = "created"
    for relative_path in relative_paths:
        relative = relative_path.as_posix()
        path = sample_dir / relative_path
        content_type = {
            ".mp4": "video/mp4",
            ".png": "image/png",
            ".txt": "text/plain; charset=utf-8",
            ".json": "application/json",
        }[path.suffix]
        identities[relative] = store.put_file_no_overwrite(
            path,
            uri=f"{prefix}{sample_dir.name}/{relative}",
            content_type=content_type,
            extra_metadata={"sample-id": sample_dir.name},
        )
    readback = _new_readback_directory(temporary_root, sample_dir.name)
    for relative, identity in identities.items():
        destination = readback / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        store.download_version(identity=identity, destination=destination)
    return (
        {relative: identity.manifest_dict() for relative, identity in identities.items()},
        readback,
        upload_status,
    )


def _remove_ephemeral_tree(path: Path, *, work_root: Path) -> None:
    resolved = path.resolve()
    root = work_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"refusing to remove path outside work root: {path}")
    shutil.rmtree(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("validation", "full"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--av2-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--candidate-index", action="append", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.workers > 16:
        raise ValueError("workers must be between 1 and 16")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    inventory = load_inventory(args.inventory, require_complete=True)
    candidates = catalog(
        inventory,
        annotation_root=args.annotation_root,
        av2_root=args.av2_root,
    )
    selected_indices = set(args.candidate_index or range(len(candidates)))
    if args.mode == "validation" and not args.candidate_index:
        raise ValueError("Validation requires explicit representative candidate indices")
    if not selected_indices.issubset(set(range(len(candidates)))):
        raise ValueError("candidate index falls outside complete inventory")
    if args.mode == "full" and selected_indices != set(range(len(candidates))):
        raise ValueError("Full generation must cover every canonical candidate")
    review_prefix = _review_prefix(args.mode, args.run_id)
    prefix = review_prefix if args.mode == "validation" else FINAL_PREFIX
    _validate_output_prefix(args.mode, prefix, args.run_id)
    selected = [candidate for candidate in candidates if candidate.candidate_index in selected_indices]
    for candidate in selected:
        _require_candidate_raw_identity(candidate)
    args.work_root.mkdir(parents=True, exist_ok=True)
    s3_client = boto3.client(
        "s3", region_name="us-east-2", config=S3_CLIENT_CONFIG
    )
    store = S3Store(s3_client)
    evidence_prefix = (
        "s3://__OMNI_RV2V_BUCKET__/evidence/Task_256_lane_topology_annotation/runs/"
        f"{args.run_id}/{'gate-b' if args.mode == 'validation' else 'gate-c'}/"
    )
    final_preflight = None
    if args.mode == "full":
        final_preflight = _final_preflight(
            store,
            commit=commit,
            inventory_path=args.inventory,
            evidence_prefix=evidence_prefix,
            expected_sample_ids={candidate.sample_id for candidate in selected},
        )
    source_inventory_identity = store.put_file_no_overwrite(
        args.inventory,
        uri=f"{evidence_prefix}source-inventory.json",
        content_type="application/json",
        extra_metadata={"mode": args.mode, "generation-commit": commit},
    )
    if args.mode == "full":
        _require_matching_registration(
            store,
            registration_uri=f"{evidence_prefix}source-inventory.json",
            inventory_path=args.inventory,
            commit=commit,
        )

    def process(candidate: Candidate) -> dict[str, Any]:
        local = generate_candidate(
            candidate,
            output_root=args.work_root / "generated",
            commit=commit,
            verify_raw=True,
        )
        sample_dir = args.work_root / "generated" / candidate.sample_id
        uploaded, readback, upload_status = _upload_sample(
            store,
            sample_dir=sample_dir,
            prefix=prefix,
            temporary_root=args.work_root,
        )
        readback_audit = validate_sample_dir(
            readback,
            candidate=candidate,
            expected_commit=commit,
            verify_raw=True,
        )
        row = {
            "local": local,
            "uploaded": uploaded,
            "upload_status": upload_status,
            "readback": readback_audit,
        }
        _remove_ephemeral_tree(sample_dir, work_root=args.work_root)
        _remove_ephemeral_tree(readback.parent, work_root=args.work_root)
        return row

    rows = []
    if args.workers == 1:
        rows = [process(candidate) for candidate in selected]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process, candidate): candidate for candidate in selected}
            for completed, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                print(f"samples {completed}/{len(futures)}", flush=True)
    rows.sort(key=lambda row: int(row["local"]["candidate_index"]))
    report = {
        "schema": "rv2v-task256-formal-run/1",
        "mode": args.mode,
        "run_id": args.run_id,
        "generation_commit": commit,
        "inventory_digest": inventory["inventory_digest"],
        "output_prefix": prefix,
        "review_prefix": review_prefix,
        "final_preflight": final_preflight,
        "workers": args.workers,
        "sample_count": len(rows),
        "core_object_count": len(rows) * 4,
        "reference_object_count": sum(
            row["readback"]["reference_object_count"] for row in rows
        ),
        "payload_object_count": sum(
            row["readback"]["payload_object_count"] for row in rows
        ),
        "payload_bytes": sum(
            sum(item["bytes"] for item in row["readback"]["files"].values())
            + sum(
                item["bytes"]
                for item in row["readback"]["reference_files"].values()
            )
            for row in rows
        ),
        "created_sample_count": sum(
            row["upload_status"] == "created" for row in rows
        ),
        "resumed_sample_count": sum(
            row["upload_status"] == "resumed" for row in rows
        ),
        "recovered_sample_count": sum(
            row["upload_status"] == "recovered" for row in rows
        ),
        "source_inventory": source_inventory_identity.manifest_dict(),
        "evidence_prefix": evidence_prefix,
        "candidate_indices": sorted(selected_indices),
        "samples": rows,
        "all_valid": all(row["local"]["valid"] and row["readback"]["valid"] for row in rows),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["resumed_sample_count"] == len(rows):
        audit_name = "resume-audit.json"
    elif report["created_sample_count"] == len(rows):
        audit_name = "generation-audit.json"
    else:
        audit_name = "partial-resume-audit.json"
    identity = store.put_file_no_overwrite(
        args.report,
        uri=f"{evidence_prefix}{audit_name}",
        content_type="application/json",
        extra_metadata={"mode": args.mode, "generation-commit": commit},
    )
    print(
        json.dumps(
            {
                "report": str(args.report),
                "report_s3": identity.manifest_dict(),
                "sample_count": len(rows),
            }
        )
    )


if __name__ == "__main__":
    main()
