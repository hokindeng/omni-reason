#!/usr/bin/env python3
"""Run formal Task 254 Validation or Full against versioned S3 Raw."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline.archive import extract_zip_safely
from src.pipeline.catalog import (
    Candidate,
    catalog,
    load_inventory,
    select_candidates,
)
from src.pipeline.config import DEFAULT_CONFIG
from src.pipeline.sample_io import (
    FOUR_FILES,
    generate_candidate,
    validate_sample_dir,
)
from src.pipeline.storage import ObjectIdentity, S3Store, parse_s3_uri

FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_254_depth_map_video_rendering/"
)
VALIDATION_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_254_depth_map_video_rendering/runs/"
)
CONTENT_TYPES = {
    "input_video.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "metadata.json": "application/json",
}


def _validate_output_prefix(scope: str, prefix: str) -> None:
    if not prefix.endswith("/"):
        raise ValueError("output prefix must end with '/'")
    if scope == "full":
        if prefix != FINAL_PREFIX:
            raise ValueError(f"Full output must equal canonical Final {FINAL_PREFIX}")
    elif not prefix.startswith(VALIDATION_ROOT):
        raise ValueError(f"Validation output must be below {VALIDATION_ROOT}")


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _sample_object_identities(
    sample_prefix: str, *, store: S3Store
) -> dict[str, ObjectIdentity]:
    _bucket, prefix_key = parse_s3_uri(sample_prefix)
    listed = store.list_current(sample_prefix)
    names: set[str] = set()
    for item in listed:
        key = str(item["Key"])
        if not key.startswith(prefix_key):
            raise AssertionError("S3 prefix listing escaped requested key")
        name = key[len(prefix_key) :]
        if "/" in name or not name:
            raise ValueError(f"unexpected nested object below {sample_prefix}: {name}")
        names.add(name)
    if not names:
        return {}
    if names != FOUR_FILES:
        raise ValueError(
            f"existing sample prefix is partial or non-canonical: {sample_prefix}: {sorted(names)}"
        )
    result: dict[str, ObjectIdentity] = {}
    for name in sorted(names):
        identity = store.current_identity(f"{sample_prefix}{name}")
        if identity is None:
            raise ValueError(f"listed object disappeared during audit: {sample_prefix}{name}")
        result[name] = identity
    return result


def _readback_sample(
    *,
    candidate: Candidate,
    identities: dict[str, ObjectIdentity],
    destination: Path,
    commit: str,
    store: S3Store,
) -> dict[str, Any]:
    destination.mkdir(parents=True)
    for name, identity in identities.items():
        observed = store.download_version(
            uri=identity.uri,
            version_id=identity.version_id,
            destination=destination / name,
            expected_bytes=identity.bytes,
            expected_sha256=identity.sha256,
        )
        if observed.etag != identity.etag:
            raise ValueError(f"complete GET ETag drift for {identity.uri}")
    return validate_sample_dir(
        destination,
        candidate=candidate,
        expected_commit=commit,
        verify_raw=True,
    )


def _upload_sample(
    *, sample_dir: Path, sample_prefix: str, store: S3Store
) -> dict[str, ObjectIdentity]:
    identities: dict[str, ObjectIdentity] = {}
    for name in sorted(FOUR_FILES):
        identities[name] = store.put_file_no_overwrite(
            sample_dir / name,
            uri=f"{sample_prefix}{name}",
            content_type=CONTENT_TYPES[name],
            metadata={"task-id": "Task_254", "sample-id": sample_dir.name},
        )
    return identities


def _identity_result(identity: ObjectIdentity) -> dict[str, object]:
    return {
        "uri": identity.uri,
        "bytes": identity.bytes,
        "sha256": identity.sha256,
        "etag": identity.etag,
        "version_id": identity.version_id,
        "checksum_sha256": identity.checksum_sha256,
    }


def _readback_destination(sequence_work: Path, candidate: Candidate) -> Path:
    """Keep the canonical sample ID as the directory basename for validation."""
    return sequence_work / "readback" / candidate.sample_id


def _distribution(results: list[dict[str, Any]]) -> dict[str, Any]:
    invalid = [
        float(value)
        for row in results
        for value in row["validation"]["source_window"]["invalid_depth_fraction"][
            "per_frame"
        ]
    ]
    points = np.quantile(np.asarray(invalid, dtype=np.float64), [0, 0.05, 0.5, 0.95, 1])
    split_counts = Counter(str(row["split"]) for row in results)
    frame_counts = Counter(int(row["validation"]["num_frames"]) for row in results)
    return {
        "sample_count_by_split": dict(sorted(split_counts.items())),
        "sample_count_by_frame_count": {
            str(key): value for key, value in sorted(frame_counts.items())
        },
        "invalid_depth_frame_count": len(invalid),
        "frames_with_any_invalid_depth": sum(value > 0 for value in invalid),
        "frames_with_all_invalid_depth": sum(value == 1 for value in invalid),
        "invalid_depth_fraction_quantiles": {
            name: round(float(value), 12)
            for name, value in zip(
                ("minimum", "p05", "median", "p95", "maximum"),
                points,
                strict=True,
            )
        },
    }


def _process_sequence(
    sequence_candidates: list[Candidate],
    *,
    output_prefix: str,
    work_root: Path,
    commit: str,
    resume: bool,
    store: S3Store,
) -> list[dict[str, Any]]:
    first = sequence_candidates[0]
    archive = dict(first.sequence_row["source_archive"])
    sequence_work = Path(
        tempfile.mkdtemp(prefix=f"{first.split}-{first.video_id}-", dir=work_root)
    )
    try:
        archive_path = sequence_work / f"{first.video_id}.zip"
        store.download_version(
            uri=str(archive["s3_uri"]),
            version_id=str(archive["version_id"]),
            destination=archive_path,
            expected_bytes=int(archive["bytes"]),
            expected_sha256=str(archive["sha256"]),
        )
        extracted = sequence_work / "extracted"
        extract_zip_safely(archive_path, extracted)
        results: list[dict[str, Any]] = []
        for original in sequence_candidates:
            candidate = replace(original, raw_root=extracted)
            sample_prefix = f"{output_prefix}{candidate.sample_id}/"
            identities = _sample_object_identities(sample_prefix, store=store)
            readback = _readback_destination(sequence_work, candidate)
            if identities:
                if not resume:
                    raise FileExistsError(
                        f"validated resume was not requested for existing {sample_prefix}"
                    )
                audit = _readback_sample(
                    candidate=candidate,
                    identities=identities,
                    destination=readback,
                    commit=commit,
                    store=store,
                )
                state = "verified-existing"
            else:
                generated_root = sequence_work / "generated"
                audit = generate_candidate(
                    candidate,
                    output_root=generated_root,
                    commit=commit,
                    verify_raw=True,
                )
                sample_dir = generated_root / candidate.sample_id
                identities = _upload_sample(
                    sample_dir=sample_dir, sample_prefix=sample_prefix, store=store
                )
                audit = _readback_sample(
                    candidate=candidate,
                    identities=identities,
                    destination=readback,
                    commit=commit,
                    store=store,
                )
                state = "generated-uploaded-readback"
            results.append(
                {
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.candidate_index,
                    "split": candidate.split,
                    "video_id": candidate.video_id,
                    "segment_index": candidate.segment_index,
                    "state": state,
                    "objects": {
                        name: _identity_result(identity)
                        for name, identity in sorted(identities.items())
                    },
                    "validation": audit,
                }
            )
            if readback.exists():
                shutil.rmtree(readback)
            generated = sequence_work / "generated" / candidate.sample_id
            if generated.exists():
                shutil.rmtree(generated)
        return results
    finally:
        shutil.rmtree(sequence_work)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("validation", "full"), required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--candidate-indices", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    _validate_output_prefix(args.scope, args.output_prefix)
    if args.scope == "validation" and not args.candidate_indices:
        raise SystemExit("Validation requires explicit --candidate-indices")
    if args.scope == "full" and args.candidate_indices is not None:
        raise SystemExit("Full must run the complete inventory, without sparse selection")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise SystemExit(
            f"clean generation commit {commit} differs from {args.expected_commit}"
        )
    inventory = load_inventory(
        args.inventory, require_complete=True, require_raw_identity=True
    )
    population = catalog(inventory, raw_root=Path("."))
    selected = select_candidates(
        population,
        num_samples=None,
        candidate_indices=args.candidate_indices,
    )
    grouped: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for candidate in selected:
        grouped[(candidate.split, candidate.video_id)].append(candidate)
    args.work_root.mkdir(parents=True, exist_ok=True)
    store = S3Store()
    output_bucket, output_key = parse_s3_uri(args.output_prefix)
    raw_bucket, _raw_key = parse_s3_uri(DEFAULT_CONFIG.raw_s3_prefix)
    store.require_versioning(output_bucket)
    if raw_bucket != output_bucket:
        store.require_versioning(raw_bucket)
    selected_ids = {candidate.sample_id for candidate in selected}
    for item in store.list_current(args.output_prefix):
        key = str(item["Key"])
        if not key.startswith(output_key):
            raise AssertionError("batch prefix listing escaped the requested output")
        relative = key[len(output_key) :]
        parts = relative.split("/")
        if len(parts) != 2 or parts[0] not in selected_ids or parts[1] not in FOUR_FILES:
            raise SystemExit(f"unexpected current object in exact output prefix: {key}")
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    lock = threading.Lock()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _process_sequence,
                candidates,
                output_prefix=args.output_prefix,
                work_root=args.work_root,
                commit=commit,
                resume=args.resume,
                store=store,
            ): key
            for key, candidates in grouped.items()
        }
        for completed, future in enumerate(as_completed(futures), 1):
            split, video_id = futures[future]
            try:
                sequence_results = future.result()
                with lock:
                    results.extend(sequence_results)
            except Exception as error:  # noqa: BLE001 -- batch records all failures.
                failures.append(
                    {
                        "split": split,
                        "video_id": video_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            if completed % 10 == 0 or completed == len(futures):
                ordered_results = sorted(results, key=lambda row: row["candidate_index"])
                _write_json_atomic(
                    args.audit_output,
                    {
                        "schema": "task254-s3-batch-checkpoint/1",
                        "scope": args.scope,
                        "pipeline_commit": commit,
                        "source_inventory_digest": inventory["inventory_digest"],
                        "output_prefix": args.output_prefix,
                        "expected_sample_count": len(selected),
                        "completed_sample_count": len(results),
                        "failure_count": len(failures),
                        "results": ordered_results,
                        "failures": failures,
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "completed_sequences": completed,
                            "total_sequences": len(futures),
                            "completed_samples": len(results),
                            "expected_samples": len(selected),
                            "failures": len(failures),
                            "elapsed_s": round(time.monotonic() - started, 1),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    ordered_results = sorted(results, key=lambda row: row["candidate_index"])
    final_audit = {
        "schema": "task254-s3-batch-audit/1",
        "scope": args.scope,
        "pipeline_version": DEFAULT_CONFIG.pipeline_version,
        "pipeline_commit": commit,
        "source_inventory_digest": inventory["inventory_digest"],
        "output_prefix": args.output_prefix,
        "expected_sample_count": len(selected),
        "completed_sample_count": len(results),
        "payload_object_count": sum(len(row["objects"]) for row in results),
        "payload_bytes": sum(
            int(identity["bytes"])
            for row in results
            for identity in row["objects"].values()
        ),
        "failure_count": len(failures),
        "complete_get_readback_verified": not failures and len(results) == len(selected),
        "resume_requested": args.resume,
        "distribution": _distribution(ordered_results) if ordered_results else {},
        "results": ordered_results,
        "failures": failures,
    }
    _write_json_atomic(args.audit_output, final_audit)
    print(
        json.dumps(
            {
                "event": "complete",
                "samples": len(results),
                "objects": final_audit["payload_object_count"],
                "failures": len(failures),
                "audit_output": str(args.audit_output),
            },
            sort_keys=True,
        )
    )
    return 1 if failures or len(results) != len(selected) else 0


if __name__ == "__main__":
    raise SystemExit(main())
