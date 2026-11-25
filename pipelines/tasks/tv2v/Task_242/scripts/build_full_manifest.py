#!/usr/bin/env python3
"""Build all Task 242 VIL shards with resume, then freeze one canonical manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import CATALOG_SHA256, WINDOWS
from src.pipeline.source import (
    build_clean_manifest,
    catalog_candidates,
    load_manifest,
    sha256_file,
)

AUDIT_SCHEMA = "task242-vil-shard-audit/1"
FULL_AUDIT_SCHEMA = "task242-vil-full-manifest-audit/1"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _shard_stem(index: int, file_name: str) -> str:
    return f"{index:02d}-{Path(file_name).stem}"


def _validate_shard(
    manifest_path: Path,
    audit_path: Path,
    *,
    file_name: str,
    expected_events: int,
) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        audit.get("schema_version") != AUDIT_SCHEMA
        or audit.get("catalog_sha256") != CATALOG_SHA256
        or audit.get("file_name") != file_name
        or audit.get("scanned_events") != expected_events
        or audit.get("candidate_windows") != expected_events * len(WINDOWS)
        or audit.get("manifest_sha256") != sha256_file(manifest_path)
    ):
        raise ValueError(f"invalid resumable shard audit: {audit_path}")
    rejected = sum(audit.get("frame_rejection_counts", {}).values())
    if audit.get("accepted_windows", -1) + rejected != audit["candidate_windows"]:
        raise ValueError(f"shard accounting mismatch: {audit_path}")
    rows = load_manifest(manifest_path)
    if len(rows) != audit.get("accepted_windows"):
        raise ValueError(f"shard row-count mismatch: {manifest_path}")
    if any(row["file_name"] != file_name for row in rows):
        raise ValueError(f"cross-file row in shard: {manifest_path}")
    return audit


def _build_shard(
    catalog: Path,
    shard_dir: Path,
    index: int,
    file_name: str,
    expected_events: int,
    data_root: Path | None,
) -> dict[str, Any]:
    stem = _shard_stem(index, file_name)
    manifest_path = shard_dir / f"{stem}.jsonl"
    audit_path = shard_dir / f"{stem}.audit.json"
    if manifest_path.is_file() and audit_path.is_file():
        audit = _validate_shard(
            manifest_path,
            audit_path,
            file_name=file_name,
            expected_events=expected_events,
        )
        audit["resume_status"] = "validated-skip"
    elif manifest_path.exists() or audit_path.exists():
        raise ValueError(f"partial shard state requires inspection: {stem}")
    else:
        result = build_clean_manifest(
            catalog,
            manifest_path,
            data_root=data_root,
            file_names={file_name},
        )
        audit = {
            "schema_version": AUDIT_SCHEMA,
            "catalog_sha256": CATALOG_SHA256,
            "file_name": file_name,
            **{key: value for key, value in result.items() if key != "catalog_audit"},
        }
        _write_json_atomic(audit_path, audit)
        audit["resume_status"] = "written"
    return audit


def build_full(
    catalog: Path,
    shard_dir: Path,
    output: Path,
    audit_output: Path,
    *,
    data_root: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    events, catalog_audit = catalog_candidates(catalog)
    files = sorted({event["file_name"] for event in events})
    events_per_file = Counter(event["file_name"] for event in events)
    shard_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (catalog, shard_dir, index, file_name, events_per_file[file_name], data_root)
        for index, file_name in enumerate(files)
    ]
    audits_by_file: dict[str, dict[str, Any]] = {}
    if workers == 1:
        completed = ((_build_shard(*job), job[3]) for job in jobs)
        for completed_count, (audit, file_name) in enumerate(completed, start=1):
            audits_by_file[file_name] = audit
            print(
                json.dumps(
                    {
                        "completed_shards": completed_count,
                        "total_shards": len(files),
                        "file_name": file_name,
                        "status": audit["resume_status"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            futures = {executor.submit(_build_shard, *job): job[3] for job in jobs}
            for completed_count, future in enumerate(as_completed(futures), start=1):
                file_name = futures[future]
                audit = future.result()
                audits_by_file[file_name] = audit
                print(
                    json.dumps(
                        {
                            "completed_shards": completed_count,
                            "total_shards": len(files),
                            "file_name": file_name,
                            "status": audit["resume_status"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    shard_audits = [audits_by_file[file_name] for file_name in files]
    shard_manifests = [
        shard_dir / f"{_shard_stem(index, file_name)}.jsonl"
        for index, file_name in enumerate(files)
    ]

    merged: list[dict[str, Any]] = []
    for manifest_path in shard_manifests:
        for row in load_manifest(manifest_path):
            merged.append({key: value for key, value in row.items() if key != "ordinal"})
    merged.sort(
        key=lambda row: (
            row["time_utc"],
            row["event_id"].encode("utf-8"),
            row["window_index"],
        )
    )
    temporary = output.with_name(f".{output.name}.tmp")
    output.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8") as handle:
        for ordinal, row in enumerate(merged):
            handle.write(json.dumps({"ordinal": ordinal, **row}, sort_keys=True) + "\n")
    os.replace(temporary, output)
    load_manifest(output)

    rejection_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter(row["split"] for row in merged)
    for audit in shard_audits:
        rejection_counts.update(audit["frame_rejection_counts"])
    candidate_windows = len(events) * len(WINDOWS)
    if len(merged) + sum(rejection_counts.values()) != candidate_windows:
        raise ValueError("full manifest accepted/rejected accounting mismatch")
    if len(merged) != sum(audit["accepted_windows"] for audit in shard_audits):
        raise ValueError("full manifest/shard accepted count mismatch")
    full_audit = {
        "schema_version": FULL_AUDIT_SCHEMA,
        "catalog_sha256": CATALOG_SHA256,
        "catalog_audit": catalog_audit,
        "source_file_count": len(files),
        "source_file_names": files,
        "scanned_events": len(events),
        "candidate_windows": candidate_windows,
        "accepted_events": len({row["event_id"] for row in merged}),
        "accepted_windows": len(merged),
        "accepted_split_counts": dict(sorted(split_counts.items())),
        "frame_rejection_counts": dict(sorted(rejection_counts.items())),
        "manifest": str(output),
        "manifest_bytes": output.stat().st_size,
        "manifest_sha256": sha256_file(output),
        "shard_audit_fingerprint": hashlib.sha256(
            _canonical_json(
                [
                    {
                        key: value
                        for key, value in audit.items()
                        if key not in {"manifest", "resume_status"}
                    }
                    for audit in shard_audits
                ]
            ).encode("utf-8")
        ).hexdigest(),
    }
    _write_json_atomic(audit_output, full_audit)
    return full_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(
        json.dumps(
            build_full(
                args.catalog,
                args.shard_dir,
                args.output,
                args.audit_output,
                data_root=args.data_root,
                workers=args.workers,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
