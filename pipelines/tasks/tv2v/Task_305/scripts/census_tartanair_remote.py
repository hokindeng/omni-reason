#!/usr/bin/env python3
"""Census every official TartanAir V2 lcam_front archive without full downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.source import TARTANAIR_MANIFEST_SHA256, canonical_json
from src.pipeline.tartanair_remote import (
    CENSUS_SCHEMA,
    ManifestArchive,
    census_remote_archive,
    parse_pinned_lcam_front_manifest,
)

AGGREGATE_SCHEMA = "task305-tartanair-remote-census-aggregate/1"


def outside_repository(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    repository = PIPELINE_ROOT.parents[2].resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError(f"{label} must stay outside the Git repository")
    return resolved


def record_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def write_new_or_same(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing to write through a symlink: {path}")
    try:
        with path.open("xb") as handle:
            handle.write(payload)
        return "created"
    except FileExistsError:
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different evidence: {path}")
        return "verified-existing"


def record_path(output_root: Path, archive: ManifestArchive) -> Path:
    return output_root.joinpath(*Path(archive.official_path + ".census.json").parts)


def validate_existing(path: Path, archive: ManifestArchive) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"existing census is not a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    manifest = value.get("official_manifest", {})
    if (
        value.get("schema_version") != CENSUS_SCHEMA
        or value.get("task_id") != "Task_305"
        or value.get("status") != "census-pass"
        or manifest.get("sha256") != TARTANAIR_MANIFEST_SHA256
        or manifest.get("line_number") != archive.line_number
        or manifest.get("row") != archive.row
        or manifest.get("official_path") != archive.official_path
        or manifest.get("declared_bytes") != archive.declared_bytes
        or value.get("http_object", {}).get("bytes") != archive.declared_bytes
        or value.get("eligible_count", 0) + value.get("excluded_count", 0)
        != value.get("trajectory_count")
        or not isinstance(value.get("trajectories"), list)
        or len(value["trajectories"]) != value.get("trajectory_count")
        or record_bytes(value) != path.read_bytes()
    ):
        raise ValueError(f"existing census failed exact validation: {path}")
    return value


def process_archive(
    archive: ManifestArchive, output_root: Path
) -> tuple[dict[str, Any], str, Path]:
    destination = record_path(output_root, archive)
    if destination.exists() or destination.is_symlink():
        return validate_existing(destination, archive), "verified-existing", destination
    value = census_remote_archive(archive)
    disposition = write_new_or_same(destination, record_bytes(value))
    return validate_existing(destination, archive), disposition, destination


def aggregate_record(
    archives: tuple[ManifestArchive, ...],
    output_root: Path,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    eligible = 0
    excluded = 0
    compressed_bytes = 0
    uncompressed_bytes = 0
    max_members = 0
    max_uncompressed = 0
    range_bytes = 0
    for archive in archives:
        path = record_path(output_root, archive)
        value = validate_existing(path, archive)
        payload = path.read_bytes()
        records.append(
            {
                "official_path": archive.official_path,
                "record_relative_path": path.relative_to(output_root).as_posix(),
                "record_bytes": len(payload),
                "record_sha256": hashlib.sha256(payload).hexdigest(),
                "eligible_count": value["eligible_count"],
                "excluded_count": value["excluded_count"],
            }
        )
        eligible += value["eligible_count"]
        excluded += value["excluded_count"]
        compressed_bytes += archive.declared_bytes
        uncompressed_bytes += value["zip"]["uncompressed_bytes"]
        max_members = max(max_members, value["zip"]["member_count"])
        max_uncompressed = max(max_uncompressed, value["zip"]["uncompressed_bytes"])
        range_bytes += value["range_read"]["bytes_downloaded"]
    draft = {
        "schema_version": AGGREGATE_SCHEMA,
        "task_id": "Task_305",
        "source_family": "tartanair-v2",
        "manifest_sha256": TARTANAIR_MANIFEST_SHA256,
        "archive_count": len(records),
        "trajectory_count": eligible + excluded,
        "eligible_count": eligible,
        "excluded_count": excluded,
        "declared_compressed_bytes": compressed_bytes,
        "observed_uncompressed_bytes": uncompressed_bytes,
        "maximum_archive_member_count": max_members,
        "maximum_archive_uncompressed_bytes": max_uncompressed,
        "range_bytes_downloaded": range_bytes,
        "records": records,
        "aggregate_sha256": "",
        "status": "complete",
    }
    digest_value = dict(draft)
    digest_value["aggregate_sha256"] = ""
    draft["aggregate_sha256"] = hashlib.sha256(
        canonical_json(digest_value).encode("utf-8")
    ).hexdigest()
    return draft


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--archive-start", type=int, default=0)
    parser.add_argument("--archive-stop", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--official-path", action="append", default=[])
    parser.add_argument("--aggregate-output", type=Path)
    args = parser.parse_args()

    output_root = outside_repository(args.output_root, label="output_root")
    all_archives = parse_pinned_lcam_front_manifest(args.manifest)
    if args.official_path:
        if args.archive_start != 0 or args.archive_stop is not None:
            raise ValueError("--official-path cannot be combined with archive ranges")
        requested = set(args.official_path)
        selected = tuple(a for a in all_archives if a.official_path in requested)
        if len(selected) != len(requested):
            missing = sorted(requested - {a.official_path for a in selected})
            raise ValueError(f"official paths are absent from the pinned manifest: {missing}")
    else:
        stop = len(all_archives) if args.archive_stop is None else args.archive_stop
        if args.archive_start < 0 or stop > len(all_archives) or args.archive_start >= stop:
            raise ValueError("archive range must be a non-empty subset of [0, 148)")
        selected = all_archives[args.archive_start:stop]
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be in [1, 8]")

    summaries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_archive, archive, output_root): archive
            for archive in selected
        }
        for future in as_completed(futures):
            archive = futures[future]
            try:
                value, disposition, path = future.result()
                summaries.append(
                    {
                        "official_path": archive.official_path,
                        "disposition": disposition,
                        "record": str(path),
                        "eligible_count": value["eligible_count"],
                        "excluded_count": value["excluded_count"],
                    }
                )
                print(json.dumps(summaries[-1], sort_keys=True), flush=True)
            except Exception as error:
                failure = {
                    "official_path": archive.official_path,
                    "error": f"{type(error).__name__}: {error}",
                }
                errors.append(failure)
                print(json.dumps(failure, sort_keys=True), file=sys.stderr, flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} archive censuses failed; rerun is resumable")

    aggregate_disposition = None
    if args.aggregate_output is not None:
        if tuple(selected) != all_archives:
            raise ValueError("aggregate output requires the complete 148-archive selection")
        aggregate_path = outside_repository(args.aggregate_output, label="aggregate_output")
        aggregate_disposition = write_new_or_same(
            aggregate_path, record_bytes(aggregate_record(all_archives, output_root))
        )
    result = {
        "status": "ok",
        "selected_archive_count": len(selected),
        "created_count": sum(row["disposition"] == "created" for row in summaries),
        "verified_existing_count": sum(
            row["disposition"] == "verified-existing" for row in summaries
        ),
        "aggregate_disposition": aggregate_disposition,
        "external_service_mutations": False,
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
