#!/usr/bin/env python3
"""Audit every immutable LSVQ archive and resolve selected source members."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import (  # noqa: E402
    build_candidates,
    candidates_by_index,
    canonical_sha256,
    sha256_file,
)
from src.pipeline.config import MIRROR_REVISION, RAW_PREFIX  # noqa: E402


def aws_json(arguments: list[str]) -> Any:
    result = subprocess.run(
        ["aws", *arguments, "--output", "json", "--no-cli-pager"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def safe_member_name(value: str) -> str:
    normalized = value.removeprefix("./")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 2:
        raise ValueError(f"unsafe or noncanonical archive member: {value!r}")
    if not normalized.endswith(".mp4"):
        raise ValueError(f"unexpected regular archive member: {value!r}")
    return normalized


def object_tags(key: str, version_id: str) -> dict[str, str]:
    payload = aws_json(
        [
            "s3api",
            "get-object-tagging",
            "--bucket",
            "__OMNI_TV2V_BUCKET__",
            "--key",
            key,
            "--version-id",
            version_id,
        ]
    )
    return {item["Key"]: item["Value"] for item in payload["TagSet"]}


def download_exact(key: str, version_id: str, destination: Path) -> None:
    subprocess.run(
        [
            "aws",
            "s3api",
            "get-object",
            "--bucket",
            "__OMNI_TV2V_BUCKET__",
            "--key",
            key,
            "--version-id",
            version_id,
            str(destination),
            "--no-cli-pager",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-inventory", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output-census", type=Path, required=True)
    parser.add_argument("--output-source-inventory", type=Path, required=True)
    parser.add_argument("--extract-root", type=Path, required=True)
    parser.add_argument("--extract-index", type=int, action="append", default=[])
    args = parser.parse_args()
    candidates, candidate_inventory = build_candidates(args.labels_root)
    if not args.extract_index or len(args.extract_index) != len(set(args.extract_index)):
        raise ValueError("extract indices must be non-empty and unique")
    selected = {}
    indexed_candidates = candidates_by_index(candidates)
    for index in args.extract_index:
        candidate = indexed_candidates.get(index)
        if candidate is None:
            raise ValueError(f"extract index is not eligible: {index}")
        selected[candidate.member_name] = candidate
    upstream = json.loads(args.hf_inventory.read_text(encoding="utf-8"))
    archive_items = sorted(
        (item for item in upstream if str(item.get("path", "")).endswith(".tar.gz")),
        key=lambda item: item["path"],
    )
    if len(archive_items) != 51:
        raise ValueError("pinned mirror must contain exactly 51 archives")
    args.work_root.mkdir(parents=True, exist_ok=True)
    args.extract_root.mkdir(parents=True, exist_ok=True)
    all_members: set[str] = set()
    duplicate_members: set[str] = set()
    archive_records: list[dict[str, Any]] = []
    selected_records: dict[str, dict[str, Any]] = {}
    for number, item in enumerate(archive_items, start=1):
        archive_name = str(item["path"])
        expected_size = int(item["size"])
        expected_sha = str((item.get("lfs") or {}).get("oid") or "")
        if len(expected_sha) != 64:
            raise ValueError(f"archive lacks pinned LFS SHA-256: {archive_name}")
        key = (
            f"{RAW_PREFIX.removeprefix('s3://__OMNI_TV2V_BUCKET__/')}/mirror/"
            f"{MIRROR_REVISION}/{archive_name}"
        )
        head = aws_json(
            ["s3api", "head-object", "--bucket", "__OMNI_TV2V_BUCKET__", "--key", key]
        )
        version_id = str(head.get("VersionId") or "")
        if (
            int(head["ContentLength"]) != expected_size
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("Metadata", {}).get("sha256") != expected_sha
            or not version_id
            or object_tags(key, version_id)
            != {"Owner": "task-owner", "Stage": "Raw", "Task": "Task_398"}
        ):
            raise ValueError(f"immutable archive identity mismatch: {archive_name}")
        local_archive = args.work_root / archive_name
        download_exact(key, version_id, local_archive)
        if local_archive.stat().st_size != expected_size or sha256_file(local_archive) != expected_sha:
            raise ValueError(f"exact archive readback mismatch: {archive_name}")
        archive_member_count = 0
        with tarfile.open(local_archive, mode="r:gz") as handle:
            for member in handle:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"archive contains a link/device: {member.name!r}")
                name = safe_member_name(member.name)
                if not name.startswith(f"{archive_name.removesuffix('.tar.gz')}/"):
                    raise ValueError(f"member is stored under the wrong batch: {name}")
                if name in all_members:
                    duplicate_members.add(name)
                all_members.add(name)
                archive_member_count += 1
                candidate = selected.get(name)
                if candidate is not None:
                    extracted = args.extract_root / name
                    extracted.parent.mkdir(parents=True, exist_ok=True)
                    if extracted.exists():
                        raise ValueError(f"selected extraction collision: {extracted}")
                    source = handle.extractfile(member)
                    if source is None:
                        raise ValueError(f"cannot extract selected member: {name}")
                    digest = hashlib.sha256()
                    size = 0
                    with extracted.open("wb") as destination:
                        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                            destination.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
                    if size != member.size:
                        raise ValueError(f"selected member size drift: {name}")
                    selected_records[candidate.source_name] = {
                        "source_name": candidate.source_name,
                        "archive_uri": f"s3://__OMNI_TV2V_BUCKET__/{key}",
                        "archive_version_id": version_id,
                        "archive_sha256": expected_sha,
                        "member_name": name,
                        "member_sha256": digest.hexdigest(),
                        "member_size_bytes": size,
                        "server_side_encryption": "AES256",
                        "owner_tag": "task-owner",
                    }
        local_archive.unlink()
        archive_records.append(
            {
                "name": archive_name,
                "uri": f"s3://__OMNI_TV2V_BUCKET__/{key}",
                "version_id": version_id,
                "etag": str(head["ETag"]).strip('"'),
                "size_bytes": expected_size,
                "sha256": expected_sha,
                "member_count": archive_member_count,
                "exact_version_readback": "PASS",
            }
        )
        print(
            json.dumps(
                {
                    "archive": archive_name,
                    "archive_number": number,
                    "members": archive_member_count,
                }
            ),
            flush=True,
        )
    expected_members = {candidate.member_name for candidate in candidates}
    excluded_members = {
        f"{item['source_name']}.mp4"
        for item in candidate_inventory["excluded_candidates"]
    }
    annotated_members = expected_members | excluded_members
    missing = sorted(annotated_members - all_members)
    extra = sorted(all_members - annotated_members)
    if missing or duplicate_members:
        raise ValueError(
            f"source census failed: {len(missing)} missing, "
            f"{len(duplicate_members)} duplicates"
        )
    if set(selected_records) != {item.source_name for item in selected.values()}:
        raise ValueError("not every selected source was extracted")
    annotation_records = []
    annotation_prefix = (
        f"{RAW_PREFIX.removeprefix('s3://__OMNI_TV2V_BUCKET__/')}/annotations/v0.1"
    )
    for name in ("labels_train_test.csv", "labels_test_1080p.csv"):
        key = f"{annotation_prefix}/{name}"
        head = aws_json(
            ["s3api", "head-object", "--bucket", "__OMNI_TV2V_BUCKET__", "--key", key]
        )
        version_id = str(head.get("VersionId") or "")
        digest = sha256_file(args.labels_root / name)
        if (
            head.get("Metadata", {}).get("sha256") != digest
            or head.get("ServerSideEncryption") != "AES256"
            or object_tags(key, version_id)
            != {"Owner": "task-owner", "Stage": "Raw", "Task": "Task_398"}
        ):
            raise ValueError(f"annotation S3 identity mismatch: {name}")
        annotation_records.append(
            {
                "name": name,
                "uri": f"s3://__OMNI_TV2V_BUCKET__/{key}",
                "version_id": version_id,
                "etag": str(head["ETag"]).strip('"'),
                "size_bytes": int(head["ContentLength"]),
                "sha256": digest,
                "server_side_encryption": "AES256",
                "owner_tag": "task-owner",
            }
        )
    census: dict[str, Any] = {
        "schema_version": "task-398-source-census/3",
        "task": {
            "id": "Task_398",
            "name": "perceptual_video_quality_score_visualization",
        },
        "mirror_revision": MIRROR_REVISION,
        "candidate_inventory_sha256": candidate_inventory[
            "candidate_inventory_sha256"
        ],
        "annotation_row_count": candidate_inventory["annotation_row_count"],
        "candidate_count": len(candidates),
        "excluded_annotated_member_count": len(excluded_members),
        "excluded_annotated_members": sorted(excluded_members),
        "eligibility_policy": candidate_inventory["eligibility_policy"],
        "archive_count": len(archive_records),
        "archive_bytes": sum(item["size_bytes"] for item in archive_records),
        "regular_mp4_member_count": len(all_members),
        "eligible_member_count": len(expected_members),
        "extra_unannotated_members": extra,
        "missing_annotated_members": missing,
        "duplicate_members": sorted(duplicate_members),
        "archives": archive_records,
    }
    census["source_census_sha256"] = canonical_sha256(census)
    source_inventory: dict[str, Any] = {
        "schema_version": "task-398-source-inventory/1",
        "task": census["task"],
        "source_census_sha256": census["source_census_sha256"],
        "annotations": annotation_records,
        "sources": [selected_records[name] for name in sorted(selected_records)],
    }
    source_inventory["source_inventory_sha256"] = canonical_sha256(source_inventory)
    args.output_census.parent.mkdir(parents=True, exist_ok=True)
    args.output_source_inventory.parent.mkdir(parents=True, exist_ok=True)
    args.output_census.write_text(
        json.dumps(census, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.output_source_inventory.write_text(
        json.dumps(source_inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "candidate_count": len(candidates),
                "regular_mp4_member_count": len(all_members),
                "extra_unannotated_member_count": len(extra),
                "source_census_sha256": census["source_census_sha256"],
                "source_inventory_sha256": source_inventory[
                    "source_inventory_sha256"
                ],
                "selected_count": len(selected_records),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
