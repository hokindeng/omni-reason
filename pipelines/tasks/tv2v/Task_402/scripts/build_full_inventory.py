#!/usr/bin/env python3
"""Build the complete eligible CoinVE census without retaining publisher archives.

The builder is intended for the standard Task_402 EC2 worker. It pins the
publisher revision, verifies the complete official video-archive catalog,
downloads one uncompressed TAR at a time, binds every regular member by exact
archive/member offset and SHA-256, fully decodes each native video, and records
one eligibility decision for every official metadata row. Only strict pairs
with at least 81 native frames are uploaded to the versioned create-only Raw
slice. No editing model is run and no media is repaired, padded, or transcoded.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DATASET,
    EXPECTED_ARCHIVE_CATALOG_SHA256,
    EXPECTED_METADATA_ROWS,
    EXPECTED_METADATA_SHA256,
    FULL_RAW_SLICE,
    OWNER_TAG_VALUE,
    SOURCE_LICENSE,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.inventory import (  # noqa: E402
    _validate_catalog,
    canonical_digest,
    load_inventory,
)
from src.pipeline.s3_source import make_s3_client, sha256_file  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    probe_video,
    validate_pair,
    video_facts_from_record,
    video_facts_record,
)


REPO_BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{SOURCE_REVISION}"
TREE_URL = (
    f"https://huggingface.co/api/datasets/{DATASET}/tree/{SOURCE_REVISION}"
    "?recursive=true&limit=1000"
)
METADATA_PATH = "metadata_coinve200k.jsonl"
METADATA_BYTES = 181_369_238
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_BASE = (
    "raw/taxonomy/"
    "Task_402_compositional_multi_instruction_video_editing_data-pipeline/"
    f"coinve-200k/{SOURCE_REVISION}/"
)
ROW_FIELDS = {
    "source_video_path",
    "edited_video_path",
    "instruction",
    "instruction_operation",
    "instruction_object",
    "instruction_mask_video_paths",
    "combined_mask_video_path",
}
PAIR_FIELDS = (
    "width",
    "height",
    "avg_frame_rate",
    "num_frames",
    "stream_duration",
    "format_duration",
    "timeline_sha256",
)


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def download_resumable(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "8",
            "--retry-all-errors",
            "--continue-at",
            "-",
            "--output",
            str(destination),
            url,
        ]
    )


def verify_metadata(path: Path) -> None:
    if path.stat().st_size != METADATA_BYTES:
        raise ValueError("CoinVE metadata byte count differs from the pinned object")
    if sha256_file(path) != EXPECTED_METADATA_SHA256:
        raise ValueError("CoinVE metadata SHA-256 differs from the pinned object")


def load_catalog(path: Path, *, live_check: bool) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    _validate_catalog(value)
    if live_check:
        with urllib.request.urlopen(TREE_URL, timeout=120) as response:
            tree = json.load(response)
        observed = []
        for item in tree:
            archive_path = item.get("path", "")
            if re.fullmatch(
                r"(?:src_videos/src_video|tgt_videos/tgt_video)_[0-9]{3}\.tar",
                archive_path,
            ) is None:
                continue
            observed.append(
                {
                    "role": "input" if archive_path.startswith("src_videos/") else "target",
                    "path": archive_path,
                    "bytes": int(item["size"]),
                    "lfs_sha256": item["lfs"]["oid"],
                    "xet_hash": item["xetHash"],
                }
            )
        unsigned = {
            "schema_version": "task402-coinve-archive-catalog/1",
            "dataset": DATASET,
            "revision": SOURCE_REVISION,
            "archives": observed,
            "archive_count": len(observed),
            "total_bytes": sum(int(item["bytes"]) for item in observed),
        }
        if canonical_digest(unsigned) != EXPECTED_ARCHIVE_CATALOG_SHA256:
            raise ValueError("live publisher archive catalog differs from the frozen catalog")
        frozen_unsigned = dict(value)
        frozen_unsigned.pop("catalog_sha256")
        if unsigned != frozen_unsigned:
            raise ValueError("live publisher archive rows differ from the frozen catalog")
    return value


def archive_path(logical_path: str) -> str:
    logical = PurePosixPath(logical_path)
    return f"{logical.parent}.tar"


def validate_row(line_number: int, raw: bytes, catalog_by_path: dict[str, dict]) -> dict:
    body = raw.rstrip(b"\r\n")
    row = json.loads(body)
    if set(row) != ROW_FIELDS:
        raise ValueError(f"metadata schema differs at line {line_number}")
    instructions = row["instruction"]
    if (
        not isinstance(instructions, list)
        or not 2 <= len(instructions) <= 5
        or any(
            not isinstance(item, str)
            or not item
            or item != item.strip()
            or "\n" in item
            or "\r" in item
            for item in instructions
        )
        or len(row["instruction_operation"]) != len(instructions)
        or len(row["instruction_object"]) != len(instructions)
        or len(row["instruction_mask_video_paths"]) != len(instructions)
    ):
        raise ValueError(f"instruction contract differs at line {line_number}")
    source = row["source_video_path"]
    target = row["edited_video_path"]
    source_archive = catalog_by_path.get(archive_path(source))
    target_archive = catalog_by_path.get(archive_path(target))
    if source_archive is None or source_archive["role"] != "input":
        raise ValueError(f"source archive differs at line {line_number}")
    if target_archive is None or target_archive["role"] != "target":
        raise ValueError(f"target archive differs at line {line_number}")
    if re.fullmatch(
        re.escape(PurePosixPath(source).stem) + r"_[0-9a-f]{8}\.mp4",
        PurePosixPath(target).name,
    ) is None:
        raise ValueError(f"publisher target naming relation differs at line {line_number}")
    return {
        "candidate_index": line_number - 1,
        "metadata_line_number": line_number,
        "metadata_line_sha256": hashlib.sha256(body).hexdigest(),
        **row,
    }


def load_rows(metadata_path: Path, catalog: dict[str, object]):
    catalog_by_path = {item["path"]: item for item in catalog["archives"]}
    rows: list[dict] = []
    inputs: dict[str, dict[str, str]] = defaultdict(dict)
    targets: dict[str, dict[str, dict]] = defaultdict(dict)
    observed_targets: set[str] = set()
    with metadata_path.open("rb") as source:
        for line_number, raw in enumerate(source, 1):
            row = validate_row(line_number, raw, catalog_by_path)
            target = row["edited_video_path"]
            if target in observed_targets:
                raise ValueError(f"duplicate publisher target at line {line_number}")
            observed_targets.add(target)
            source_path = row["source_video_path"]
            inputs[archive_path(source_path)][PurePosixPath(source_path).name] = source_path
            targets[archive_path(target)][PurePosixPath(target).name] = row
            rows.append(row)
    if len(rows) != EXPECTED_METADATA_ROWS:
        raise ValueError("CoinVE metadata row count differs")
    return rows, inputs, targets


def open_state(path: Path, *, builder_commit: str, catalog_sha256: str) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS members (
          logical_path TEXT PRIMARY KEY,
          role TEXT NOT NULL,
          status TEXT NOT NULL,
          reason TEXT,
          member_json TEXT NOT NULL,
          media_json TEXT,
          raw_json TEXT
        );
        CREATE TABLE IF NOT EXISTS row_results (
          candidate_index INTEGER PRIMARY KEY,
          status TEXT NOT NULL,
          reason TEXT,
          target_member_json TEXT NOT NULL,
          target_media_json TEXT,
          target_raw_json TEXT,
          sample_json TEXT
        );
        CREATE TABLE IF NOT EXISTS archives (
          path TEXT PRIMARY KEY,
          lfs_sha256 TEXT NOT NULL,
          completed INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS run_identity (
          name TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
        """
    )
    expected = {
        "builder_commit": builder_commit,
        "catalog_sha256": catalog_sha256,
        "source_revision": SOURCE_REVISION,
    }
    for name, value in expected.items():
        observed = connection.execute(
            "SELECT value FROM run_identity WHERE name=?", (name,)
        ).fetchone()
        if observed is not None and observed[0] != value:
            raise ValueError(f"Task 402 Full builder state identity differs: {name}")
        connection.execute(
            "INSERT OR IGNORE INTO run_identity VALUES (?,?)", (name, value)
        )
    connection.commit()
    return connection


def raw_binding(client, path: Path, key: str) -> dict[str, object]:
    from botocore.exceptions import ClientError

    expected_sha = sha256_file(path)
    try:
        with path.open("rb") as source:
            response = client.put_object(
                Bucket=RAW_BUCKET,
                Key=key,
                Body=source,
                IfNoneMatch="*",
                ServerSideEncryption="AES256",
                Metadata={"sha256": expected_sha},
                Tagging=f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}",
            )
        version_id = response.get("VersionId")
        etag = str(response.get("ETag", "")).strip('"')
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
            raise
        head = client.head_object(Bucket=RAW_BUCKET, Key=key)
        version_id = head.get("VersionId")
        etag = str(head.get("ETag", "")).strip('"')
    if not version_id:
        raise ValueError(f"Raw object has no VersionId: s3://{RAW_BUCKET}/{key}")
    request = {"Bucket": RAW_BUCKET, "Key": key, "VersionId": version_id}
    head = client.head_object(**request)
    tags = client.get_object_tagging(**request)
    tag_map = {item["Key"]: item["Value"] for item in tags["TagSet"]}
    if (
        int(head["ContentLength"]) != path.stat().st_size
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != expected_sha
        or tag_map.get("Owner") != OWNER_TAG_VALUE
        or tag_map.get("Task") != TASK_ID
    ):
        raise ValueError(f"Raw object identity differs: s3://{RAW_BUCKET}/{key}")
    return {
        "uri": f"s3://{RAW_BUCKET}/{key}?versionId={version_id}",
        "bucket": RAW_BUCKET,
        "key": key,
        "version_id": version_id,
        "etag": etag,
        "size": path.stat().st_size,
        "sha256": expected_sha,
        "encryption": "AES256",
        "owner_tag": OWNER_TAG_VALUE,
    }


def classify_probe(role: str, path: Path):
    try:
        return "eligible", None, video_facts_record(probe_video(path))
    except subprocess.CalledProcessError:
        return "rejected", f"{role}_decode_failed", None
    except (KeyError, ValueError, ZeroDivisionError) as error:
        message = str(error)
        reason = f"{role}_native_contract_failed"
        frames = re.search(r"num_frames=([0-9]+)", message)
        if frames is not None and int(frames.group(1)) < 81:
            reason = f"{role}_native_frames_lt_81"
        return "rejected", reason, None


def pair_reason(input_media: dict, target_media: dict) -> str | None:
    input_facts = video_facts_from_record(input_media)
    target_facts = video_facts_from_record(target_media)
    if input_facts.sha256 == target_facts.sha256:
        return "pair_byte_identical"
    for field in PAIR_FIELDS:
        if getattr(input_facts, field) != getattr(target_facts, field):
            return f"pair_{field}_mismatch"
    validate_pair(input_facts, target_facts)
    return None


def member_receipt(archive: dict, info: tarfile.TarInfo, member_index: int, sha256: str):
    header_offset = info.offset_data - 512
    return {
        "archive_path": archive["path"],
        "archive_bytes": archive["bytes"],
        "archive_lfs_sha256": archive["lfs_sha256"],
        "archive_xet_hash": archive["xet_hash"],
        "member_id": (
            f"{archive['path']}#{member_index}:{info.name}@{info.offset_data}+{info.size}"
        ),
        "member_index": member_index,
        "member_path": info.name,
        "header_offset": header_offset,
        "data_offset": info.offset_data,
        "size": info.size,
        "sha256": sha256,
    }


def extract_member(source: tarfile.TarFile, info: tarfile.TarInfo, destination: Path) -> str:
    member = source.extractfile(info)
    if member is None:
        raise ValueError(f"could not extract regular member {info.name}")
    digest = hashlib.sha256()
    with destination.open("xb") as output:
        while chunk := member.read(8 * 1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def process_input(client, logical_path: str, path: Path, receipt: dict):
    status, reason, media = classify_probe("input", path)
    raw = None
    if status == "eligible":
        key = f"{RAW_BASE}{FULL_RAW_SLICE}/{logical_path}"
        raw = raw_binding(client, path, key)
    return {
        "logical_path": logical_path,
        "role": "input",
        "status": status,
        "reason": reason,
        "member": receipt,
        "media": media,
        "raw": raw,
    }


def accepted_sample(row: dict, input_result: dict, target_result: dict) -> dict:
    instructions = row["instruction"]
    return {
        **row,
        "instruction_count": len(instructions),
        "prompt_sha256": hashlib.sha256("\n".join(instructions).encode("utf-8")).hexdigest(),
        "input": {
            "logical_path": row["source_video_path"],
            "member": input_result["member"],
            "media": input_result["media"],
            "raw_s3": input_result["raw"],
        },
        "target": {
            "logical_path": row["edited_video_path"],
            "member": target_result["member"],
            "media": target_result["media"],
            "raw_s3": target_result["raw"],
        },
        "pair_validation": {
            "same_metadata_row": True,
            "publisher_target_not_generated": True,
            "native_full_media_copied": True,
            "native_minimum_81_frames": True,
            "frame_count_equal": True,
            "timeline_equal": True,
            "geometry_equal": True,
            "no_reference": True,
            "no_transcode": True,
            "no_interpolation": True,
            "no_repeated_frame_padding": True,
        },
    }


def process_target(client, row: dict, input_result: dict, path: Path, receipt: dict):
    status, reason, media = classify_probe("target", path)
    result = {
        "logical_path": row["edited_video_path"],
        "role": "target",
        "status": status,
        "reason": reason,
        "member": receipt,
        "media": media,
        "raw": None,
        "sample": None,
        "row": row,
    }
    if input_result["status"] != "eligible":
        result["status"] = "rejected"
        result["reason"] = f"source_{input_result['reason']}"
        return result
    if status != "eligible":
        return result
    mismatch = pair_reason(input_result["media"], media)
    if mismatch is not None:
        result["status"] = "rejected"
        result["reason"] = mismatch
        return result
    key = f"{RAW_BASE}{FULL_RAW_SLICE}/{row['edited_video_path']}"
    result["raw"] = raw_binding(client, path, key)
    result["sample"] = accepted_sample(row, input_result, result)
    return result


def verify_archive_url(archive: dict) -> str:
    request = urllib.request.Request(
        f"{REPO_BASE}/{archive['path']}", headers={"Range": "bytes=0-0"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        url = response.geturl()
        content_range = response.headers.get("Content-Range", "")
    if not content_range.endswith(f"/{archive['bytes']}"):
        raise ValueError(f"archive byte count differs for {archive['path']}")
    if archive["xet_hash"] not in url:
        raise ValueError(f"archive Xet identity differs for {archive['path']}")
    return url


def archive_complete(connection: sqlite3.Connection, archive: dict) -> bool:
    row = connection.execute(
        "SELECT lfs_sha256, completed FROM archives WHERE path=?", (archive["path"],)
    ).fetchone()
    return bool(row and row == (archive["lfs_sha256"], 1))


def load_input_result(connection: sqlite3.Connection, logical_path: str) -> dict:
    row = connection.execute(
        "SELECT status, reason, member_json, media_json, raw_json FROM members WHERE logical_path=?",
        (logical_path,),
    ).fetchone()
    if row is None:
        raise ValueError(f"source result is absent for {logical_path}")
    return {
        "logical_path": logical_path,
        "role": "input",
        "status": row[0],
        "reason": row[1],
        "member": json.loads(row[2]),
        "media": json.loads(row[3]) if row[3] else None,
        "raw": json.loads(row[4]) if row[4] else None,
    }


def persist_result(connection: sqlite3.Connection, result: dict) -> None:
    if result["role"] == "input":
        connection.execute(
            "INSERT OR REPLACE INTO members VALUES (?,?,?,?,?,?,?)",
            (
                result["logical_path"],
                "input",
                result["status"],
                result["reason"],
                json.dumps(result["member"], separators=(",", ":")),
                json.dumps(result["media"], separators=(",", ":")) if result["media"] else None,
                json.dumps(result["raw"], separators=(",", ":")) if result["raw"] else None,
            ),
        )
    else:
        sample = result["sample"]
        connection.execute(
            "INSERT OR REPLACE INTO row_results VALUES (?,?,?,?,?,?,?)",
            (
                sample["candidate_index"] if sample else result["row"]["candidate_index"],
                result["status"],
                result["reason"],
                json.dumps(result["member"], separators=(",", ":")),
                json.dumps(result["media"], separators=(",", ":")) if result["media"] else None,
                json.dumps(result["raw"], separators=(",", ":")) if result["raw"] else None,
                json.dumps(sample, ensure_ascii=False, separators=(",", ":")) if sample else None,
            ),
        )
    connection.commit()


def process_archive(
    *,
    archive: dict,
    desired: dict,
    role: str,
    root: Path,
    workers: int,
    connection: sqlite3.Connection,
    client,
) -> None:
    if archive_complete(connection, archive):
        print(f"resume: {archive['path']} already complete", flush=True)
        return
    url = verify_archive_url(archive)
    archive_file = root / "archives" / PurePosixPath(archive["path"]).name
    download_resumable(url, archive_file)
    if archive_file.stat().st_size != archive["bytes"]:
        raise ValueError(f"downloaded archive byte count differs for {archive['path']}")
    if sha256_file(archive_file) != archive["lfs_sha256"]:
        raise ValueError(f"downloaded archive LFS SHA-256 differs for {archive['path']}")
    temp_root = root / "members"
    temp_root.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    pending: list[tuple[concurrent.futures.Future, Path]] = []

    def drain_one() -> None:
        future, path = pending.pop(0)
        try:
            persist_result(connection, future.result())
        finally:
            path.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        with tarfile.open(archive_file, mode="r:") as source:
            member_index = 0
            for info in source:
                if not info.isfile():
                    continue
                basename = PurePosixPath(info.name).name
                selected = desired.get(basename)
                current_index = member_index
                member_index += 1
                if selected is None:
                    continue
                found.add(basename)
                if role == "input":
                    logical_path = selected
                    existing = connection.execute(
                        "SELECT 1 FROM members WHERE logical_path=?", (logical_path,)
                    ).fetchone()
                    if existing:
                        continue
                else:
                    row = selected
                    existing = connection.execute(
                        "SELECT 1 FROM row_results WHERE candidate_index=?",
                        (row["candidate_index"],),
                    ).fetchone()
                    if existing:
                        continue
                    logical_path = row["edited_video_path"]
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f"{role}-", suffix=".mp4", dir=temp_root
                )
                os.close(descriptor)
                temporary = Path(temporary_name)
                temporary.unlink()
                sha = extract_member(source, info, temporary)
                receipt = member_receipt(archive, info, current_index, sha)
                if role == "input":
                    future = pool.submit(process_input, client, logical_path, temporary, receipt)
                else:
                    input_result = load_input_result(connection, row["source_video_path"])
                    future = pool.submit(
                        process_target, client, row, input_result, temporary, receipt
                    )
                pending.append((future, temporary))
                if len(pending) >= workers * 2:
                    drain_one()
            while pending:
                drain_one()
    missing = set(desired) - found
    if missing:
        raise ValueError(f"archive is missing {len(missing)} requested members: {archive['path']}")
    connection.execute(
        "INSERT OR REPLACE INTO archives VALUES (?,?,1)",
        (archive["path"], archive["lfs_sha256"]),
    )
    connection.commit()
    archive_file.unlink()
    print(f"complete: {archive['path']} requested={len(desired)}", flush=True)


def finalize(
    *,
    root: Path,
    metadata_path: Path,
    rows: list[dict],
    catalog: dict,
    connection: sqlite3.Connection,
    client,
    builder_commit: str,
) -> dict:
    observed = connection.execute("SELECT COUNT(*) FROM row_results").fetchone()[0]
    if observed != EXPECTED_METADATA_ROWS:
        raise ValueError(f"full census is incomplete: {observed}/{EXPECTED_METADATA_ROWS}")
    receipt_path = root / "census-status.ndjson"
    descriptor, receipt_candidate_name = tempfile.mkstemp(
        prefix=".census-status.", suffix=".ndjson", dir=root
    )
    os.close(descriptor)
    receipt_candidate = Path(receipt_candidate_name)
    samples: list[dict] = []
    reasons: Counter[str] = Counter()
    accepted_indices: list[int] = []
    with receipt_candidate.open("w", encoding="utf-8") as receipt:
        for row in rows:
            result = connection.execute(
                "SELECT status, reason, target_member_json, target_media_json, "
                "target_raw_json, sample_json FROM row_results WHERE candidate_index=?",
                (row["candidate_index"],),
            ).fetchone()
            status, reason = result[0], result[1]
            source = load_input_result(connection, row["source_video_path"])
            target_member = json.loads(result[2])
            record = {
                "candidate_index": row["candidate_index"],
                "metadata_line_number": row["metadata_line_number"],
                "metadata_line_sha256": row["metadata_line_sha256"],
                "source_video_path": row["source_video_path"],
                "edited_video_path": row["edited_video_path"],
                "status": status,
                "reason": reason,
                "input_member_id": source["member"]["member_id"],
                "input_sha256": source["member"]["sha256"],
                "target_member_id": target_member["member_id"],
                "target_sha256": target_member["sha256"],
            }
            receipt.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if status == "eligible":
                sample = json.loads(result[5])
                samples.append(sample)
                accepted_indices.append(row["candidate_index"])
            else:
                reasons[str(reason)] += 1
    if receipt_path.exists():
        if (
            receipt_path.stat().st_size != receipt_candidate.stat().st_size
            or sha256_file(receipt_path) != sha256_file(receipt_candidate)
        ):
            raise FileExistsError("existing Task 402 census receipt differs")
        receipt_candidate.unlink()
    else:
        os.rename(receipt_candidate, receipt_path)
    metadata_key = f"{RAW_BASE}{FULL_RAW_SLICE}/{METADATA_PATH}"
    receipt_key = f"{RAW_BASE}{FULL_RAW_SLICE}/_receipts/census-status.ndjson"
    metadata_s3 = raw_binding(client, metadata_path, metadata_key)
    receipt_s3 = raw_binding(client, receipt_path, receipt_key)
    inventory = {
        "schema_version": "task402-coinve-source-inventory/2",
        "builder_commit": builder_commit,
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "dataset": DATASET,
        "revision": SOURCE_REVISION,
        "license": SOURCE_LICENSE,
        "commercial_use_cleared": False,
        "raw_slice": FULL_RAW_SLICE,
        "metadata": {
            "path": METADATA_PATH,
            "bytes": METADATA_BYTES,
            "sha256": EXPECTED_METADATA_SHA256,
            "rows": EXPECTED_METADATA_ROWS,
            "selected_rows_sha256": EXPECTED_METADATA_SHA256,
            "selected_rows_s3": metadata_s3,
        },
        "archive_catalog": catalog,
        "scope": "full",
        "selection_policy": (
            "all publisher rows inspected; accept only native >=81-frame strict same-row pairs"
        ),
        "census": {
            "metadata_rows": EXPECTED_METADATA_ROWS,
            "inspected_rows": EXPECTED_METADATA_ROWS,
            "eligible_rows": len(samples),
            "rejected_rows": EXPECTED_METADATA_ROWS - len(samples),
            "rejection_reason_counts": dict(sorted(reasons.items())),
            "accepted_indices_sha256": hashlib.sha256(
                json.dumps(accepted_indices, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "status_receipt_sha256": sha256_file(receipt_path),
            "status_receipt_bytes": receipt_path.stat().st_size,
            "status_receipt_s3": receipt_s3,
        },
        "sample_count": len(samples),
        "samples": samples,
    }
    inventory["inventory_sha256"] = canonical_digest(inventory)
    inventory_path = root / "source_inventory-full.json"
    inventory_bytes = (
        json.dumps(inventory, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    if inventory_path.exists():
        if inventory_path.read_bytes() != inventory_bytes:
            raise FileExistsError("existing Task 402 Full inventory differs")
    else:
        with inventory_path.open("xb") as output:
            output.write(inventory_bytes)
    load_inventory(inventory_path)
    inventory_key = (
        "raw/taxonomy/Task_402_compositional_multi_instruction_video_editing_data-pipeline/"
        f"_inventory/source_inventory-{inventory['inventory_sha256']}.json"
    )
    inventory_s3 = raw_binding(client, inventory_path, inventory_key)
    return {
        "status": "PASS",
        "inventory": str(inventory_path),
        "inventory_sha256": inventory["inventory_sha256"],
        "inventory_s3": inventory_s3,
        "inspected_rows": EXPECTED_METADATA_ROWS,
        "eligible_rows": len(samples),
        "rejected_rows": EXPECTED_METADATA_ROWS - len(samples),
        "rejection_reason_counts": dict(sorted(reasons.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/v2v-task402/full-inventory-v1"))
    parser.add_argument(
        "--archive-catalog", type=Path, default=PIPELINE_ROOT / "verification/archive_catalog.json"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expected-commit")
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--skip-live-catalog-check", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("--workers must be between 1 and 16")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(
        args.archive_catalog.resolve(), live_check=not args.skip_live_catalog_check
    )
    metadata_path = root / METADATA_PATH
    if not metadata_path.exists():
        download_resumable(f"{REPO_BASE}/{METADATA_PATH}", metadata_path)
    verify_metadata(metadata_path)
    rows, inputs, targets = load_rows(metadata_path, catalog)
    if args.metadata_only:
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "metadata_rows": len(rows),
                    "unique_inputs": sum(len(value) for value in inputs.values()),
                    "unique_targets": sum(len(value) for value in targets.values()),
                    "input_archives": len(inputs),
                    "target_archives": len(targets),
                    "archive_catalog_sha256": catalog["catalog_sha256"],
                },
                indent=2,
            )
        )
        return
    if args.expected_commit is None or re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        raise ValueError("formal Full inventory build requires --expected-commit")
    observed_commit = resolve_clean_commit(PIPELINE_ROOT.parents[2])
    if observed_commit != args.expected_commit:
        raise ValueError("Full inventory builder commit differs from --expected-commit")
    client = make_s3_client(profile=args.profile, region=args.region)
    connection = open_state(
        root / "state.sqlite3",
        builder_commit=observed_commit,
        catalog_sha256=str(catalog["catalog_sha256"]),
    )
    catalog_by_path = {item["path"]: item for item in catalog["archives"]}
    for path in sorted(inputs):
        process_archive(
            archive=catalog_by_path[path],
            desired=inputs[path],
            role="input",
            root=root,
            workers=args.workers,
            connection=connection,
            client=client,
        )
    for path in sorted(targets):
        process_archive(
            archive=catalog_by_path[path],
            desired=targets[path],
            role="target",
            root=root,
            workers=args.workers,
            connection=connection,
            client=client,
        )
    print(
        json.dumps(
            finalize(
                root=root,
                metadata_path=metadata_path,
                rows=rows,
                catalog=catalog,
                connection=connection,
                client=client,
                builder_commit=observed_commit,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
