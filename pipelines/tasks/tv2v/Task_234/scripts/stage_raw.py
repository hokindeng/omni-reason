#!/usr/bin/env python3
"""No-overwrite staging of the verified Task 234 Raw package and Gate B sources."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.extract_ssv2_package import PART_SHA256, PART_SIZES, PART_STEM  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.source import load_candidates, sha256_file  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_234_action_conditioned_continuation_data-pipeline/"


@dataclass(frozen=True)
class RawObject:
    path: Path
    key: str
    bytes: int
    sha256: str


def _object(path: Path, key: str, expected_sha256: str | None = None) -> RawObject:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"Raw source file is missing or empty: {resolved}")
    observed = sha256_file(resolved)
    if expected_sha256 is not None and observed != expected_sha256:
        raise ValueError(
            f"Raw source SHA-256 mismatch for {resolved.name}: {observed} != {expected_sha256}"
        )
    if not key.startswith(PREFIX) or ".." in Path(key).parts:
        raise ValueError(f"Raw key escapes the frozen Task 234 prefix: {key}")
    return RawObject(resolved, key, resolved.stat().st_size, observed)


def build_plan(
    *,
    parts_dir: Path | None,
    annotation_dir: Path,
    provenance_dir: Path,
    raw_root: Path,
    inventory_path: Path,
    sample_indexes: list[int],
) -> list[RawObject]:
    inventory, candidates = load_candidates(raw_root, require_complete_source=True)
    supplied_inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    for field in ("candidate_count", "candidate_inventory_sha256", "split_counts"):
        if supplied_inventory.get(field) != inventory.get(field):
            raise ValueError(f"candidate inventory mismatch at {field}")
    unique_indexes = sorted(set(sample_indexes))
    if not unique_indexes:
        raise ValueError("at least one --sample-index is required for the Raw Gate B cache")
    if unique_indexes[0] < 0 or unique_indexes[-1] >= len(candidates):
        raise ValueError("--sample-index is outside the candidate inventory")

    objects: list[RawObject] = []
    if parts_dir is not None:
        for index, (expected_size, expected_sha256) in enumerate(
            zip(PART_SIZES, PART_SHA256, strict=True)
        ):
            filename = f"{PART_STEM}{index:02d}"
            path = parts_dir / filename
            if path.stat().st_size != expected_size:
                raise ValueError(f"package part size mismatch: {path}")
            objects.append(
                _object(path, f"{PREFIX}package/{filename}", expected_sha256)
            )
    for filename in ("train.json", "validation.json", "labels.json"):
        objects.append(
            _object(annotation_dir / filename, f"{PREFIX}annotations/{filename}")
        )
    objects.append(_object(inventory_path, f"{PREFIX}manifests/candidate-inventory.json"))
    for path in sorted(provenance_dir.rglob("*")):
        if path.is_file():
            relative = path.relative_to(provenance_dir).as_posix()
            objects.append(_object(path, f"{PREFIX}provenance/{relative}"))
    for index in unique_indexes:
        candidate = candidates[index]
        objects.append(
            _object(candidate.video_path, f"{PREFIX}videos/{candidate.video_id}.webm")
        )
    keys = [item.key for item in objects]
    if len(keys) != len(set(keys)):
        raise ValueError("Raw staging plan contains duplicate S3 keys")
    return sorted(objects, key=lambda item: item.key)


def _upload(client: object, item: RawObject) -> dict[str, object]:
    checksum = base64.b64encode(bytes.fromhex(item.sha256)).decode("ascii")
    content_type = mimetypes.guess_type(item.path.name)[0] or "application/octet-stream"
    try:
        with item.path.open("rb") as handle:
            response = client.put_object(
                Bucket=BUCKET,
                Key=item.key,
                Body=handle,
                ContentLength=item.bytes,
                ContentType=content_type,
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=checksum,
                IfNoneMatch="*",
                Metadata={"sha256": item.sha256, "task-id": "Task_234"},
                ServerSideEncryption="AES256",
            )
        state = "created"
        version_id = response.get("VersionId")
        response_checksum = response.get("ChecksumSHA256")
        if response_checksum != checksum:
            raise ValueError(f"S3 response checksum mismatch for s3://{BUCKET}/{item.key}")
        head_arguments = {
            "Bucket": BUCKET,
            "Key": item.key,
            "ChecksumMode": "ENABLED",
        }
        if version_id:
            head_arguments["VersionId"] = version_id
        head = client.head_object(**head_arguments)
    except ClientError as error:
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = error.response.get("Error", {}).get("Code")
        if status != 412 and code not in {"PreconditionFailed", "412"}:
            raise
        head = client.head_object(Bucket=BUCKET, Key=item.key, ChecksumMode="ENABLED")
        if (
            head["ContentLength"] != item.bytes
            or head.get("Metadata", {}).get("sha256") != item.sha256
            or head.get("ChecksumSHA256") != checksum
        ):
            raise ValueError(
                f"existing Raw object conflicts with local source: s3://{BUCKET}/{item.key}"
            )
        state = "verified-existing"
        version_id = head.get("VersionId")
        response_checksum = head.get("ChecksumSHA256")
    if (
        head["ContentLength"] != item.bytes
        or head.get("Metadata", {}).get("sha256") != item.sha256
        or head.get("ChecksumSHA256") != checksum
        or not head.get("VersionId")
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError(f"Raw object readback mismatch: s3://{BUCKET}/{item.key}")
    return {
        "key": item.key,
        "bytes": item.bytes,
        "sha256": item.sha256,
        "checksum_sha256_base64": response_checksum,
        "version_id": version_id,
        "server_side_encryption": head["ServerSideEncryption"],
        "state": state,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts-dir",
        type=Path,
        help="optional complete set of 20 verified package parts",
    )
    parser.add_argument("--annotation-dir", type=Path, required=True)
    parser.add_argument("--provenance-dir", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--aws-profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DEFAULT_CONFIG.validate()
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("--workers must be between 1 and 16")
    plan = build_plan(
        parts_dir=args.parts_dir.resolve() if args.parts_dir is not None else None,
        annotation_dir=args.annotation_dir.resolve(),
        provenance_dir=args.provenance_dir.resolve(),
        raw_root=args.raw_root.resolve(),
        inventory_path=args.candidate_inventory.resolve(),
        sample_indexes=args.sample_index,
    )
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "plan-only",
                    "destination": DEFAULT_CONFIG.raw_s3_prefix,
                    "object_count": len(plan),
                    "total_bytes": sum(item.bytes for item in plan),
                    "keys": [item.key for item in plan],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    client = session.client("s3")
    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_upload, client, item): item for item in plan}
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
    records.sort(key=lambda item: str(item["key"]))
    audit = {
        "schema_version": "task234-raw-ingest/1",
        "destination": DEFAULT_CONFIG.raw_s3_prefix,
        "region": args.region,
        "object_count": len(records),
        "total_bytes": sum(int(item["bytes"]) for item in records),
        "objects": records,
    }
    output = args.audit_output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"audit": str(output), **audit}, sort_keys=True))


if __name__ == "__main__":
    main()
