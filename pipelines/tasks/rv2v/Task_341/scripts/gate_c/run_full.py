#!/usr/bin/env python3
"""Generate every preflight-eligible Task 341 unit with recoverable S3 writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import full_raw  # noqa: E402


EXPECTED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "reference/01_synchronized_telemetry.mp4",
    "reference/02_annotation_style.mp4",
    "metadata.json",
)
CANONICAL_URI = "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_341_robot_command_state_tracking_error_visualization/"
CHECKPOINT_SCHEMA = "rv2v-task341-full-sample-readback/1"
SUMMARY_SCHEMA = "rv2v-task341-full-stream-shard-summary/1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_stream(body: Any) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def assert_clean_commit(commit: str) -> None:
    observed = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True,
    )
    if observed != commit or dirty:
        raise ValueError("Full generation requires the exact clean producing commit")


def write_json_create_only(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def remote_readback(
    client: Any, bucket: str, key: str, expected_bytes: int, expected_sha256: str,
    version_id: str | None = None,
) -> dict[str, Any]:
    request = {"Bucket": bucket, "Key": key}
    if version_id:
        request["VersionId"] = version_id
    response = client.get_object(**request)
    observed_version = response.get("VersionId")
    if not observed_version:
        raise ValueError(f"S3 object has no VersionId: {key}")
    if int(response["ContentLength"]) != expected_bytes:
        raise ValueError(f"S3 byte count differs: {key}")
    if response.get("Metadata", {}).get("sha256") != expected_sha256:
        raise ValueError(f"S3 SHA metadata differs: {key}")
    if response.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"S3 encryption differs: {key}")
    if sha256_stream(response["Body"]) != expected_sha256:
        raise ValueError(f"S3 exact bytes differ: {key}")
    return {
        "key": key,
        "version_id": observed_version,
        "bytes": expected_bytes,
        "sha256": expected_sha256,
        "etag": response["ETag"].strip('"'),
        "sse": response["ServerSideEncryption"],
    }


def put_or_verify(client: Any, bucket: str, prefix: str, sample_dir: Path) -> list[dict[str, Any]]:
    receipts = []
    for relative in EXPECTED_FILES:
        path = sample_dir / relative
        expected_bytes = path.stat().st_size
        expected_sha256 = sha256_file(path)
        key = f"{prefix}/{sample_dir.name}/{relative}"
        try:
            receipt = remote_readback(client, bucket, key, expected_bytes, expected_sha256)
            receipt["resumed"] = True
            receipts.append({"relative": relative, **receipt})
            continue
        except Exception as error:
            code = getattr(error, "response", {}).get("Error", {}).get("Code")
            if code not in {"404", "NoSuchKey", "NotFound"}:
                raise
        content_type = {
            ".mp4": "video/mp4", ".txt": "text/plain; charset=utf-8", ".json": "application/json"
        }[path.suffix]
        with path.open("rb") as handle:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ContentLength=expected_bytes,
                ContentType=content_type,
                Metadata={"sha256": expected_sha256},
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
            )
        receipt = remote_readback(client, bucket, key, expected_bytes, expected_sha256)
        receipt["resumed"] = False
        receipts.append({"relative": relative, **receipt})
    return receipts


def verify_checkpoint(client: Any, checkpoint: dict[str, Any], bucket: str, prefix: str) -> None:
    if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema differs")
    if tuple(item["relative"] for item in checkpoint.get("objects", [])) != EXPECTED_FILES:
        raise ValueError("checkpoint object shape differs")
    for item in checkpoint["objects"]:
        if item["key"] != f"{prefix}/{checkpoint['sample_id']}/{item['relative']}":
            raise ValueError("checkpoint S3 key differs")
        observed = remote_readback(
            client, bucket, item["key"], item["bytes"], item["sha256"], item["version_id"]
        )
        if observed["version_id"] != item["version_id"]:
            raise ValueError("checkpoint VersionId differs")


def _run_one(payload: dict[str, Any]) -> dict[str, Any]:
    import boto3
    from botocore.config import Config

    candidate = payload["candidate"]
    sample_id = (
        "Task_341_robot_command_state_tracking_error_visualization_"
        f"{candidate['candidate_index'] + 1:09d}"
    )
    checkpoint_path = Path(payload["checkpoint_root"]) / f"{sample_id}.json"
    client = boto3.client(
        "s3", region_name=payload["region"],
        config=Config(max_pool_connections=8, retries={"max_attempts": 10, "mode": "adaptive"}),
    )
    bucket, prefix = split_s3_uri(payload["destination_uri"])
    if checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("registration_id") != payload["registration_id"]:
            raise ValueError(f"checkpoint registration differs: {sample_id}")
        verify_checkpoint(client, checkpoint, bucket, prefix)
        checkpoint["resumed_checkpoint"] = True
        return checkpoint

    status, sample_dir, result = full_raw.generate_candidate(
        candidate,
        Path(payload["cache_root"]),
        Path(payload["work_root"]),
        TASK_ROOT,
        payload["producing_commit"],
        Path(payload["style_cache"]),
    )
    if status not in {"written", "skipped"}:
        raise ValueError(f"unexpected local generation status: {status}")
    try:
        receipts = put_or_verify(client, bucket, prefix, sample_dir)
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        checkpoint = {
            "schema_version": CHECKPOINT_SCHEMA,
            "registration_id": payload["registration_id"],
            "producing_commit": payload["producing_commit"],
            **result,
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "payload_bytes": sum(value["bytes"] for value in receipts),
            "objects": receipts,
            "resumed_checkpoint": False,
        }
        write_json_create_only(checkpoint_path, checkpoint)
    finally:
        shutil.rmtree(sample_dir, ignore_errors=True)
        (Path(payload["cache_root"]) / f"candidate-{candidate['candidate_index']:09d}" / "exterior2.mp4").unlink(missing_ok=True)
    print(json.dumps({
        "event": "full_sample", "sample_id": sample_id, "candidate_index": candidate["candidate_index"]
    }, sort_keys=True), flush=True)
    return checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--preflight-summary", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--destination-uri", default=CANONICAL_URI)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--registration-id", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.destination_uri.rstrip("/") + "/" != CANONICAL_URI:
        raise ValueError("destination is not canonical Task 341 Final")
    if args.shard_count < 1 or args.shard_index < 0 or args.shard_index >= args.shard_count:
        raise ValueError("invalid shard index/count")
    if args.summary.exists():
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        if summary.get("schema_version") != SUMMARY_SCHEMA or summary.get("status") != "PASS":
            raise ValueError("existing Full summary is not a PASS")
        print(json.dumps(summary, sort_keys=True))
        return 0
    assert_clean_commit(args.producing_commit)
    preflight = json.loads(args.preflight_summary.read_text(encoding="utf-8"))
    if (
        preflight.get("schema_version") != "rv2v-task341-full-preflight/1"
        or preflight.get("status") != "PASS"
        or preflight.get("eligible_count") != args.expected_samples
        or preflight.get("inventory_sha256") != sha256_file(args.inventory)
    ):
        raise ValueError("preflight summary differs from registered Full inputs")
    candidates = list(full_raw.iter_candidates(args.inventory))
    eligible = set(preflight["eligible_candidate_indices"])
    selected_all = [value for value in candidates if value["candidate_index"] in eligible]
    if len(selected_all) != args.expected_samples:
        raise ValueError("eligible candidate selection differs")
    selected = [
        value for ordinal, value in enumerate(selected_all)
        if ordinal % args.shard_count == args.shard_index
    ]
    args.work_root.mkdir(parents=True, exist_ok=True)
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    style_cache = args.work_root.parent / "task341-v4-style-reference.mp4"
    if not style_cache.exists():
        temporary_style = style_cache.with_name(f".{style_cache.stem}.{os.getpid()}.mp4")
        full_raw.build_style_reference(temporary_style)
        os.rename(temporary_style, style_cache)
    base = {
        "inventory": str(args.inventory),
        "cache_root": str(args.cache_root),
        "work_root": str(args.work_root),
        "checkpoint_root": str(args.checkpoint_root),
        "destination_uri": args.destination_uri,
        "producing_commit": args.producing_commit,
        "registration_id": args.registration_id,
        "region": args.region,
        "style_cache": str(style_cache),
    }
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        samples = list(executor.map(_run_one, ({**base, "candidate": value} for value in selected)))
    samples.sort(key=lambda value: value["candidate_index"])
    summary = {
        "schema_version": SUMMARY_SCHEMA,
        "status": "PASS",
        "registration_id": args.registration_id,
        "producing_commit": args.producing_commit,
        "inventory_sha256": preflight["inventory_sha256"],
        "preflight_eligible_indices_sha256": preflight["eligible_candidate_indices_sha256"],
        "candidate_count": preflight["candidate_count"],
        "rejected_count": preflight["rejected_count"],
        "rejected_reasons": preflight["rejected_reasons"],
        "expected_full_sample_count": args.expected_samples,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "completed_sample_count": len(samples),
        "payload_object_count": len(samples) * len(EXPECTED_FILES),
        "payload_bytes": sum(value["payload_bytes"] for value in samples),
        "samples": samples,
    }
    write_json_create_only(args.summary, summary)
    print(json.dumps({
        "event": "full_complete", "samples": len(samples),
        "objects": summary["payload_object_count"], "bytes": summary["payload_bytes"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
