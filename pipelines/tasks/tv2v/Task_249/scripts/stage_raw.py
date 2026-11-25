#!/usr/bin/env python3
"""Plan or apply no-overwrite staging of the exact Task 249 Ego4D Raw subset."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import boto3
from botocore.config import Config


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import RAW_PREFIX  # noqa: E402
from src.pipeline.publication import (  # noqa: E402
    parse_s3_uri,
    publish_file_no_overwrite,
    require_owner_tag,
    s3_client,
    sha256_file,
)
from src.pipeline.source import load_candidates  # noqa: E402


def _canonical_digest(payload: dict[str, Any]) -> str:
    value = {key: item for key, item in payload.items() if key != "inventory_sha256"}
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_plan(root: Path) -> dict[str, Any]:
    candidates, candidate_audit = load_candidates(root, require_clips=True)
    relative_paths = [
        Path("annotations/fho_sta_train.json"),
        Path("annotations/fho_sta_val.json"),
    ]
    relative_paths.extend(
        Path("clips") / f"{clip_uid}.mp4"
        for clip_uid in sorted({candidate.clip_uid for candidate in candidates})
    )
    objects: list[dict[str, Any]] = []
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing planned Raw source: {path}")
        objects.append(
            {
                "relative_path": relative.as_posix(),
                "s3_uri": f"{RAW_PREFIX}{relative.as_posix()}",
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    plan: dict[str, Any] = {
        "schema": "task249-source-inventory/1",
        "dataset": "Ego4D v2 FHO STA",
        "raw_prefix": RAW_PREFIX,
        "candidate_inventory_summary": candidate_audit,
        "object_count": len(objects),
        "total_bytes": sum(item["bytes"] for item in objects),
        "objects": objects,
        "inventory_sha256": "",
    }
    plan["inventory_sha256"] = _canonical_digest(plan)
    return plan


def _manifest_sources(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    result: dict[str, str] = {}
    for row in rows:
        clip_uid = row.get("exported_clip_uid")
        s3_uri = row.get("s3_path")
        if not isinstance(clip_uid, str) or not clip_uid:
            raise ValueError("clips manifest has an empty exported_clip_uid")
        if not isinstance(s3_uri, str) or not s3_uri.startswith("s3://"):
            raise ValueError(f"clips manifest has an invalid S3 path for {clip_uid}")
        if clip_uid in result:
            raise ValueError(f"clips manifest repeats exported_clip_uid {clip_uid}")
        result[clip_uid] = s3_uri
    return result


def _source_client(profile: str) -> Any:
    return boto3.Session(profile_name=profile).client(
        "s3",
        config=Config(
            max_pool_connections=32,
            retries={"max_attempts": 6, "mode": "standard"},
        ),
    )


def build_stream_plan(
    root: Path,
    clips_manifest: Path,
    source_client: Any,
    *,
    workers: int,
) -> dict[str, Any]:
    """Build a bounded-storage plan from official remote clip identities."""
    candidates, candidate_audit = load_candidates(root)
    sources = _manifest_sources(clips_manifest)
    clip_uids = sorted({candidate.clip_uid for candidate in candidates})
    missing = sorted(set(clip_uids) - set(sources))
    if missing:
        raise ValueError(f"clips manifest lacks {len(missing)} required clips")

    objects: list[dict[str, Any]] = []
    for relative in (
        Path("annotations/fho_sta_train.json"),
        Path("annotations/fho_sta_val.json"),
    ):
        local = root / relative
        if not local.is_file():
            raise FileNotFoundError(f"missing planned Raw source: {local}")
        objects.append(
            {
                "source_kind": "local",
                "relative_path": relative.as_posix(),
                "s3_uri": f"{RAW_PREFIX}{relative.as_posix()}",
                "bytes": local.stat().st_size,
                "sha256": sha256_file(local),
            }
        )

    def head_clip(clip_uid: str) -> dict[str, Any]:
        source_uri = sources[clip_uid]
        source_bucket, source_key = parse_s3_uri(source_uri)
        response = source_client.head_object(Bucket=source_bucket, Key=source_key)
        return {
            "source_kind": "s3",
            "relative_path": f"clips/{clip_uid}.mp4",
            "source_uri": source_uri,
            "source_etag": str(response.get("ETag", "")).strip('"'),
            "source_last_modified": response["LastModified"].isoformat(),
            "s3_uri": f"{RAW_PREFIX}clips/{clip_uid}.mp4",
            "bytes": int(response["ContentLength"]),
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(head_clip, clip_uid): clip_uid for clip_uid in clip_uids}
        for future in as_completed(futures):
            objects.append(future.result())
    objects.sort(key=lambda item: item["relative_path"])
    plan: dict[str, Any] = {
        "schema": "task249-source-stream-plan/1",
        "dataset": "Ego4D v2 FHO STA",
        "raw_prefix": RAW_PREFIX,
        "candidate_inventory_summary": candidate_audit,
        "object_count": len(objects),
        "total_bytes": sum(item["bytes"] for item in objects),
        "bounded_local_clip_count": 1,
        "objects": objects,
        "inventory_sha256": "",
    }
    plan["inventory_sha256"] = _canonical_digest(plan)
    return plan


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite JSON record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _download_remote(item: dict[str, Any], source_client: Any, work_dir: Path) -> Path:
    source_bucket, source_key = parse_s3_uri(item["source_uri"])
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".task249-clip.", suffix=".mp4", dir=work_dir
    )
    path = Path(temporary_name)
    try:
        response = source_client.get_object(Bucket=source_bucket, Key=source_key)
        if int(response["ContentLength"]) != item["bytes"]:
            raise ValueError(f"source size drifted: {item['source_uri']}")
        if str(response.get("ETag", "")).strip('"') != item["source_etag"]:
            raise ValueError(f"source ETag drifted: {item['source_uri']}")
        body = response["Body"]
        try:
            with os.fdopen(descriptor, "wb") as output:
                descriptor = -1
                for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        finally:
            body.close()
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"downloaded source size mismatch: {item['source_uri']}")
        return path
    except Exception:
        if descriptor >= 0:
            os.close(descriptor)
        path.unlink(missing_ok=True)
        raise


def _stage_stream_item(
    item: dict[str, Any],
    *,
    root: Path,
    work_dir: Path,
    source_client: Any,
    destination_client: Any,
    plan_digest: str,
) -> dict[str, Any]:
    temporary: Path | None = None
    if item["source_kind"] == "local":
        path = root / item["relative_path"]
    else:
        temporary = _download_remote(item, source_client, work_dir)
        path = temporary
    try:
        bucket, key = parse_s3_uri(item["s3_uri"])
        metadata = {
            "task-id": "Task_249",
            "source-dataset": "ego4d-v2-fho-sta",
            "source-plan": plan_digest,
        }
        if item["source_kind"] == "s3":
            metadata["source-etag"] = item["source_etag"]
        published = publish_file_no_overwrite(
            destination_client,
            path=path,
            bucket=bucket,
            key=key,
            metadata=metadata,
        )
        return {
            "relative_path": item["relative_path"],
            "source_kind": item["source_kind"],
            "source_uri": item.get("source_uri"),
            "source_etag": item.get("source_etag"),
            "s3_uri": item["s3_uri"],
            **published,
        }
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_checkpoint_record(destination_client: Any, record: dict[str, Any]) -> None:
    bucket, key = parse_s3_uri(record["s3_uri"])
    observed = destination_client.head_object(
        Bucket=bucket,
        Key=key,
        VersionId=record["version_id"],
    )
    if (
        int(observed["ContentLength"]) != record["bytes"]
        or observed.get("VersionId") != record["version_id"]
        or observed.get("Metadata", {}).get("sha256") != record["sha256"]
    ):
        raise ValueError(
            f"checkpointed Raw object drifted: {record['s3_uri']}"
        )
    require_owner_tag(destination_client, bucket, key, record["version_id"])


def stage_stream_plan(
    plan: dict[str, Any],
    *,
    root: Path,
    work_dir: Path,
    source_client: Any,
    destination_client: Any,
    output_inventory: Path,
    output_result: Path,
    workers: int,
) -> dict[str, Any]:
    """Stage remote clips with bounded local storage and resumable checkpoints."""
    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_result.with_suffix(output_result.suffix + ".checkpoint")
    completed: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("source_plan_sha256") != plan["inventory_sha256"]:
            raise ValueError("streaming checkpoint belongs to another source plan")
        completed = {
            item["relative_path"]: item for item in checkpoint.get("objects", [])
        }
        for record in completed.values():
            _validate_checkpoint_record(destination_client, record)

    pending = [
        item for item in plan["objects"] if item["relative_path"] not in completed
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _stage_stream_item,
                item,
                root=root,
                work_dir=work_dir,
                source_client=source_client,
                destination_client=destination_client,
                plan_digest=plan["inventory_sha256"],
            ): item["relative_path"]
            for item in pending
        }
        for future in as_completed(futures):
            record = future.result()
            completed[record["relative_path"]] = record
            ordered = [completed[key] for key in sorted(completed)]
            _write_checkpoint(
                checkpoint_path,
                {
                    "schema": "task249-raw-stream-checkpoint/1",
                    "source_plan_sha256": plan["inventory_sha256"],
                    "completed_object_count": len(ordered),
                    "objects": ordered,
                },
            )

    records = [completed[key] for key in sorted(completed)]
    if len(records) != plan["object_count"]:
        raise ValueError("stream staging did not complete every planned object")
    inventory: dict[str, Any] = {
        "schema": "task249-source-content-inventory/1",
        "dataset": plan["dataset"],
        "raw_prefix": plan["raw_prefix"],
        "source_plan_sha256": plan["inventory_sha256"],
        "object_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "objects": records,
        "inventory_sha256": "",
    }
    inventory["inventory_sha256"] = _canonical_digest(inventory)
    _write_new_json(output_inventory, inventory)

    manifest_bucket, manifest_prefix = parse_s3_uri(RAW_PREFIX)
    manifest_key = (
        f"{manifest_prefix.rstrip('/')}/_manifests/"
        f"source-inventory-{inventory['inventory_sha256']}.json"
    )
    manifest_record = publish_file_no_overwrite(
        destination_client,
        path=output_inventory,
        bucket=manifest_bucket,
        key=manifest_key,
        metadata={
            "task-id": "Task_249",
            "source-dataset": "ego4d-v2-fho-sta",
            "source-plan": plan["inventory_sha256"],
            "source-inventory": inventory["inventory_sha256"],
        },
    )
    result = {
        "schema": "task249-raw-stream-staging-audit/1",
        "status": "PASS",
        "raw_prefix": RAW_PREFIX,
        "source_plan_sha256": plan["inventory_sha256"],
        "inventory_sha256": inventory["inventory_sha256"],
        "payload_object_count": len(records),
        "payload_bytes": inventory["total_bytes"],
        "objects": records,
        "manifest": manifest_record,
        "checkpoint": checkpoint_path.name,
    }
    _write_new_json(output_result, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument("--output-result", type=Path)
    parser.add_argument("--output-inventory", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument("--clips-manifest", type=Path)
    parser.add_argument("--source-aws-profile")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or args.workers > 16:
        raise ValueError("--workers must be between 1 and 16")
    source_client = None
    if args.clips_manifest is not None:
        if not args.source_aws_profile:
            raise ValueError("--clips-manifest requires --source-aws-profile")
        source_client = _source_client(args.source_aws_profile)
        plan = build_stream_plan(
            args.ego4d_root,
            args.clips_manifest,
            source_client,
            workers=args.workers,
        )
    else:
        plan = build_plan(args.ego4d_root)
    encoded_plan = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if args.output_plan.exists():
        existing = json.loads(args.output_plan.read_text(encoding="utf-8"))
        if existing != plan:
            raise ValueError(
                "existing Raw plan differs from current local source inventory"
            )
    else:
        args.output_plan.parent.mkdir(parents=True, exist_ok=True)
        args.output_plan.write_text(encoded_plan, encoding="utf-8")
    if not args.apply:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "raw_prefix": RAW_PREFIX,
                    "object_count": plan["object_count"],
                    "total_bytes": plan["total_bytes"],
                    "inventory_sha256": plan["inventory_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0
    if not args.aws_profile:
        raise ValueError("--apply requires --aws-profile")
    if args.clips_manifest is not None:
        if args.output_result is None or args.output_inventory is None:
            raise ValueError(
                "streaming --apply requires --output-result and --output-inventory"
            )
        if args.work_dir is None:
            raise ValueError("streaming --apply requires --work-dir")
        assert source_client is not None
        result = stage_stream_plan(
            plan,
            root=args.ego4d_root,
            work_dir=args.work_dir,
            source_client=source_client,
            destination_client=s3_client(args.aws_profile),
            output_inventory=args.output_inventory,
            output_result=args.output_result,
            workers=args.workers,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    client = s3_client(args.aws_profile)
    records: list[dict[str, Any]] = []
    for item in plan["objects"]:
        bucket, key = parse_s3_uri(item["s3_uri"])
        record = publish_file_no_overwrite(
            client,
            path=args.ego4d_root / item["relative_path"],
            bucket=bucket,
            key=key,
            metadata={
                "task-id": "Task_249",
                "source-dataset": "ego4d-v2-fho-sta",
                "source-inventory": plan["inventory_sha256"],
            },
        )
        records.append(record)

    manifest_bucket, manifest_prefix = parse_s3_uri(RAW_PREFIX)
    manifest_key = (
        f"{manifest_prefix.rstrip('/')}/_manifests/"
        f"source-inventory-{plan['inventory_sha256']}.json"
    )
    manifest_record = publish_file_no_overwrite(
        client,
        path=args.output_plan,
        bucket=manifest_bucket,
        key=manifest_key,
        metadata={
            "task-id": "Task_249",
            "source-dataset": "ego4d-v2-fho-sta",
            "source-inventory": plan["inventory_sha256"],
        },
    )
    result = {
        "schema": "task249-raw-staging-audit/1",
        "status": "PASS",
        "raw_prefix": RAW_PREFIX,
        "inventory_sha256": plan["inventory_sha256"],
        "payload_object_count": len(records),
        "payload_bytes": sum(item["bytes"] for item in records),
        "objects": records,
        "manifest": manifest_record,
    }
    encoded_result = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output_result:
        if args.output_result.exists():
            raise FileExistsError(
                f"refusing to overwrite Raw result: {args.output_result}"
            )
        args.output_result.parent.mkdir(parents=True, exist_ok=True)
        args.output_result.write_text(encoded_result, encoding="utf-8")
    print(encoded_result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
