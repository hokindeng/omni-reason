"""Deterministic, bounded-disk Full sharding for Task 249."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

from botocore.exceptions import ClientError

from .config import FINAL_PREFIX, RAW_PREFIX, SOURCE_DATASET, TASK_ID, TASK_NAME
from .frame_cache import build_frame_cache
from .models import Candidate
from .pipeline import CANONICAL_FILES, generate_sample
from .publication import (
    parse_s3_uri,
    publish_file_no_overwrite,
    s3_client,
    sha256_file,
)
from .source import load_candidates


ASSIGNMENT = "sha256(clip_uid)[0:8]-big-endian-modulo-shard-count"
SOURCE_INVENTORY_SCHEMA = "task249-source-content-inventory/1"
EXECUTION_PLAN_SCHEMA = "task249-full-execution-plan/1"
SHARD_AUDIT_SCHEMA = "task249-full-shard-audit/1"
MERGED_AUDIT_SCHEMA = "task249-full-merged-audit/1"
FULL_ENTRYPOINT = (
    "pipelines/not_ready/"
    "Task_249_next_active_object_anticipation_data-pipeline/"
    "scripts/generate_full_shard.py"
)
HEX_64 = re.compile(r"^[0-9a-f]{64}$")


def canonical_digest(value: dict[str, Any], digest_field: str) -> str:
    payload = {key: item for key, item in value.items() if key != digest_field}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _git_bytes(repository_root: Path, *arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repository_root), *arguments],
        check=True,
        capture_output=True,
    ).stdout


def task_tree_sha256(
    repository_root: Path,
    task_root_relative: str,
    commit: str,
) -> str:
    records: list[dict[str, str]] = []
    for raw in _git_bytes(
        repository_root,
        "ls-tree",
        "-r",
        "--full-tree",
        "-z",
        commit,
        "--",
        task_root_relative,
    ).split(b"\0"):
        if not raw:
            continue
        header, relative = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": relative.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("task tree is empty at the producing commit")
    return canonical_digest({"records": records}, "unused")


def git_file_sha256(repository_root: Path, commit: str, relative_path: str) -> str:
    return hashlib.sha256(
        _git_bytes(repository_root, "show", f"{commit}:{relative_path}")
    ).hexdigest()


def clip_shard_index(clip_uid: str, shard_count: int) -> int:
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    digest = hashlib.sha256(clip_uid.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def select_full_shard(
    candidates: Sequence[Candidate],
    *,
    shard_count: int,
    shard_index: int,
) -> list[Candidate]:
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard_index must satisfy 0 <= shard_index < shard_count")
    selected = [
        candidate
        for candidate in candidates
        if clip_shard_index(candidate.clip_uid, shard_count) == shard_index
    ]
    if not selected:
        raise ValueError("Full shard has no candidates")
    return selected


def full_execution_id(
    *,
    commit: str,
    task_tree_sha256: str,
    dependency_lock_sha256: str,
    source_inventory_sha256: str,
    shard_count: int,
    workers_by_shard: Sequence[int],
) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full lowercase Git SHA")
    if not HEX_64.fullmatch(source_inventory_sha256):
        raise ValueError("source inventory digest must be lowercase SHA-256")
    if not HEX_64.fullmatch(task_tree_sha256):
        raise ValueError("task tree digest must be lowercase SHA-256")
    if not HEX_64.fullmatch(dependency_lock_sha256):
        raise ValueError("dependency lock digest must be lowercase SHA-256")
    if (
        not isinstance(shard_count, int)
        or isinstance(shard_count, bool)
        or shard_count <= 0
        or len(workers_by_shard) != shard_count
    ):
        raise ValueError("workers_by_shard must cover every Full shard")
    if any(
        not isinstance(worker, int)
        or isinstance(worker, bool)
        or worker <= 0
        or worker > 32
        for worker in workers_by_shard
    ):
        raise ValueError("each Full shard worker count must be between 1 and 32")
    payload = {
        "schema": "task249-full-execution-identity/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_commit": commit,
        "task_tree_sha256": task_tree_sha256,
        "dependency_lock_sha256": dependency_lock_sha256,
        "source_inventory_sha256": source_inventory_sha256,
        "final_prefix": FINAL_PREFIX,
        "entrypoint": FULL_ENTRYPOINT,
        "assignment": ASSIGNMENT,
        "shard_count": shard_count,
        "workers_by_shard": list(workers_by_shard),
    }
    return canonical_digest(payload, "unused")


def validate_execution_plan(
    value: dict[str, Any],
    *,
    candidates: Sequence[Candidate],
    candidate_inventory: dict[str, Any],
    commit: str,
    task_tree_sha256: str,
    dependency_lock_sha256: str,
    source_inventory_sha256: str,
) -> dict[str, Any]:
    required = {
        "schema",
        "status",
        "pipeline_commit",
        "task_tree_sha256",
        "dependency_lock_sha256",
        "source_inventory_sha256",
        "final_prefix",
        "entrypoint",
        "execution_id",
        "candidate_inventory",
        "shard_count",
        "workers_by_shard",
        "sample_count",
        "clip_count",
        "shards",
        "plan_sha256",
    }
    if set(value) != required:
        raise ValueError("Full execution plan has unexpected fields")
    if value["schema"] != EXECUTION_PLAN_SCHEMA or value["status"] != "PLANNED":
        raise ValueError("Full execution plan schema/status is invalid")
    if canonical_digest(value, "plan_sha256") != value["plan_sha256"]:
        raise ValueError("Full execution plan digest is invalid")
    expected_identity = {
        "pipeline_commit": commit,
        "task_tree_sha256": task_tree_sha256,
        "dependency_lock_sha256": dependency_lock_sha256,
        "source_inventory_sha256": source_inventory_sha256,
        "final_prefix": FINAL_PREFIX,
        "entrypoint": FULL_ENTRYPOINT,
    }
    for field, expected in expected_identity.items():
        if value[field] != expected:
            raise ValueError(f"Full execution plan differs on {field}")
    workers_by_shard = value["workers_by_shard"]
    shard_count = value["shard_count"]
    if (
        not isinstance(shard_count, int)
        or isinstance(shard_count, bool)
        or shard_count <= 0
        or not isinstance(workers_by_shard, list)
        or len(workers_by_shard) != shard_count
        or any(
            not isinstance(worker, int)
            or isinstance(worker, bool)
            or worker <= 0
            or worker > 32
            for worker in workers_by_shard
        )
    ):
        raise ValueError("Full execution plan worker topology is invalid")
    expected_execution_id = full_execution_id(
        commit=commit,
        task_tree_sha256=task_tree_sha256,
        dependency_lock_sha256=dependency_lock_sha256,
        source_inventory_sha256=source_inventory_sha256,
        shard_count=shard_count,
        workers_by_shard=workers_by_shard,
    )
    if value["execution_id"] != expected_execution_id:
        raise ValueError("Full execution plan identity is invalid")
    if value["candidate_inventory"] != candidate_inventory:
        raise ValueError("Full execution plan candidate inventory drifted")
    expected_shards = [
        shard_plan(
            candidates,
            commit=commit,
            source_inventory_sha256=source_inventory_sha256,
            execution_id=expected_execution_id,
            shard_count=shard_count,
            shard_index=index,
            workers=workers,
        )
        for index, workers in enumerate(workers_by_shard)
    ]
    if value["shards"] != expected_shards:
        raise ValueError("Full execution shard plans drifted")
    expected_counts = {
        "sample_count": sum(item["candidate_count"] for item in expected_shards),
        "clip_count": sum(item["clip_count"] for item in expected_shards),
    }
    for field, expected in expected_counts.items():
        if value[field] != expected:
            raise ValueError(f"Full execution plan differs on {field}")
    return value


def validate_source_inventory(value: dict[str, Any]) -> dict[str, Any]:
    required = {
        "schema",
        "dataset",
        "raw_prefix",
        "source_plan_sha256",
        "object_count",
        "total_bytes",
        "objects",
        "inventory_sha256",
    }
    if set(value) != required:
        raise ValueError("source inventory has unexpected fields")
    if value["schema"] != SOURCE_INVENTORY_SCHEMA:
        raise ValueError("source inventory schema is invalid")
    if value["dataset"] != SOURCE_DATASET:
        raise ValueError("source inventory dataset is invalid")
    if value["raw_prefix"] != RAW_PREFIX:
        raise ValueError("source inventory Raw prefix is invalid")
    if not HEX_64.fullmatch(str(value["source_plan_sha256"])):
        raise ValueError("source plan digest is invalid")
    if not HEX_64.fullmatch(str(value["inventory_sha256"])):
        raise ValueError("source inventory digest is invalid")
    if canonical_digest(value, "inventory_sha256") != value["inventory_sha256"]:
        raise ValueError("source inventory digest differs from canonical content")
    objects = value["objects"]
    if not isinstance(objects, list) or len(objects) != value["object_count"]:
        raise ValueError("source inventory object count is invalid")
    relative_paths: set[str] = set()
    total_bytes = 0
    for item in objects:
        if not isinstance(item, dict):
            raise ValueError("source inventory object must be a mapping")
        relative = item.get("relative_path")
        if not isinstance(relative, str) or not relative:
            raise ValueError("source inventory relative path is invalid")
        relative_path = PurePosixPath(relative)
        if (
            relative_path.is_absolute()
            or relative_path.as_posix() != relative
            or any(part in {"", ".", ".."} for part in relative_path.parts)
            or len(relative_path.parts) != 2
            or relative_path.parts[0] not in {"annotations", "clips"}
        ):
            raise ValueError("source inventory relative path is unsafe")
        if relative in relative_paths:
            raise ValueError("source inventory repeats a relative path")
        relative_paths.add(relative)
        if item.get("s3_uri") != f"{RAW_PREFIX}{relative}":
            raise ValueError("source inventory object URI is invalid")
        if not HEX_64.fullmatch(str(item.get("sha256", ""))):
            raise ValueError("source inventory object SHA-256 is invalid")
        if not isinstance(item.get("version_id"), str) or not item["version_id"]:
            raise ValueError("source inventory object VersionId is invalid")
        size = item.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError("source inventory object size is invalid")
        total_bytes += size
    if total_bytes != value["total_bytes"]:
        raise ValueError("source inventory byte total is invalid")
    expected_annotations = {
        "annotations/fho_sta_train.json",
        "annotations/fho_sta_val.json",
    }
    if not expected_annotations.issubset(relative_paths):
        raise ValueError("source inventory lacks the official annotations")
    return value


def source_object_map(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validate_source_inventory(inventory)
    return {item["relative_path"]: item for item in inventory["objects"]}


def shard_plan(
    candidates: Sequence[Candidate],
    *,
    commit: str,
    source_inventory_sha256: str,
    execution_id: str,
    shard_count: int,
    shard_index: int,
    workers: int,
) -> dict[str, Any]:
    if workers <= 0 or workers > 32:
        raise ValueError("workers must be between 1 and 32")
    if not HEX_64.fullmatch(execution_id):
        raise ValueError("execution_id must be lowercase SHA-256")
    selected = select_full_shard(
        candidates,
        shard_count=shard_count,
        shard_index=shard_index,
    )
    clips = sorted({candidate.clip_uid for candidate in selected})
    value: dict[str, Any] = {
        "schema": "task249-full-shard-plan/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_commit": commit,
        "source_inventory_sha256": source_inventory_sha256,
        "execution_id": execution_id,
        "final_prefix": FINAL_PREFIX,
        "assignment": ASSIGNMENT,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "workers": workers,
        "candidate_count": len(selected),
        "clip_count": len(clips),
        "first_sample_id": selected[0].sample_id,
        "last_sample_id": selected[-1].sample_id,
        "sample_id_digest": hashlib.sha256(
            "\n".join(candidate.sample_id for candidate in selected).encode("utf-8")
        ).hexdigest(),
        "clip_uid_digest": hashlib.sha256("\n".join(clips).encode("utf-8")).hexdigest(),
        "plan_sha256": "",
    }
    value["plan_sha256"] = canonical_digest(value, "plan_sha256")
    return value


def _materialize_versioned_source(
    client: Any,
    item: dict[str, Any],
    destination: Path,
) -> tuple[Path, bool]:
    if destination.is_file():
        if (
            destination.stat().st_size != item["bytes"]
            or sha256_file(destination) != item["sha256"]
        ):
            raise FileExistsError(f"refusing mismatched local source: {destination}")
        return destination, False
    destination.parent.mkdir(parents=True, exist_ok=True)
    bucket, key = parse_s3_uri(item["s3_uri"])
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    observed_bytes = 0
    try:
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=item["version_id"],
        )
        if int(response["ContentLength"]) != item["bytes"]:
            raise ValueError(f"source size drifted: {item['s3_uri']}")
        if response.get("VersionId") != item["version_id"]:
            raise ValueError(f"source VersionId drifted: {item['s3_uri']}")
        body = response["Body"]
        try:
            with os.fdopen(descriptor, "wb") as output:
                descriptor = -1
                for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    observed_bytes += len(chunk)
                output.flush()
                os.fsync(output.fileno())
        finally:
            body.close()
        if observed_bytes != item["bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"source SHA-256 readback failed: {item['s3_uri']}")
        if destination.exists():
            raise FileExistsError(f"source appeared concurrently: {destination}")
        os.rename(temporary, destination)
        return destination, True
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def materialize_annotations(
    *,
    inventory: dict[str, Any],
    ego4d_root: Path,
    aws_profile: str | None,
) -> None:
    objects = source_object_map(inventory)
    client = s3_client(aws_profile)
    for relative in (
        "annotations/fho_sta_train.json",
        "annotations/fho_sta_val.json",
    ):
        _materialize_versioned_source(client, objects[relative], ego4d_root / relative)


def _head_or_none(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _restore_complete_remote_sample(
    client: Any,
    *,
    candidate: Candidate,
    output_root: Path,
) -> bool:
    destination = output_root / candidate.sample_id
    if destination.exists():
        return False
    bucket, root_key = parse_s3_uri(FINAL_PREFIX)
    heads: dict[str, dict[str, Any] | None] = {
        name: _head_or_none(
            client,
            bucket,
            f"{root_key.rstrip('/')}/{candidate.sample_id}/{name}",
        )
        for name in sorted(CANONICAL_FILES)
    }
    present = [name for name, head in heads.items() if head is not None]
    if not present:
        return False
    if len(present) != len(CANONICAL_FILES):
        return False
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.remote.", dir=output_root)
    )
    try:
        for name in sorted(CANONICAL_FILES):
            head = heads[name]
            assert head is not None
            version_id = head.get("VersionId")
            digest = head.get("Metadata", {}).get("sha256")
            if not isinstance(version_id, str) or not version_id:
                raise ValueError("remote Full object lacks VersionId")
            if not HEX_64.fullmatch(str(digest or "")):
                raise ValueError("remote Full object lacks its SHA-256 metadata")
            _materialize_versioned_source(
                client,
                {
                    "s3_uri": (
                        f"s3://{bucket}/{root_key.rstrip('/')}/"
                        f"{candidate.sample_id}/{name}"
                    ),
                    "version_id": version_id,
                    "bytes": int(head["ContentLength"]),
                    "sha256": digest,
                },
                temporary / name,
            )
        if destination.exists():
            raise FileExistsError(f"sample appeared concurrently: {destination}")
        os.rename(temporary, destination)
        return True
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _process_clip(
    *,
    candidates: Sequence[Candidate],
    source_item: dict[str, Any],
    ego4d_root: str,
    frame_cache: str,
    output_root: str,
    commit: str,
    aws_profile: str | None,
) -> dict[str, Any]:
    clip_uid = candidates[0].clip_uid
    if any(candidate.clip_uid != clip_uid for candidate in candidates):
        raise ValueError("clip worker received mixed clip identities")
    client = s3_client(aws_profile)
    source_path, downloaded = _materialize_versioned_source(
        client,
        source_item,
        Path(ego4d_root) / "clips" / f"{clip_uid}.mp4",
    )
    cache_root = Path(frame_cache)
    output = Path(output_root)
    sample_audits: list[dict[str, Any]] = []
    object_records: list[dict[str, Any]] = []
    generated = 0
    skipped = 0
    try:
        cache_audit = build_frame_cache(
            candidates,
            clip_root=Path(ego4d_root) / "clips",
            frame_cache=cache_root,
        )
        bucket, root_key = parse_s3_uri(FINAL_PREFIX)
        for candidate in candidates:
            _restore_complete_remote_sample(
                client,
                candidate=candidate,
                output_root=output,
            )
            disposition, audit = generate_sample(
                candidate,
                frame_cache=cache_root,
                output_root=output,
                commit=commit,
            )
            generated += int(disposition == "generated")
            skipped += int(disposition == "skipped")
            sample = output / candidate.sample_id
            records: list[dict[str, Any]] = []
            for name in sorted(CANONICAL_FILES):
                record = publish_file_no_overwrite(
                    client,
                    path=sample / name,
                    bucket=bucket,
                    key=f"{root_key.rstrip('/')}/{candidate.sample_id}/{name}",
                    metadata={
                        "task-id": TASK_ID,
                        "sample-id": candidate.sample_id,
                        "pipeline-commit": commit,
                    },
                )
                records.append(record)
            if len(records) != 4:
                raise ValueError("Full sample publication did not produce four records")
            object_records.extend(records)
            sample_audits.append(audit)
            shutil.rmtree(sample)
        return {
            "clip_uid": clip_uid,
            "candidate_count": len(candidates),
            "generated_sample_count": generated,
            "skipped_sample_count": skipped,
            "cache_audit": cache_audit,
            "sample_audits": sample_audits,
            "objects": object_records,
        }
    finally:
        shutil.rmtree(cache_root / clip_uid, ignore_errors=True)
        if downloaded:
            source_path.unlink(missing_ok=True)


def run_full_shard(
    *,
    inventory: dict[str, Any],
    ego4d_root: Path,
    frame_cache: Path,
    output_root: Path,
    commit: str,
    execution_id: str,
    shard_count: int,
    shard_index: int,
    workers: int,
    aws_profile: str | None,
    expected_shard_plan: dict[str, Any],
    execution_plan_sha256: str,
) -> dict[str, Any]:
    validate_source_inventory(inventory)
    materialize_annotations(
        inventory=inventory,
        ego4d_root=ego4d_root,
        aws_profile=aws_profile,
    )
    candidates, candidate_inventory = load_candidates(ego4d_root)
    selected = select_full_shard(
        candidates,
        shard_count=shard_count,
        shard_index=shard_index,
    )
    plan = shard_plan(
        candidates,
        commit=commit,
        source_inventory_sha256=inventory["inventory_sha256"],
        execution_id=execution_id,
        shard_count=shard_count,
        shard_index=shard_index,
        workers=workers,
    )
    if plan != expected_shard_plan:
        raise ValueError("runtime Full shard differs from the sealed execution plan")
    if not HEX_64.fullmatch(execution_plan_sha256):
        raise ValueError("sealed Full execution plan digest is invalid")
    source_objects = source_object_map(inventory)
    grouped: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in selected:
        grouped[candidate.clip_uid].append(candidate)
    missing = sorted(
        clip_uid
        for clip_uid in grouped
        if f"clips/{clip_uid}.mp4" not in source_objects
    )
    if missing:
        raise ValueError(f"source inventory lacks {len(missing)} Full shard clips")

    output_root.mkdir(parents=True, exist_ok=True)
    frame_cache.mkdir(parents=True, exist_ok=True)
    clip_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _process_clip,
                candidates=tuple(grouped[clip_uid]),
                source_item=source_objects[f"clips/{clip_uid}.mp4"],
                ego4d_root=str(ego4d_root),
                frame_cache=str(frame_cache),
                output_root=str(output_root),
                commit=commit,
                aws_profile=aws_profile,
            ): clip_uid
            for clip_uid in sorted(grouped)
        }
        for future in as_completed(futures):
            clip_results.append(future.result())
    clip_results.sort(key=lambda item: item["clip_uid"])
    sample_audits = sorted(
        (
            sample
            for clip in clip_results
            for sample in clip["sample_audits"]
        ),
        key=lambda item: item["sample_id"],
    )
    object_records = sorted(
        (record for clip in clip_results for record in clip["objects"]),
        key=lambda item: item["key"],
    )
    if len(sample_audits) != len(selected) or len(object_records) != len(selected) * 4:
        raise ValueError("Full shard result count differs from its deterministic plan")
    audit: dict[str, Any] = {
        "schema": SHARD_AUDIT_SCHEMA,
        "status": "PASS",
        "pipeline_commit": commit,
        "execution_id": execution_id,
        "source_inventory_sha256": inventory["inventory_sha256"],
        "final_prefix": FINAL_PREFIX,
        "assignment": ASSIGNMENT,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "workers": workers,
        "execution_plan_sha256": execution_plan_sha256,
        "plan_sha256": plan["plan_sha256"],
        "candidate_inventory": candidate_inventory,
        "sample_count": len(sample_audits),
        "object_count": len(object_records),
        "bytes": sum(item["bytes"] for item in object_records),
        "generated_sample_count": sum(
            item["generated_sample_count"] for item in clip_results
        ),
        "skipped_sample_count": sum(
            item["skipped_sample_count"] for item in clip_results
        ),
        "clip_results": [
            {
                key: value
                for key, value in item.items()
                if key not in {"sample_audits", "objects"}
            }
            for item in clip_results
        ],
        "sample_audits": sample_audits,
        "objects": object_records,
        "audit_sha256": "",
    }
    audit["audit_sha256"] = canonical_digest(audit, "audit_sha256")
    return audit


def validate_shard_audit(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("schema") != SHARD_AUDIT_SCHEMA or value.get("status") != "PASS":
        raise ValueError("Full shard audit schema/status is invalid")
    if canonical_digest(value, "audit_sha256") != value.get("audit_sha256"):
        raise ValueError("Full shard audit digest is invalid")
    if value.get("final_prefix") != FINAL_PREFIX or value.get("assignment") != ASSIGNMENT:
        raise ValueError("Full shard audit publication identity is invalid")
    if value.get("object_count") != value.get("sample_count") * 4:
        raise ValueError("Full shard audit does not have four objects per sample")
    if not HEX_64.fullmatch(str(value.get("execution_plan_sha256", ""))):
        raise ValueError("Full shard execution plan digest is invalid")
    if not HEX_64.fullmatch(str(value.get("plan_sha256", ""))):
        raise ValueError("Full shard plan digest is invalid")
    if len(value.get("sample_audits", [])) != value.get("sample_count"):
        raise ValueError("Full shard sample audit count is invalid")
    if len(value.get("objects", [])) != value.get("object_count"):
        raise ValueError("Full shard object record count is invalid")
    if (
        value.get("generated_sample_count", 0)
        + value.get("skipped_sample_count", 0)
        != value.get("sample_count")
    ):
        raise ValueError("Full shard generation disposition count is invalid")
    if value.get("bytes") != sum(item.get("bytes", 0) for item in value["objects"]):
        raise ValueError("Full shard byte count is invalid")
    for item in value["objects"]:
        if (
            not isinstance(item.get("key"), str)
            or not item["key"]
            or not isinstance(item.get("bytes"), int)
            or isinstance(item["bytes"], bool)
            or item["bytes"] <= 0
            or not HEX_64.fullmatch(str(item.get("sha256", "")))
            or not isinstance(item.get("version_id"), str)
            or not item["version_id"]
            or item.get("disposition") not in {"uploaded", "skipped-identical"}
        ):
            raise ValueError("Full shard object record is invalid")
    return value


def merge_shard_audits(
    audits: Sequence[dict[str, Any]],
    *,
    candidates: Sequence[Candidate],
    execution_plan: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not audits:
        raise ValueError("at least one Full shard audit is required")
    if (
        execution_plan.get("schema") != EXECUTION_PLAN_SCHEMA
        or execution_plan.get("status") != "PLANNED"
        or canonical_digest(execution_plan, "plan_sha256")
        != execution_plan.get("plan_sha256")
    ):
        raise ValueError("sealed Full execution plan is invalid")
    validated = [validate_shard_audit(audit) for audit in audits]
    shard_counts = {int(audit["shard_count"]) for audit in validated}
    if len(shard_counts) != 1:
        raise ValueError("Full shard audits disagree on shard_count")
    shard_count = shard_counts.pop()
    if len(validated) != shard_count:
        raise ValueError("Full shard audit set is incomplete")
    by_index = {int(audit["shard_index"]): audit for audit in validated}
    if sorted(by_index) != list(range(shard_count)):
        raise ValueError("Full shard indices are incomplete or duplicated")
    if (
        execution_plan.get("shard_count") != shard_count
        or execution_plan.get("execution_id") != validated[0]["execution_id"]
        or execution_plan.get("source_inventory_sha256")
        != validated[0]["source_inventory_sha256"]
        or execution_plan.get("pipeline_commit") != validated[0]["pipeline_commit"]
        or execution_plan.get("plan_sha256")
        != validated[0]["execution_plan_sha256"]
    ):
        raise ValueError("Full shard audits differ from the sealed execution plan")
    recorded_shards = execution_plan.get("shards")
    if not isinstance(recorded_shards, list) or len(recorded_shards) != shard_count:
        raise ValueError("sealed Full execution plan has an invalid shard set")
    for index, audit in by_index.items():
        recorded = recorded_shards[index]
        if (
            audit["plan_sha256"] != recorded.get("plan_sha256")
            or audit["workers"] != recorded.get("workers")
            or audit["sample_count"] != recorded.get("candidate_count")
        ):
            raise ValueError("Full shard audit differs from its sealed shard plan")
    for field in (
        "pipeline_commit",
        "execution_id",
        "source_inventory_sha256",
        "execution_plan_sha256",
        "final_prefix",
        "assignment",
    ):
        if len({audit[field] for audit in validated}) != 1:
            raise ValueError(f"Full shard audits disagree on {field}")

    sample_audits = sorted(
        (sample for audit in validated for sample in audit["sample_audits"]),
        key=lambda item: item["sample_id"],
    )
    expected_ids = [candidate.sample_id for candidate in candidates]
    observed_ids = [sample["sample_id"] for sample in sample_audits]
    if observed_ids != expected_ids:
        raise ValueError("Full shard audits do not cover the complete candidate order")
    if len(set(observed_ids)) != len(observed_ids):
        raise ValueError("Full shard audits repeat sample IDs")

    objects = sorted(
        (record for audit in validated for record in audit["objects"]),
        key=lambda item: item["key"],
    )
    if len(objects) != len(candidates) * 4:
        raise ValueError("merged Full object count is invalid")
    keys = [record["key"] for record in objects]
    if len(set(keys)) != len(keys):
        raise ValueError("merged Full inventory repeats S3 keys")
    expected_key_set = {
        f"{parse_s3_uri(FINAL_PREFIX)[1].rstrip('/')}/{candidate.sample_id}/{name}"
        for candidate in candidates
        for name in CANONICAL_FILES
    }
    if set(keys) != expected_key_set:
        raise ValueError("merged Full inventory key set is invalid")
    if any(not HEX_64.fullmatch(str(item.get("sha256", ""))) for item in objects):
        raise ValueError("merged Full inventory has an invalid SHA-256")
    if any(not isinstance(item.get("version_id"), str) for item in objects):
        raise ValueError("merged Full inventory has an invalid VersionId")

    result: dict[str, Any] = {
        "schema": MERGED_AUDIT_SCHEMA,
        "status": "PASS",
        "pipeline_commit": validated[0]["pipeline_commit"],
        "execution_id": validated[0]["execution_id"],
        "source_inventory_sha256": validated[0]["source_inventory_sha256"],
        "execution_plan_sha256": validated[0]["execution_plan_sha256"],
        "final_prefix": FINAL_PREFIX,
        "assignment": ASSIGNMENT,
        "shard_count": shard_count,
        "sample_count": len(sample_audits),
        "object_count": len(objects),
        "bytes": sum(item["bytes"] for item in objects),
        "generated_sample_count": sum(
            int(audit["generated_sample_count"]) for audit in validated
        ),
        "skipped_sample_count": sum(
            int(audit["skipped_sample_count"]) for audit in validated
        ),
        "shard_audit_sha256": [by_index[index]["audit_sha256"] for index in range(shard_count)],
        "sample_audits": sample_audits,
        "objects": objects,
        "baseline_inventory_sha256": None,
        "inventory_sha256": "",
    }
    if baseline is not None:
        validate_merged_audit(baseline)
        for field in (
            "pipeline_commit",
            "execution_id",
            "source_inventory_sha256",
            "execution_plan_sha256",
            "final_prefix",
            "assignment",
            "shard_count",
            "sample_count",
            "object_count",
        ):
            if result[field] != baseline[field]:
                raise ValueError(f"Full resume baseline differs on {field}")
        baseline_by_key = {item["key"]: item for item in baseline["objects"]}
        if set(baseline_by_key) != set(keys):
            raise ValueError("Full resume key set differs from the baseline")
        for item in objects:
            previous = baseline_by_key.get(item["key"])
            if previous is None or any(
                item[field] != previous[field]
                for field in ("bytes", "sha256", "version_id")
            ):
                raise ValueError("Full resume inventory differs from the baseline")
            if item.get("disposition") != "skipped-identical":
                raise ValueError("Full resume attempted a new object write")
        if result["generated_sample_count"] != 0:
            raise ValueError("Full resume generated local samples unexpectedly")
        result["baseline_inventory_sha256"] = baseline["inventory_sha256"]
    result["inventory_sha256"] = canonical_digest(result, "inventory_sha256")
    return result


def validate_merged_audit(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("schema") != MERGED_AUDIT_SCHEMA or value.get("status") != "PASS":
        raise ValueError("merged Full audit schema/status is invalid")
    if canonical_digest(value, "inventory_sha256") != value.get("inventory_sha256"):
        raise ValueError("merged Full inventory digest is invalid")
    if value.get("object_count") != value.get("sample_count") * 4:
        raise ValueError("merged Full audit does not have four objects per sample")
    if not HEX_64.fullmatch(str(value.get("execution_plan_sha256", ""))):
        raise ValueError("merged Full execution plan digest is invalid")
    return value
