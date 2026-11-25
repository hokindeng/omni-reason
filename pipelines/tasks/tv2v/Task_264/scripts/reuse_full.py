#!/usr/bin/env python3
"""Reuse an exact archived Task 264 Full without re-encoding its videos.

The workflow is deliberately split into three fail-closed phases:

1. ``build-plan`` seals the legacy disposition and per-object receipts.
2. ``prepare`` binds those receipts to a trusted Final repair audit and rewrites
   every Metadata 1.2 record locally with the current clean commit.
3. ``execute`` performs create-only server-side copies for unchanged media and
   uploads only the newly written metadata and receipts.

No phase archives or removes Final objects.  The normal Workflow 3.5 collision
repair remains the only authority for that operation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import mimetypes
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_ID = "Task_264"
TASK_NAME = "robot_masked_action_visualization"
PLAN_SCHEMA = "task264-full-reuse-plan/1"
PREPARED_SCHEMA = "task264-full-reuse-prepared/1"
LEGACY_RUN_SCHEMA = "task264-full-run-identity/1"
DISPOSITION_SCHEMA = "task264-full-disposition-manifest/1"
SAMPLE_RECEIPT_SCHEMA = "task264-full-sample-receipt/1"
EXCLUSION_RECEIPT_SCHEMA = "task264-full-exclusion-receipt/1"
REPAIR_AUDIT_SCHEMA = "tv2v-final-repair-audit/1"
CANONICAL_NAMES = (
    "input_video.mp4",
    "prompt.txt",
    "target_video.mp4",
    "metadata.json",
)
REUSED_NAMES = ("input_video.mp4", "prompt.txt", "target_video.mp4")

sys.path.insert(0, str(TASK_ROOT))
from core.base import resolve_clean_commit, validate_metadata  # noqa: E402
from package_validation import PROMPT  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(value: dict[str, Any], field: str) -> str:
    payload = dict(value)
    payload.pop(field, None)
    rendered = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def repair_record_digest(value: dict[str, Any], field: str) -> str:
    """Match tools/tv2v_final_repair.py's signed-record convention."""
    payload = dict(value)
    payload[field] = None
    rendered = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: dict[str, Any], *, sort_keys: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def s3parts(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def aws_json(args: list[str]) -> dict[str, Any]:
    result = subprocess.run(
        ["aws", *args, "--region", "us-east-2", "--output", "json"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(result.stdout or "{}")


def head_optional(
    bucket: str, key: str, *, version_id: str | None = None
) -> dict[str, Any] | None:
    command = [
        "aws",
        "s3api",
        "head-object",
        "--bucket",
        bucket,
        "--key",
        key,
        "--region",
        "us-east-2",
        "--output",
        "json",
    ]
    if version_id is not None:
        command.extend(["--version-id", version_id])
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if result.returncode == 0:
        return json.loads(result.stdout)
    if any(token in result.stderr for token in ("404", "Not Found", "NoSuchKey")):
        return None
    raise RuntimeError(f"head-object failed s3://{bucket}/{key}: {result.stderr.strip()}")


def observed_object(key: str, head: dict[str, Any]) -> dict[str, Any]:
    version_id = head.get("VersionId")
    digest = head.get("Metadata", {}).get("sha256")
    if not isinstance(version_id, str) or not version_id:
        raise RuntimeError(f"unversioned object: {key}")
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError(f"object is missing SHA-256 metadata: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": str(head["ETag"]).strip('"'),
        "bytes": int(head["ContentLength"]),
        "sha256": digest,
    }


def verify_expected_object(
    expected: dict[str, Any], bucket: str, key: str, version_id: str
) -> dict[str, Any]:
    head = head_optional(bucket, key, version_id=version_id)
    if head is None:
        raise RuntimeError(f"missing exact source object s3://{bucket}/{key}")
    observed = observed_object(key, head)
    for field in ("bytes", "etag", "sha256"):
        if observed[field] != expected[field]:
            raise RuntimeError(f"source {field} drift: s3://{bucket}/{key}")
    return observed


def get_exact(bucket: str, key: str, version_id: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "aws",
            "s3api",
            "get-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--version-id",
            version_id,
            "--region",
            "us-east-2",
            str(output),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def verify_destination(
    bucket: str, key: str, expected_sha256: str, expected_bytes: int
) -> dict[str, Any] | None:
    head = head_optional(bucket, key)
    if head is None:
        return None
    observed = observed_object(key, head)
    if (
        observed["sha256"] != expected_sha256
        or observed["bytes"] != expected_bytes
    ):
        raise RuntimeError(f"destination collision: s3://{bucket}/{key}")
    return observed


def copy_create_only(
    *,
    source_bucket: str,
    source_key: str,
    source_version_id: str,
    destination_bucket: str,
    destination_key: str,
    expected_sha256: str,
    expected_bytes: int,
) -> dict[str, Any]:
    existing = verify_destination(
        destination_bucket, destination_key, expected_sha256, expected_bytes
    )
    if existing is not None:
        return existing
    source = (
        urllib.parse.quote(f"{source_bucket}/{source_key}", safe="/")
        + "?versionId="
        + urllib.parse.quote(source_version_id, safe="")
    )
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "copy-object",
            "--bucket",
            destination_bucket,
            "--key",
            destination_key,
            "--copy-source",
            source,
            "--if-none-match",
            "*",
            "--metadata-directive",
            "COPY",
            "--server-side-encryption",
            "AES256",
            "--region",
            "us-east-2",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode and "PreconditionFailed" not in result.stderr:
        raise RuntimeError(
            f"copy-object failed s3://{destination_bucket}/{destination_key}: "
            f"{result.stderr.strip()}"
        )
    observed = verify_destination(
        destination_bucket, destination_key, expected_sha256, expected_bytes
    )
    if observed is None:
        raise RuntimeError(f"copy result disappeared: {destination_key}")
    return observed


def put_create_only(path: Path, bucket: str, key: str) -> dict[str, Any]:
    digest = sha256(path)
    size = path.stat().st_size
    existing = verify_destination(bucket, key, digest, size)
    if existing is not None:
        return existing
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--body",
            str(path),
            "--if-none-match",
            "*",
            "--metadata",
            f"sha256={digest}",
            "--content-type",
            content_type,
            "--server-side-encryption",
            "AES256",
            "--checksum-algorithm",
            "SHA256",
            "--region",
            "us-east-2",
            "--output",
            "json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode and "PreconditionFailed" not in result.stderr:
        raise RuntimeError(f"put-object failed s3://{bucket}/{key}: {result.stderr.strip()}")
    observed = verify_destination(bucket, key, digest, size)
    if observed is None:
        raise RuntimeError(f"put result disappeared: {key}")
    return observed


def sample_id(index: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"


def is_machine_exclusion(receipt: dict[str, Any]) -> bool:
    return receipt.get("proxy_tier") != "proxy_pass" or bool(receipt.get("flags"))


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def validate_object_identity(item: dict[str, Any], label: str) -> None:
    if not all(
        isinstance(item.get(field), expected)
        for field, expected in (
            ("key", str),
            ("version_id", str),
            ("etag", str),
            ("bytes", int),
            ("sha256", str),
        )
    ) or len(item["sha256"]) != 64:
        raise RuntimeError(f"legacy object identity malformed: {label}")


def validate_receipt_objects(
    receipt: dict[str, Any], identifier: str, canonical_prefix: str
) -> None:
    objects = receipt.get("canonical_objects")
    if not isinstance(objects, list) or len(objects) != 4:
        raise RuntimeError(f"legacy canonical object count drift: {identifier}")
    by_name = {Path(item.get("key", "")).name: item for item in objects}
    if set(by_name) != set(CANONICAL_NAMES):
        raise RuntimeError(f"legacy canonical filenames drift: {identifier}")
    for name, item in by_name.items():
        validate_object_identity(item, f"{identifier}/{name}")
        expected_key = f"{canonical_prefix}samples/{identifier}/{name}"
        if item["key"] != expected_key:
            raise RuntimeError(f"legacy canonical key drift: {identifier}/{name}")


def validate_quality_objects(
    receipt: dict[str, Any], identifier: str, quality_prefix: str
) -> None:
    objects = receipt.get("quality_objects")
    if not isinstance(objects, list) or not objects:
        raise RuntimeError(f"legacy quality evidence missing: {identifier}")
    expected_prefix = f"{quality_prefix}quality/{identifier}/"
    for item in objects:
        validate_object_identity(item, f"{identifier}/quality")
        if not item["key"].startswith(expected_prefix):
            raise RuntimeError(f"legacy quality key drift: {identifier}")


def build_plan(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise RuntimeError(f"no-overwrite plan collision: {args.output}")
    planning_commit = resolve_clean_commit(args.repository_root)
    selection = load_json(args.selection)
    episodes = selection.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != 3884:
        raise RuntimeError("unexpected Full selection contract")
    run_identity_path = args.legacy_run_root / "run-identity.json"
    disposition_path = args.legacy_run_root / "package" / "disposition-manifest.json"
    run_identity = load_json(run_identity_path)
    disposition = load_json(disposition_path)
    legacy_commit = run_identity.get("producing_commit")
    canonical_bucket, canonical_prefix = s3parts(args.canonical_source_prefix)
    quality_bucket, quality_prefix = s3parts(args.quality_source_prefix)
    expected_canonical_prefix = (
        "final/taxonomy/Task_264_robot_masked_action_visualization/"
    )
    expected_quality_prefix = (
        "evidence/Task_264_robot_masked_action_visualization/"
        f"full-{str(legacy_commit)[:8]}/"
    )
    if (
        canonical_bucket != "__OMNI_TV2V_BUCKET__"
        or canonical_prefix.rstrip("/") + "/" != expected_canonical_prefix
        or quality_bucket != "__OMNI_RV2V_BUCKET__"
        or quality_prefix.rstrip("/") + "/" != expected_quality_prefix
    ):
        raise RuntimeError("reuse prefixes must use the approved task buckets")
    canonical_prefix = canonical_prefix.rstrip("/") + "/"
    quality_prefix = quality_prefix.rstrip("/") + "/"
    if (
        run_identity.get("schema_version") != LEGACY_RUN_SCHEMA
        or run_identity.get("selection_sha256") != sha256(args.selection)
        or not isinstance(legacy_commit, str)
        or len(legacy_commit) != 40
    ):
        raise RuntimeError("legacy run identity drift")
    entries = disposition.get("entries")
    if (
        disposition.get("schema_version") != DISPOSITION_SCHEMA
        or disposition.get("state") != "complete"
        or disposition.get("producing_commit") != legacy_commit
        or disposition.get("selection_sha256") != sha256(args.selection)
        or not isinstance(entries, list)
        or len(entries) != len(episodes)
    ):
        raise RuntimeError("legacy disposition manifest drift")
    sealed_entries: list[dict[str, Any]] = []
    delivered = 0
    excluded = 0
    for index, (episode, entry) in enumerate(zip(episodes, entries, strict=True)):
        identifier = sample_id(index)
        if (
            entry.get("selection_index") != index
            or entry.get("sample_id") != identifier
            or entry.get("source_episode_id") != episode.get("episode_id")
            or entry.get("disposition")
            not in {"delivered", "excluded_machine_quality"}
        ):
            raise RuntimeError(f"legacy disposition identity drift: {identifier}")
        folder = "receipts" if entry["disposition"] == "delivered" else "exclusions"
        receipt_path = args.legacy_run_root / "package" / folder / f"{identifier}.json"
        if sha256(receipt_path) != entry.get("receipt_sha256"):
            raise RuntimeError(f"legacy receipt digest drift: {identifier}")
        receipt = load_json(receipt_path)
        if (
            receipt.get("sample_id") != identifier
            or receipt.get("producing_commit") != legacy_commit
        ):
            raise RuntimeError(f"legacy receipt identity drift: {identifier}")
        if entry["disposition"] == "delivered":
            if (
                receipt.get("schema_version") != SAMPLE_RECEIPT_SCHEMA
                or receipt.get("proxy_tier") != "proxy_pass"
                or receipt.get("flags")
            ):
                raise RuntimeError(f"legacy delivered receipt drift: {identifier}")
            validate_receipt_objects(receipt, identifier, canonical_prefix)
            prompt_object = next(
                item
                for item in receipt["canonical_objects"]
                if Path(item["key"]).name == "prompt.txt"
            )
            expected_prompt = (PROMPT + "\n").encode("utf-8")
            if (
                prompt_object["bytes"] != len(expected_prompt)
                or prompt_object["sha256"]
                != hashlib.sha256(expected_prompt).hexdigest()
            ):
                raise RuntimeError(f"legacy Prompt object drift: {identifier}")
            delivered += 1
        else:
            if (
                receipt.get("schema_version") != EXCLUSION_RECEIPT_SCHEMA
                or receipt.get("disposition") != "excluded_machine_quality"
                or receipt.get("selection_index") != index
                or receipt.get("source_episode_id") != episode.get("episode_id")
                or not is_machine_exclusion(receipt)
            ):
                raise RuntimeError(f"legacy exclusion receipt drift: {identifier}")
            excluded += 1
        validate_quality_objects(receipt, identifier, quality_prefix)
        sealed_entries.append(
            {
                "selection_index": index,
                "sample_id": identifier,
                "source_episode_id": episode["episode_id"],
                "disposition": entry["disposition"],
                "legacy_receipt_sha256": entry["receipt_sha256"],
                "legacy_receipt": receipt,
            }
        )
    if (
        delivered != disposition.get("delivered_count")
        or excluded != disposition.get("excluded_count")
        or delivered + excluded != len(episodes)
    ):
        raise RuntimeError("legacy disposition totals drift")
    plan = {
        "schema_version": PLAN_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "planning_commit": planning_commit,
        "legacy_generation_commit": legacy_commit,
        "canonical_source_prefix": args.canonical_source_prefix.rstrip("/") + "/",
        "quality_source_prefix": args.quality_source_prefix.rstrip("/") + "/",
        "selection_sha256": sha256(args.selection),
        "legacy_run_identity_sha256": sha256(run_identity_path),
        "legacy_disposition_sha256": sha256(disposition_path),
        "candidate_count": len(episodes),
        "delivered_count": delivered,
        "excluded_count": excluded,
        "entries": sealed_entries,
        "plan_digest": "",
    }
    plan["plan_digest"] = canonical_digest(plan, "plan_digest")
    atomic_json(args.output, plan)
    print(
        json.dumps(
            {
                "status": "REUSE_PLAN_SEALED",
                "plan_digest": plan["plan_digest"],
                "delivered": delivered,
                "excluded": excluded,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


def load_plan(path: Path) -> dict[str, Any]:
    plan = load_json(path)
    if (
        plan.get("schema_version") != PLAN_SCHEMA
        or plan.get("task") != {"id": TASK_ID, "name": TASK_NAME}
        or plan.get("plan_digest") != canonical_digest(plan, "plan_digest")
    ):
        raise RuntimeError("reuse plan identity or digest drift")
    entries = plan.get("entries")
    if (
        not isinstance(entries, list)
        or len(entries) != plan.get("candidate_count")
        or len(entries) != 3884
    ):
        raise RuntimeError("reuse plan entry coverage drift")
    return plan


def load_repair_audit(path: Path) -> dict[str, Any]:
    audit = load_json(path)
    if (
        audit.get("schema_version") != REPAIR_AUDIT_SCHEMA
        or audit.get("workflow") != "engineering-workflow/3.5.0"
        or audit.get("task") != {"id": TASK_ID, "name": TASK_NAME}
        or audit.get("archive_verified") is not True
        or audit.get("source_empty") is not True
        or audit.get("permanent_version_deletes") != 0
        or audit.get("audit_digest")
        != repair_record_digest(audit, "audit_digest")
    ):
        raise RuntimeError("Final repair audit is not an exact successful Task 264 audit")
    return audit


def archive_map(plan: dict[str, Any], audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if audit.get("source_prefix") != plan.get("canonical_source_prefix"):
        raise RuntimeError("reuse plan and repair source prefix differ")
    payload = audit.get("payload_objects")
    if not isinstance(payload, list) or len(payload) != audit.get("payload_object_count"):
        raise RuntimeError("repair audit payload coverage drift")
    mapping = {item["relative_key"]: item for item in payload}
    expected: dict[str, dict[str, Any]] = {}
    source_prefix = s3parts(plan["canonical_source_prefix"])[1].rstrip("/") + "/"
    for entry in plan["entries"]:
        if entry["disposition"] != "delivered":
            continue
        for item in entry["legacy_receipt"]["canonical_objects"]:
            key = item["key"]
            if not key.startswith(source_prefix):
                raise RuntimeError(f"legacy receipt source prefix drift: {key}")
            relative = key[len(source_prefix) :]
            repaired = mapping.get(relative)
            if repaired is None:
                raise RuntimeError(f"archive is missing planned object: {relative}")
            if (
                repaired.get("source_version_id") != item["version_id"]
                or repaired.get("size") != item["bytes"]
                or str(repaired.get("etag", "")).strip('"') != item["etag"]
            ):
                raise RuntimeError(f"archive identity differs from reuse plan: {relative}")
            expected[relative] = {**item, **repaired}
    if set(mapping) != set(expected):
        raise RuntimeError("repair audit contains objects outside the exact reusable Full")
    return expected


def validate_legacy_metadata(
    metadata: dict[str, Any], entry: dict[str, Any], episode: dict[str, Any], plan: dict[str, Any]
) -> None:
    identifier = entry["sample_id"]
    validate_metadata(
        metadata,
        sample_id=identifier,
        expected_commit=plan["legacy_generation_commit"],
        require_1_2=True,
        canonical_order=False,
    )
    expected_optional = {
        "selection_index": entry["selection_index"],
        "episode_id": episode["episode_id"],
        "lab": episode["lab"],
        "camera_serial": episode["camera_serial"],
        "camera_role": episode["camera_role"],
        "keep_ranges": episode["keep_ranges"],
    }
    if metadata.get("task") != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    } or metadata.get("source", {}).get("sample_id") != episode["episode_id"]:
        raise RuntimeError(f"legacy metadata task/source drift: {identifier}")
    optional = metadata.get("optional", {})
    if any(optional.get(key) != value for key, value in expected_optional.items()):
        raise RuntimeError(f"legacy metadata selection identity drift: {identifier}")
    if optional.get("prompt_sha256") != hashlib.sha256(PROMPT.encode()).hexdigest():
        raise RuntimeError(f"legacy metadata Prompt drift: {identifier}")
    media = metadata.get("media", {})
    expected_media = {
        "width": 1280,
        "height": 720,
        "fps": 15.0,
        "num_frames": int(episode["frames"]),
    }
    for role in ("input", "target"):
        observed = dict(media.get(role, {}))
        observed.pop("file", None)
        if observed != expected_media:
            raise RuntimeError(f"legacy metadata media drift: {identifier}/{role}")


def transformed_metadata(metadata: dict[str, Any], producing_commit: str) -> dict[str, Any]:
    old_task = metadata["task"]
    old_source = metadata["source"]
    old_media = metadata["media"]

    def canonical_media(role: str) -> dict[str, Any]:
        item = old_media[role]
        return {
            "file": item["file"],
            "width": item["width"],
            "height": item["height"],
            "fps": item["fps"],
            "num_frames": item["num_frames"],
        }

    transformed = {
        "schema_version": metadata["schema_version"],
        "sample_id": metadata["sample_id"],
        "task": {
            "id": old_task["id"],
            "name": old_task["name"],
            "modality": old_task["modality"],
        },
        "source": {
            "dataset": old_source["dataset"],
            "split": old_source["split"],
            "sample_id": old_source["sample_id"],
            "uri": old_source["uri"],
        },
        "media": {
            "input": canonical_media("input"),
            "target": canonical_media("target"),
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": "method-f.1.2",
            "commit": producing_commit,
        },
        "optional": copy.deepcopy(metadata["optional"]),
        "identity": copy.deepcopy(metadata["identity"]),
    }
    validate_metadata(
        transformed,
        sample_id=transformed["sample_id"],
        expected_commit=producing_commit,
        require_1_2=True,
    )
    return transformed


def prepare_one(
    entry: dict[str, Any],
    episode: dict[str, Any],
    plan: dict[str, Any],
    archive: dict[str, dict[str, Any]],
    archive_bucket: str,
    archive_prefix: str,
    prepared_root: Path,
    producing_commit: str,
) -> dict[str, Any]:
    quality_bucket, quality_prefix = s3parts(plan["quality_source_prefix"])
    quality_prefix = quality_prefix.rstrip("/") + "/"
    for item in entry["legacy_receipt"]["quality_objects"]:
        if not item["key"].startswith(quality_prefix):
            raise RuntimeError(f"quality evidence prefix drift: {entry['sample_id']}")
        verify_expected_object(
            item,
            quality_bucket,
            item["key"],
            item["version_id"],
        )
    if entry["disposition"] == "excluded_machine_quality":
        return {
            "selection_index": entry["selection_index"],
            "sample_id": entry["sample_id"],
            "disposition": entry["disposition"],
            "legacy_receipt_sha256": entry["legacy_receipt_sha256"],
        }
    identifier = entry["sample_id"]
    old = {Path(item["key"]).name: item for item in entry["legacy_receipt"]["canonical_objects"]}
    relative = f"samples/{identifier}/metadata.json"
    repaired = archive[relative]
    path = prepared_root / "metadata" / identifier / "metadata.json"
    get_exact(
        archive_bucket,
        archive_prefix + relative,
        repaired["archive_version_id"],
        path,
    )
    if path.stat().st_size != old["metadata.json"]["bytes"] or sha256(path) != old["metadata.json"]["sha256"]:
        raise RuntimeError(f"archived metadata readback drift: {identifier}")
    metadata = load_json(path)
    validate_legacy_metadata(metadata, entry, episode, plan)
    new_metadata = transformed_metadata(metadata, producing_commit)
    atomic_json(path, new_metadata, sort_keys=False)
    return {
        "selection_index": entry["selection_index"],
        "sample_id": identifier,
        "disposition": "delivered",
        "legacy_receipt_sha256": entry["legacy_receipt_sha256"],
        "metadata_relative_path": str(path.relative_to(prepared_root)),
        "metadata_sha256": sha256(path),
        "metadata_bytes": path.stat().st_size,
    }


def prepare(args: argparse.Namespace) -> None:
    if args.prepared_root.exists():
        raise RuntimeError(f"no-overwrite prepared-root collision: {args.prepared_root}")
    producing_commit = resolve_clean_commit(args.repository_root)
    plan = load_plan(args.plan)
    if plan.get("planning_commit") != producing_commit:
        raise RuntimeError("reuse plan is not bound to the current clean commit")
    selection = load_json(args.selection)
    if sha256(args.selection) != plan["selection_sha256"]:
        raise RuntimeError("selection differs from reuse plan")
    episodes = selection["episodes"]
    audit = load_repair_audit(args.repair_audit)
    archived = archive_map(plan, audit)
    archive_bucket, archive_prefix = s3parts(audit["archive_prefix"])
    archive_prefix = archive_prefix.rstrip("/") + "/"
    args.prepared_root.mkdir(parents=True)

    def worker(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        entry, episode = pair
        return prepare_one(
            entry,
            episode,
            plan,
            archived,
            archive_bucket,
            archive_prefix,
            args.prepared_root,
            producing_commit,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        entries = list(executor.map(worker, zip(plan["entries"], episodes, strict=True)))
    prepared = {
        "schema_version": PREPARED_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "producing_commit": producing_commit,
        "reuse_plan_digest": plan["plan_digest"],
        "repair_audit_digest": audit["audit_digest"],
        "archive_prefix": audit["archive_prefix"],
        "candidate_count": len(entries),
        "delivered_count": plan["delivered_count"],
        "excluded_count": plan["excluded_count"],
        "entries": entries,
        "prepared_digest": "",
    }
    prepared["prepared_digest"] = canonical_digest(prepared, "prepared_digest")
    atomic_json(args.prepared_root / "prepared-manifest.json", prepared)
    print(json.dumps({"status": "REUSE_PREPARED", "prepared_digest": prepared["prepared_digest"], "producing_commit": producing_commit}, sort_keys=True))


def load_prepared(root: Path, plan: dict[str, Any], audit: dict[str, Any], commit: str) -> dict[str, Any]:
    prepared = load_json(root / "prepared-manifest.json")
    if (
        prepared.get("schema_version") != PREPARED_SCHEMA
        or prepared.get("producing_commit") != commit
        or prepared.get("reuse_plan_digest") != plan["plan_digest"]
        or prepared.get("repair_audit_digest") != audit["audit_digest"]
        or prepared.get("archive_prefix") != audit["archive_prefix"]
        or prepared.get("prepared_digest") != canonical_digest(prepared, "prepared_digest")
    ):
        raise RuntimeError("prepared reuse manifest identity drift")
    for item in prepared["entries"]:
        if item["disposition"] != "delivered":
            continue
        path = root / item["metadata_relative_path"]
        if path.stat().st_size != item["metadata_bytes"] or sha256(path) != item["metadata_sha256"]:
            raise RuntimeError(f"prepared metadata drift: {item['sample_id']}")
    return prepared


def execute(args: argparse.Namespace) -> None:
    producing_commit = resolve_clean_commit(args.repository_root)
    plan = load_plan(args.plan)
    if plan.get("planning_commit") != producing_commit:
        raise RuntimeError("reuse plan is not bound to the current clean commit")
    audit = load_repair_audit(args.repair_audit)
    archived = archive_map(plan, audit)
    prepared = load_prepared(args.prepared_root, plan, audit, producing_commit)
    if args.run_root.exists():
        identity = load_json(args.run_root / "run-identity.json")
        if identity.get("producing_commit") != producing_commit or identity.get("reuse_plan_digest") != plan["plan_digest"] or identity.get("prepared_digest") != prepared["prepared_digest"]:
            raise RuntimeError("reuse run-root identity drift")
    else:
        args.run_root.mkdir(parents=True)
        atomic_json(
            args.run_root / "run-identity.json",
            {
                "schema_version": "task264-full-reuse-run-identity/1",
                "producing_commit": producing_commit,
                "reuse_plan_digest": plan["plan_digest"],
                "prepared_digest": prepared["prepared_digest"],
                "repair_audit_digest": audit["audit_digest"],
            },
        )
    destination_bucket, destination_prefix = s3parts(args.destination_prefix)
    destination_prefix = destination_prefix.rstrip("/") + "/"
    expected_destination = s3parts(plan["canonical_source_prefix"])
    if (destination_bucket, destination_prefix) != (
        expected_destination[0],
        expected_destination[1].rstrip("/") + "/",
    ):
        raise RuntimeError("reuse destination is not the exact canonical Final prefix")
    archive_bucket, archive_prefix = s3parts(audit["archive_prefix"])
    archive_prefix = archive_prefix.rstrip("/") + "/"
    if archive_bucket != "__OMNI_TV2V_BUCKET__":
        raise RuntimeError("repair archive is outside the canonical data bucket")
    durable_bucket, durable_prefix = s3parts(args.durable_prefix)
    durable_prefix = durable_prefix.rstrip("/") + "/"
    approved_durable_stem = (
        "evidence/Task_264_robot_masked_action_visualization/full-reused-"
        + producing_commit
        + "/"
    )
    if durable_bucket != "__OMNI_RV2V_BUCKET__" or durable_prefix != approved_durable_stem:
        raise RuntimeError("reuse durable prefix is not exact for the current commit")
    prepared_by_id = {item["sample_id"]: item for item in prepared["entries"]}

    def reuse_one(entry: dict[str, Any]) -> dict[str, Any]:
        index = entry["selection_index"]
        identifier = entry["sample_id"]
        receipt_dir = "receipts" if entry["disposition"] == "delivered" else "exclusions"
        receipt_path = args.run_root / "package" / receipt_dir / f"{identifier}.json"
        if entry["disposition"] == "delivered":
            old_by_name = {Path(item["key"]).name: item for item in entry["legacy_receipt"]["canonical_objects"]}
            canonical_objects = []
            for name in REUSED_NAMES:
                relative = f"samples/{identifier}/{name}"
                source = archived[relative]
                canonical_objects.append(
                    copy_create_only(
                        source_bucket=archive_bucket,
                        source_key=archive_prefix + relative,
                        source_version_id=source["archive_version_id"],
                        destination_bucket=destination_bucket,
                        destination_key=destination_prefix + relative,
                        expected_sha256=old_by_name[name]["sha256"],
                        expected_bytes=old_by_name[name]["bytes"],
                    )
                )
            prepared_entry = prepared_by_id[identifier]
            metadata_path = args.prepared_root / prepared_entry["metadata_relative_path"]
            canonical_objects.append(
                put_create_only(
                    metadata_path,
                    destination_bucket,
                    destination_prefix + f"samples/{identifier}/metadata.json",
                )
            )
            receipt = {
                "schema_version": SAMPLE_RECEIPT_SCHEMA,
                "sample_id": identifier,
                "producing_commit": producing_commit,
                "proxy_tier": "proxy_pass",
                "flags": [],
                "canonical_objects": canonical_objects,
                "quality_objects": entry["legacy_receipt"].get("quality_objects", []),
                "reuse": {
                    "schema_version": "task264-verified-media-reuse/1",
                    "legacy_generation_commit": plan["legacy_generation_commit"],
                    "reuse_plan_digest": plan["plan_digest"],
                    "repair_audit_digest": audit["audit_digest"],
                    "byte_identical_files": list(REUSED_NAMES),
                    "rewritten_files": ["metadata.json"],
                },
            }
        else:
            receipt = copy.deepcopy(entry["legacy_receipt"])
            receipt["producing_commit"] = producing_commit
            receipt["reuse"] = {
                "schema_version": "task264-verified-exclusion-reuse/1",
                "legacy_generation_commit": plan["legacy_generation_commit"],
                "reuse_plan_digest": plan["plan_digest"],
                "repair_audit_digest": audit["audit_digest"],
                "quality_objects_unchanged": True,
            }
        rendered = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if receipt_path.exists():
            if receipt_path.read_text(encoding="utf-8") != rendered:
                raise RuntimeError(f"reuse receipt drift: {identifier}")
        else:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(rendered, encoding="utf-8")
        receipt_digest = sha256(receipt_path)
        put_create_only(
            receipt_path,
            durable_bucket,
            durable_prefix + f"{receipt_dir}/{identifier}-{receipt_digest[:16]}.json",
        )
        print(json.dumps({"event": "sample_reused", "index": index, "sample_id": identifier, "disposition": entry["disposition"]}), flush=True)
        return {
            "selection_index": index,
            "sample_id": identifier,
            "source_episode_id": entry["source_episode_id"],
            "disposition": entry["disposition"],
            "receipt_sha256": receipt_digest,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        new_entries = list(executor.map(reuse_one, plan["entries"]))
    manifest = {
        "schema_version": DISPOSITION_SCHEMA,
        "state": "complete",
        "producing_commit": producing_commit,
        "selection_sha256": plan["selection_sha256"],
        "candidate_count": plan["candidate_count"],
        "delivered_count": plan["delivered_count"],
        "excluded_count": plan["excluded_count"],
        "reuse_plan_digest": plan["plan_digest"],
        "repair_audit_digest": audit["audit_digest"],
        "entries": new_entries,
    }
    manifest_path = args.run_root / "package" / "disposition-manifest.json"
    atomic_json(manifest_path, manifest)
    manifest_digest = sha256(manifest_path)
    put_create_only(
        manifest_path,
        durable_bucket,
        durable_prefix + f"manifests/disposition-{manifest_digest[:16]}.json",
    )
    print(json.dumps({"status": "REUSE_COMPLETE", "candidate_count": plan["candidate_count"], "delivered_count": plan["delivered_count"], "excluded_count": plan["excluded_count"], "reuse_plan_digest": plan["plan_digest"], "disposition_sha256": manifest_digest}, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-plan")
    build.add_argument("--selection", type=Path, required=True)
    build.add_argument("--legacy-run-root", type=Path, required=True)
    build.add_argument("--canonical-source-prefix", required=True)
    build.add_argument("--quality-source-prefix", required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    build.set_defaults(handler=build_plan)
    prep = sub.add_parser("prepare")
    prep.add_argument("--plan", type=Path, required=True)
    prep.add_argument("--selection", type=Path, required=True)
    prep.add_argument("--repair-audit", type=Path, required=True)
    prep.add_argument("--prepared-root", type=Path, required=True)
    prep.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    prep.add_argument("--workers", type=int, default=16)
    prep.set_defaults(handler=prepare)
    apply = sub.add_parser("execute")
    apply.add_argument("--plan", type=Path, required=True)
    apply.add_argument("--repair-audit", type=Path, required=True)
    apply.add_argument("--prepared-root", type=Path, required=True)
    apply.add_argument("--run-root", type=Path, required=True)
    apply.add_argument("--destination-prefix", required=True)
    apply.add_argument("--durable-prefix", required=True)
    apply.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    apply.add_argument("--workers", type=int, default=16)
    apply.set_defaults(handler=execute)
    return ap


def main() -> None:
    args = parser().parse_args()
    if getattr(args, "workers", 1) < 1:
        raise ValueError("workers must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
