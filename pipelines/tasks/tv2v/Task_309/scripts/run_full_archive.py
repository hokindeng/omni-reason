#!/usr/bin/env python3
"""Generate, verify, publish, journal, and evict one Task 309 Full archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_ROOT_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline import PipelineConfig, Task309Pipeline, VidORSource  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_CANDIDATES,
    EXPECTED_SAMPLE_FILES,
    FINAL_S3_PREFIX,
    OFFICIAL_VIDEO_ARCHIVES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.storage import (  # noqa: E402
    canonical_bytes,
    download_versioned_raw,
    parse_s3_uri,
    publish_file_create_once,
    restore_complete_sample,
    s3_client,
)


FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
ENTRYPOINT = f"{TASK_ROOT_RELATIVE}/scripts/run_full_archive.py"
WORKFLOW = "engineering-workflow/3.5.0"


def git_bytes(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
    ).stdout


def task_tree_sha256(commit: str) -> str:
    records: list[dict[str, str]] = []
    for raw in git_bytes(
        "ls-tree",
        "-r",
        "--full-tree",
        "-z",
        commit,
        "--",
        TASK_ROOT_RELATIVE,
    ).split(b"\0"):
        if not raw:
            continue
        header, path = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("Task tree is empty at the Full generation commit")
    return hashlib.sha256(canonical_bytes(records)).hexdigest()


def load_raw_receipt(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.get("receipt_sha256")
    payload = dict(document)
    payload.pop("receipt_sha256", None)
    if (
        document.get("schema") != "task309-raw-source-receipt/1"
        or document.get("status") != "PASS"
        or document.get("scope_complete") is not True
        or document.get("object_count") != 11
        or not isinstance(claimed, str)
        or hashlib.sha256(canonical_bytes(payload)).hexdigest() != claimed
    ):
        raise ValueError("Raw source receipt is incomplete or has an invalid digest")
    prefix = "raw/taxonomy/Task_309_video_object_relation_annotation_data-pipeline/"
    objects: dict[str, dict[str, Any]] = {}
    for item in document.get("objects", []):
        key = item.get("key")
        if not isinstance(key, str) or not key.startswith(prefix):
            raise ValueError("Raw receipt object is outside the exact Task 309 prefix")
        name = key.removeprefix(prefix)
        if not name or "/" in name or name in objects:
            raise ValueError("Raw receipt contains an invalid or duplicate basename")
        if (
            not isinstance(item.get("version_id"), str)
            or not item["version_id"]
            or item.get("full_stream_readback_status") != "PASS"
            or item.get("metadata_sha256") != item.get("full_stream_readback_sha256")
        ):
            raise ValueError(f"Raw receipt object is not version/readback bound: {name}")
        objects[name] = item
    if len(objects) != 11:
        raise ValueError("Raw receipt does not contain exactly eleven objects")
    return document, objects


def load_execution_plan(path: Path) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    claimed = plan.get("plan_sha256")
    payload = dict(plan)
    payload.pop("plan_sha256", None)
    identity = plan.get("generation_identity")
    generation_config = plan.get("generation_config")
    run_id = plan.get("generation_run_id")
    if (
        plan.get("schema") != "task309-full-execution-plan/1"
        or plan.get("workflow") != WORKFLOW
        or plan.get("status") != "PLANNED"
        or plan.get("task") != {"id": TASK_ID, "name": TASK_NAME}
        or plan.get("entrypoint") != ENTRYPOINT
        or plan.get("canonical_final_prefix") != FINAL_S3_PREFIX + "/"
        or plan.get("candidate_count") != EXPECTED_CANDIDATES
        or plan.get("sample_count") != EXPECTED_CANDIDATES
        or plan.get("payload_object_count") != EXPECTED_CANDIDATES * 4
        or not isinstance(claimed, str)
        or hashlib.sha256(canonical_bytes(payload)).hexdigest() != claimed
        or not isinstance(identity, dict)
        or set(identity)
        != {
            "code_commit",
            "task_tree_sha256",
            "dependency_lock_sha256",
            "container_image_digest",
            "source_inventory_sha256",
            "entrypoint",
            "arguments",
            "config_sha256",
            "seed",
            "order",
        }
        or not isinstance(generation_config, dict)
        or identity.get("config_sha256")
        != hashlib.sha256(canonical_bytes(generation_config)).hexdigest()
        or identity.get("code_commit") != plan.get("generation_commit")
        or identity.get("task_tree_sha256") != plan.get("task_tree_sha256")
        or identity.get("dependency_lock_sha256")
        != plan.get("dependency_lock_sha256")
        or identity.get("source_inventory_sha256")
        != plan.get("raw_source_receipt_sha256")
        or identity.get("entrypoint") != ENTRYPOINT
        or not isinstance(run_id, str)
        or hashlib.sha256(canonical_bytes(identity)).hexdigest() != run_id
    ):
        raise ValueError("Full execution plan schema, identity, or digest is invalid")
    return plan


def write_exact(path: Path, document: dict[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite a different Full record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


def crc32_file(path: Path) -> str:
    value = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value = zlib.crc32(block, value)
    return f"{value & 0xFFFFFFFF:08x}"


def ensure_archive_manifest(
    *,
    archive: Path,
    dataset_root: Path,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, Any]:
    manifest_path = dataset_root / "manifests" / f"{archive.name}.json"
    if not manifest_path.exists():
        with zipfile.ZipFile(archive) as source:
            members = sorted(
                item.filename
                for item in source.infolist()
                if not item.is_dir() and item.filename.endswith(".mp4")
            )
        if not members:
            raise ValueError("Official video archive has no MP4 member")
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as stream:
            member_file = Path(stream.name)
            stream.write(members[0] + "\n")
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(TASK_ROOT / "scripts" / "materialize_raw.py"),
                    "--archive",
                    str(archive),
                    "--dataset-root",
                    str(dataset_root),
                    "--expected-bytes",
                    str(expected_bytes),
                    "--expected-sha256",
                    expected_sha256,
                    "--members-file",
                    str(member_file),
                ],
                check=True,
            )
        finally:
            member_file.unlink(missing_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    claimed = manifest.get("manifest_sha256")
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    if (
        manifest.get("archive_name") != archive.name
        or manifest.get("archive_bytes") != expected_bytes
        or manifest.get("archive_sha256") != expected_sha256
        or not isinstance(claimed, str)
        or hashlib.sha256(canonical_bytes(payload)).hexdigest() != claimed
    ):
        raise ValueError("Materialized video-archive manifest differs")
    return manifest


def materialize_candidate_video(
    archive: zipfile.ZipFile,
    *,
    candidate: Any,
    manifest: dict[str, Any],
) -> str:
    member_name = candidate.video_archive_member
    facts = manifest["members"].get(member_name)
    if not isinstance(facts, dict):
        raise ValueError(f"Candidate is absent from archive manifest: {member_name}")
    destination = candidate.video_path
    if destination.exists():
        if (
            not destination.is_file()
            or destination.stat().st_size != facts["bytes"]
            or crc32_file(destination) != facts["crc32"]
        ):
            raise FileExistsError(f"Existing source member differs: {destination}")
        return "SKIPPED_EXACT"
    destination.parent.mkdir(parents=True, exist_ok=True)
    info = archive.getinfo(member_name)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.",
        dir=destination.parent,
        delete=False,
    ) as output:
        temporary = Path(output.name)
        written = 0
        crc = 0
        try:
            with archive.open(info) as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    output.write(block)
                    written += len(block)
                    crc = zlib.crc32(block, crc)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if written != facts["bytes"] or f"{crc & 0xFFFFFFFF:08x}" != facts["crc32"]:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Extracted source member differs: {member_name}")
    try:
        os.link(temporary, destination)
    except FileExistsError as error:
        raise FileExistsError(f"Source materialization race: {destination}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return "CREATED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--journal-root", type=Path, required=True)
    parser.add_argument("--raw-source-receipt", type=Path, required=True)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--archive-name", choices=sorted(OFFICIAL_VIDEO_ARCHIVES), required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--evict-published", action="store_true")
    parser.add_argument("--evict-archive", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.evict_archive and not args.evict_published:
        raise ValueError("evict-archive requires evict-published")
    if (args.evict_archive or args.evict_published) and not args.apply:
        raise ValueError("Local eviction is permitted only during an applied Full run")
    if not FULL_SHA.fullmatch(args.expected_commit):
        raise ValueError("expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("Clean checkout HEAD differs from expected-commit")
    if subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "merge-base", "--is-ancestor", commit, "origin/dev"]
    ).returncode != 0:
        raise ValueError("Pipeline Full generation commit is not contained in origin/dev")
    plan = load_execution_plan(args.execution_plan.resolve())
    raw, raw_objects = load_raw_receipt(args.raw_source_receipt.resolve())
    if (
        plan["generation_commit"] != commit
        or plan["task_tree_sha256"] != task_tree_sha256(commit)
        or plan["raw_source_receipt_sha256"] != raw["receipt_sha256"]
    ):
        raise ValueError("Runtime commit/tree/Raw identity differs from the Full plan")
    archive_plan = next(
        (item for item in plan["archives"] if item["archive_name"] == args.archive_name),
        None,
    )
    if archive_plan is None:
        raise ValueError("Selected archive is absent from the Full plan")
    if not args.apply:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "generation_run_id": plan["generation_run_id"],
                    **archive_plan,
                },
                sort_keys=True,
            )
        )
        return 0

    client = s3_client(args.aws_profile)
    bucket, _ = parse_s3_uri(FINAL_S3_PREFIX)
    if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise ValueError("Final bucket versioning is not enabled")
    raw_item = raw_objects[args.archive_name]
    archive = args.cache_root.resolve() / args.archive_name
    raw_disposition = download_versioned_raw(
        client,
        bucket=raw["aws"]["bucket"],
        key=raw_item["key"],
        version_id=raw_item["version_id"],
        expected_bytes=raw_item["bytes"],
        expected_sha256=raw_item["metadata_sha256"],
        destination=archive,
    )
    dataset_root = args.dataset_root.resolve()
    manifest = ensure_archive_manifest(
        archive=archive,
        dataset_root=dataset_root,
        expected_bytes=raw_item["bytes"],
        expected_sha256=raw_item["metadata_sha256"],
    )
    if (
        manifest["manifest_sha256"] != archive_plan["archive_manifest_sha256"]
        or manifest["member_count"] != archive_plan["archive_member_count"]
    ):
        raise ValueError("Runtime archive manifest differs from the Full plan")
    config = PipelineConfig(
        dataset_root=dataset_root,
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        video_archive_names=(args.archive_name,),
        raw_source_receipt=args.raw_source_receipt.resolve(),
        formal=True,
    )
    source = VidORSource(dataset_root)
    pipeline = Task309Pipeline(config, source)
    candidates = pipeline.candidates()
    if source.inventory_report()["inventory_sha256"] != plan["candidate_inventory_sha256"]:
        raise ValueError("Runtime candidate inventory differs from the Full plan")
    selected = tuple(
        candidate
        for candidate in candidates
        if candidate.video_archive_member in pipeline.archive_by_member
    )
    ordinals = [item.ordinal for item in selected]
    sample_ids = [item.sample_id for item in selected]
    if (
        len(selected) != archive_plan["sample_count"]
        or hashlib.sha256(canonical_bytes(ordinals)).hexdigest()
        != archive_plan["candidate_ordinals_sha256"]
        or hashlib.sha256(canonical_bytes(sample_ids)).hexdigest()
        != archive_plan["sample_ids_sha256"]
    ):
        raise ValueError("Runtime archive candidate assignment differs from the Full plan")

    journal_dir = args.journal_root.resolve() / args.archive_name.removesuffix(".zip")
    journal_dir.mkdir(parents=True, exist_ok=True)
    sample_records = []
    with zipfile.ZipFile(archive) as source_zip:
        for position, candidate in enumerate(selected, start=1):
            materialization = materialize_candidate_video(
                source_zip,
                candidate=candidate,
                manifest=manifest,
            )
            restored = restore_complete_sample(
                client,
                output_root=config.output_root,
                sample_id=candidate.sample_id,
                expected_commit=commit,
            )
            result = pipeline.generate_one(candidate)
            sample = config.output_root / candidate.sample_id
            metadata_document = json.loads(
                (sample / "metadata.json").read_text(encoding="utf-8")
            )
            object_records = []
            dispositions = []
            _, final_root = parse_s3_uri(FINAL_S3_PREFIX)
            object_metadata = {
                "task-id": TASK_ID,
                "sample-id": candidate.sample_id,
                "pipeline-commit": commit,
                "generation-run-id": plan["generation_run_id"],
            }
            for name in sorted(EXPECTED_SAMPLE_FILES):
                record, disposition = publish_file_create_once(
                    client,
                    path=sample / name,
                    key=f"{final_root}/{candidate.sample_id}/{name}",
                    metadata=object_metadata,
                )
                object_records.append(record)
                dispositions.append(disposition)
            sample_record: dict[str, Any] = {
                "schema": "task309-full-sample-publication/1",
                "status": "PASS",
                "generation_run_id": plan["generation_run_id"],
                "generation_commit": commit,
                "raw_source_receipt_sha256": raw["receipt_sha256"],
                "archive_name": args.archive_name,
                "ordinal": candidate.ordinal,
                "sample_id": candidate.sample_id,
                "source_sample_id": candidate.source_sample_id,
                "sample_fingerprint": metadata_document["identity"]["sample_fingerprint"],
                "source_video_sha256": metadata_document["optional"]["source_video"]["sha256"],
                "annotation_sha256": metadata_document["optional"]["annotation"]["sha256"],
                "media_audit_sha256": hashlib.sha256(
                    canonical_bytes(result["media"])
                ).hexdigest(),
                "payload_object_count": len(object_records),
                "payload_bytes": sum(item["bytes"] for item in object_records),
                "objects": object_records,
            }
            sample_record["receipt_sha256"] = hashlib.sha256(
                canonical_bytes(sample_record)
            ).hexdigest()
            write_exact(journal_dir / f"{candidate.sample_id}.json", sample_record)
            sample_records.append(sample_record)
            print(
                f"PASS\t{position}/{len(selected)}\t{candidate.sample_id}\t"
                f"source={materialization}\trestored={restored}\t"
                f"generation={result['status']}\tobjects={','.join(dispositions)}",
                flush=True,
            )
            if args.evict_published:
                shutil.rmtree(sample)
                candidate.video_path.unlink()

    fingerprints = [item["sample_fingerprint"] for item in sample_records]
    sources = [item["source_sample_id"] for item in sample_records]
    expected_journals = {f"{sample_id}.json" for sample_id in sample_ids}
    actual_journals = {path.name for path in journal_dir.iterdir() if path.is_file()}
    if actual_journals != expected_journals:
        raise ValueError("Full archive journal has missing or unexpected records")
    if len(set(fingerprints)) != len(fingerprints) or len(set(sources)) != len(sources):
        raise ValueError("Full archive repeats a sample fingerprint or source")
    objects = [item for sample in sample_records for item in sample["objects"]]
    audit: dict[str, Any] = {
        "schema": "task309-full-archive-audit/1",
        "status": "PASS",
        "generation_run_id": plan["generation_run_id"],
        "generation_commit": commit,
        "task_tree_sha256": plan["task_tree_sha256"],
        "dependency_lock_sha256": plan["dependency_lock_sha256"],
        "raw_source_receipt_sha256": raw["receipt_sha256"],
        "candidate_inventory_sha256": plan["candidate_inventory_sha256"],
        "execution_plan_sha256": plan["plan_sha256"],
        "canonical_final_prefix": FINAL_S3_PREFIX + "/",
        "archive_name": args.archive_name,
        "archive_sha256": raw_item["metadata_sha256"],
        "archive_version_id": raw_item["version_id"],
        "archive_manifest_sha256": manifest["manifest_sha256"],
        "sample_count": len(sample_records),
        "sample_ids": sample_ids,
        "payload_object_count": len(objects),
        "payload_bytes": sum(item["bytes"] for item in objects),
        "unique_fingerprint_count": len(set(fingerprints)),
        "unique_source_count": len(set(sources)),
        "sample_receipts": [
            {
                "ordinal": item["ordinal"],
                "sample_id": item["sample_id"],
                "source_sample_id": item["source_sample_id"],
                "sample_fingerprint": item["sample_fingerprint"],
                "receipt_sha256": item["receipt_sha256"],
            }
            for item in sample_records
        ],
        "objects": objects,
        "raw_cache_disposition": raw_disposition,
        "all_objects_full_stream_readback": True,
        "no_overwrite_verified": True,
    }
    # Raw cache disposition is operational, so normalize it before the stable digest/output.
    audit["raw_cache_disposition"] = "VERIFIED_EXACT"
    audit["audit_sha256"] = hashlib.sha256(canonical_bytes(audit)).hexdigest()
    write_exact(args.audit_output.resolve(), audit)
    archive_evicted = False
    if args.evict_archive:
        archive.unlink()
        archive_evicted = True
    print(
        json.dumps(
            {
                "status": "PASS",
                "generation_run_id": plan["generation_run_id"],
                "archive_name": args.archive_name,
                "sample_count": audit["sample_count"],
                "payload_object_count": audit["payload_object_count"],
                "payload_bytes": audit["payload_bytes"],
                "audit_sha256": audit["audit_sha256"],
                "local_archive_evicted": archive_evicted,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
