"""Exact-pair Task 445 generation from version-bound RefVideo6M ZIPs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    BUCKET,
    DATASET,
    OWNER_TAG_VALUE,
    PIPELINE_VERSION,
    REGION,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .inventory import Candidate, Member
from .media import FOUR_FILES, probe_video, sha256_file, validate_pair, validate_sample_directory
from .remote_zip import S3RangeReader


def _member_info(handle: zipfile.ZipFile, expected: Member) -> zipfile.ZipInfo:
    try:
        info = handle.getinfo(expected.path)
    except KeyError as exc:
        raise ValueError(f"source member absent: {expected.path}") from exc
    observed = (info.file_size, f"{info.CRC:08x}", info.compress_type, info.header_offset)
    wanted = (expected.size, expected.crc32, expected.compression, expected.header_offset)
    if observed != wanted:
        raise ValueError(f"source member identity differs: {expected.path}")
    return info


def _extract_member(handle: zipfile.ZipFile, member: Member, destination: Path) -> str:
    info = _member_info(handle, member)
    value = hashlib.sha256()
    with handle.open(info) as source, destination.open("xb") as target:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            target.write(chunk)
            value.update(chunk)
    if destination.stat().st_size != member.size:
        raise ValueError(f"extracted member size differs: {member.path}")
    return value.hexdigest()


def _metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_facts: Any,
    target_facts: Any,
) -> dict[str, Any]:
    prompt_sha256 = hashlib.sha256(candidate.selected_instruction.encode("utf-8")).hexdigest()
    source_uri = (
        f"s3://{BUCKET}/{candidate.archive_key}?versionId={candidate.archive_version_id}"
        f"#{candidate.prompt_member.path}"
    )
    optional = {
        "source_revision": SOURCE_REVISION,
        "source_shard": candidate.shard,
        "archive_version_id": candidate.archive_version_id,
        "prompt_member": candidate.prompt_member.path,
        "input_member": candidate.input_member.path,
        "target_member": candidate.target_member.path,
        "prompt_crc32": candidate.prompt_member.crc32,
        "input_crc32": candidate.input_member.crc32,
        "target_crc32": candidate.target_member.crc32,
        "publisher_instruction_count": len(candidate.instructions),
        "selected_instruction_index": 0,
        "selected_instruction_sha256": prompt_sha256,
        "semantic_tags": list(candidate.semantic_tags),
        "input_sha256": input_facts.sha256,
        "target_sha256": target_facts.sha256,
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": "publisher-unsplit",
            "sample_id": candidate.source_sample_id,
            "uri": source_uri,
        },
        "media": {
            "input": input_facts.metadata("input"),
            "target": target_facts.metadata("target"),
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=commit, require_1_2=True)
    return metadata


def _matches_candidate(metadata: dict[str, Any], candidate: Candidate) -> bool:
    optional = metadata.get("optional", {})
    return (
        metadata.get("source", {}).get("sample_id") == candidate.source_sample_id
        and optional.get("archive_version_id") == candidate.archive_version_id
        and optional.get("prompt_member") == candidate.prompt_member.path
        and optional.get("input_member") == candidate.input_member.path
        and optional.get("target_member") == candidate.target_member.path
        and optional.get("selected_instruction_sha256")
        == hashlib.sha256(candidate.selected_instruction.encode("utf-8")).hexdigest()
    )


class WeatherEditingPipeline:
    def __init__(self, *, output_root: Path, commit: str, s3_client: Any | None = None) -> None:
        self.output_root = output_root
        self.commit = commit
        self.client = s3_client or boto3.client(
            "s3",
            region_name=REGION,
            config=Config(read_timeout=120, retries={"max_attempts": 8, "mode": "adaptive"}),
        )

    def _open_archive(self, stack: ExitStack, candidate: Candidate) -> zipfile.ZipFile:
        reader = S3RangeReader(
            self.client,
            bucket=BUCKET,
            key=candidate.archive_key,
            version_id=candidate.archive_version_id,
            size=candidate.archive_size,
        )
        return stack.enter_context(zipfile.ZipFile(reader))

    def _validate_existing(self, candidate: Candidate) -> None:
        metadata, _, _ = validate_sample_directory(
            self.output_root / candidate.sample_id,
            expected_commit=self.commit,
            expected_prompt=candidate.selected_instruction,
            full_decode=True,
        )
        if not _matches_candidate(metadata, candidate):
            raise FileExistsError(f"existing sample differs: {candidate.sample_id}")

    def generate(self, candidates: Iterable[Candidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []
        archive_state: tuple[str, str] | None = None
        stack = ExitStack()
        try:
            archive: zipfile.ZipFile | None = None
            for candidate in candidates:
                destination = self.output_root / candidate.sample_id
                if destination.exists():
                    self._validate_existing(candidate)
                    results.append({"sample_id": candidate.sample_id, "status": "skipped-valid"})
                    continue
                identity = (candidate.archive_key, candidate.archive_version_id)
                if identity != archive_state:
                    stack.close()
                    stack = ExitStack()
                    archive = self._open_archive(stack, candidate)
                    archive_state = identity
                assert archive is not None
                temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.output_root))
                try:
                    input_sha = _extract_member(archive, candidate.input_member, temporary / "input_video.mp4")
                    target_sha = _extract_member(archive, candidate.target_member, temporary / "target_video.mp4")
                    input_facts = probe_video(temporary / "input_video.mp4", full_decode=True)
                    target_facts = probe_video(temporary / "target_video.mp4", full_decode=True)
                    validate_pair(input_facts, target_facts)
                    if input_sha != input_facts.sha256 or target_sha != target_facts.sha256:
                        raise ValueError("source extraction hash differs")
                    metadata = _metadata(
                        candidate, commit=self.commit, input_facts=input_facts, target_facts=target_facts
                    )
                    (temporary / "prompt.txt").write_text(candidate.selected_instruction + "\n", encoding="utf-8")
                    (temporary / "metadata.json").write_text(
                        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    if {item.name for item in temporary.iterdir()} != set(FOUR_FILES):
                        raise ValueError("new sample does not contain exactly four files")
                    if any((temporary / name).stat().st_size <= 0 for name in FOUR_FILES):
                        raise ValueError("new sample contains an empty file")
                    try:
                        os.rename(temporary, destination)
                    except OSError as error:
                        if destination.exists():
                            raise FileExistsError(f"refusing to overwrite: {destination}") from error
                        raise
                    results.append({
                        "sample_id": candidate.sample_id,
                        "status": "generated",
                        "input_sha256": input_sha,
                        "target_sha256": target_sha,
                    })
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)
        finally:
            stack.close()
        return {
            "schema_version": "task445-generation-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "pipeline_commit": self.commit,
            "sample_count": len(results),
            "samples": results,
        }


def publish_sample_s3(client: Any, sample_dir: Path, *, bucket: str, prefix: str) -> list[dict[str, Any]]:
    if not prefix.endswith("/"):
        raise ValueError("S3 prefix must end in /")
    records = []
    for name in FOUR_FILES:
        path = sample_dir / name
        key = f"{prefix}{sample_dir.name}/{name}"
        sha256 = sha256_file(path)
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=path.read_bytes(),
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
                Metadata={"sha256": sha256},
                Tagging=f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}",
            )
            version_id = response.get("VersionId")
            action = "created"
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
                raise
            head = client.head_object(Bucket=bucket, Key=key)
            version_id = head.get("VersionId")
            action = "verified-existing"
        request = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        remote = client.get_object(**request)
        body = remote["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        tags = {item["Key"]: item["Value"] for item in client.get_object_tagging(**request)["TagSet"]}
        if hashlib.sha256(payload).hexdigest() != sha256 or tags.get("Owner") != OWNER_TAG_VALUE or tags.get("Task") != TASK_ID:
            raise ValueError(f"S3 readback/tag verification failed: s3://{bucket}/{key}")
        records.append({"key": key, "version_id": version_id, "bytes": len(payload), "sha256": sha256, "action": action})
    return records
