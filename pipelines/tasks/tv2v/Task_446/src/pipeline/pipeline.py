"""Source-native Task 446 generation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Iterable

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from core import compute_sample_fingerprint, validate_metadata
from .config import BUCKET, DATASET, OWNER_TAG_VALUE, PIPELINE_VERSION, REGION, SOURCE_REVISION, TASK_ID, TASK_NAME
from .inventory import Candidate, Member
from .media import FOUR_FILES, probe_video, sha256_file, validate_pair, validate_sample_directory


def _read_range(client: Any, candidate: Candidate, start: int, size: int) -> bytes:
    request = {"Bucket": BUCKET, "Key": candidate.archive_key, "VersionId": candidate.archive_version_id,
               "Range": f"bytes={start}-{start + size - 1}"}
    for attempt in range(6):
        try:
            response = client.get_object(**request); body = response["Body"]
            try: payload = body.read()
            finally: body.close()
            if len(payload) != size: raise IOError(f"short S3 range read for {candidate.archive_key}")
            return payload
        except Exception:
            if attempt == 5: raise
            time.sleep(0.2 * (2 ** attempt))
    raise AssertionError("unreachable")


def _member_data_offset(client: Any, candidate: Candidate, member: Member) -> int:
    fixed = _read_range(client, candidate, member.header_offset, 30)
    fields = struct.unpack("<IHHHHHIIIHH", fixed)
    signature, flags, compression, header_crc, compressed_size, size, name_length, extra_length = (
        fields[0], fields[2], fields[3], fields[6], fields[7], fields[8], fields[9], fields[10])
    if signature != 0x04034B50 or flags & 1 or compression != member.compression:
        raise ValueError(f"invalid local ZIP header: {member.path}")
    name_bytes = _read_range(client, candidate, member.header_offset + 30, name_length)
    encoding = "utf-8" if flags & 0x800 else "cp437"
    if name_bytes.decode(encoding) != member.path:
        raise ValueError(f"local ZIP member name differs: {member.path}")
    if not flags & 0x08:
        if f"{header_crc:08x}" != member.crc32 or compressed_size != member.size or size != member.size:
            raise ValueError(f"local ZIP member size/CRC differs: {member.path}")
    return member.header_offset + 30 + name_length + extra_length


def _extract(client: Any, candidate: Candidate, member: Member, destination: Path) -> str:
    offset = _member_data_offset(client, candidate, member)
    payload = _read_range(client, candidate, offset, member.size)
    if f"{zlib.crc32(payload) & 0xffffffff:08x}" != member.crc32:
        raise ValueError(f"source member CRC differs: {member.path}")
    destination.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _metadata(candidate: Candidate, *, commit: str, input_facts: Any, target_facts: Any) -> dict[str, Any]:
    metadata = {"schema_version": "1.2", "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": DATASET, "split": "publisher-unsplit", "sample_id": candidate.source_sample_id,
                   "uri": f"s3://{BUCKET}/{candidate.archive_key}?versionId={candidate.archive_version_id}#{candidate.prompt_member.path}"},
        "media": {"input": input_facts.metadata("input"), "target": target_facts.metadata("target")},
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {"source_revision": SOURCE_REVISION, "source_shard": candidate.shard,
            "archive_version_id": candidate.archive_version_id, "prompt_member": candidate.prompt_member.path,
            "input_member": candidate.input_member.path, "target_member": candidate.target_member.path,
            "prompt_crc32": candidate.prompt_member.crc32, "input_crc32": candidate.input_member.crc32,
            "target_crc32": candidate.target_member.crc32, "publisher_instruction_count": len(candidate.instructions),
            "selected_instruction_index": 0,
            "selected_instruction_sha256": hashlib.sha256(candidate.selected_instruction.encode()).hexdigest(),
            "semantic_tags": list(candidate.semantic_tags), "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256},
        "identity": {"sample_fingerprint": "0" * 64}}
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=commit, require_1_2=True)
    return metadata


class SeasonEnvironmentPipeline:
    def __init__(self, *, output_root: Path, commit: str, s3_client: Any | None = None) -> None:
        self.output_root, self.commit = output_root, commit
        self.client = s3_client or boto3.client("s3", region_name=REGION,
            config=Config(read_timeout=120, retries={"max_attempts": 8, "mode": "adaptive"}))

    def generate(self, candidates: Iterable[Candidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results = []
        for candidate in candidates:
            destination = self.output_root / candidate.sample_id
            if destination.exists():
                metadata, _, _ = validate_sample_directory(destination, expected_commit=self.commit,
                                                             expected_prompt=candidate.selected_instruction)
                if metadata["source"]["sample_id"] != candidate.source_sample_id or metadata["optional"]["archive_version_id"] != candidate.archive_version_id:
                    raise FileExistsError(f"existing sample differs: {candidate.sample_id}")
                results.append({"sample_id": candidate.sample_id, "status": "skipped-valid"})
                continue
            temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.output_root))
            try:
                input_sha = _extract(self.client, candidate, candidate.input_member, temporary / "input_video.mp4")
                target_sha = _extract(self.client, candidate, candidate.target_member, temporary / "target_video.mp4")
                left, right = probe_video(temporary / "input_video.mp4"), probe_video(temporary / "target_video.mp4")
                validate_pair(left, right)
                if (input_sha, target_sha) != (left.sha256, right.sha256):
                    raise ValueError("extraction hash differs")
                (temporary / "prompt.txt").write_text(candidate.selected_instruction + "\n", encoding="utf-8")
                (temporary / "metadata.json").write_text(json.dumps(_metadata(candidate, commit=self.commit,
                    input_facts=left, target_facts=right), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                if {item.name for item in temporary.iterdir()} != set(FOUR_FILES):
                    raise ValueError("sample file set differs")
                try:
                    os.rename(temporary, destination)
                except OSError as exc:
                    if destination.exists():
                        raise FileExistsError(f"refusing to overwrite: {destination}") from exc
                    raise
                results.append({"sample_id": candidate.sample_id, "status": "generated",
                                "input_sha256": input_sha, "target_sha256": target_sha})
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        return {"schema_version": "task446-generation-audit/1", "task": {"id": TASK_ID, "name": TASK_NAME},
                "pipeline_commit": self.commit, "sample_count": len(results), "samples": results}


def publish_sample_s3(client: Any, sample_dir: Path, *, bucket: str, prefix: str) -> list[dict[str, Any]]:
    if not prefix.endswith("/"): raise ValueError("S3 prefix must end in /")
    records = []
    for name in FOUR_FILES:
        path, key = sample_dir / name, f"{prefix}{sample_dir.name}/{name}"
        sha256 = sha256_file(path)
        try:
            response = client.put_object(Bucket=bucket, Key=key, Body=path.read_bytes(), ServerSideEncryption="AES256",
                IfNoneMatch="*", Metadata={"sha256": sha256}, Tagging=f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}")
            version_id, action = response.get("VersionId"), "created"
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}: raise
            head = client.head_object(Bucket=bucket, Key=key); version_id, action = head.get("VersionId"), "verified-existing"
        request = {"Bucket": bucket, "Key": key, **({"VersionId": version_id} if version_id else {})}
        remote = client.get_object(**request); body = remote["Body"]
        try: payload = body.read()
        finally: body.close()
        tags = {item["Key"]: item["Value"] for item in client.get_object_tagging(**request)["TagSet"]}
        if hashlib.sha256(payload).hexdigest() != sha256 or tags.get("Owner") != OWNER_TAG_VALUE or tags.get("Task") != TASK_ID:
            raise ValueError(f"S3 verification failed: s3://{bucket}/{key}")
        records.append({"key": key, "version_id": version_id, "bytes": len(payload), "sha256": sha256, "action": action})
    return records
