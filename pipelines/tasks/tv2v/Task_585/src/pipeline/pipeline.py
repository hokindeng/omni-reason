"""Exact-frame LAIA ClearNoon to HardRainNoon generation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterable

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from core import compute_sample_fingerprint, validate_metadata

from .config import DATASET, FPS, PIPELINE_VERSION, PROMPT, REGION, TASK_ID, TASK_NAME, WINDOW_FRAMES
from .inventory import Candidate, ObjectIdentity
from .media import FOUR_FILES, encode_jpegs, probe_video, sha256_file, validate_pair

FRAME_PATTERN = re.compile(r"_(\d{7})\.jpg$", re.IGNORECASE)


def _archive_frames(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    result: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        match = FRAME_PATTERN.search(member.name)
        if member.isfile() and match:
            frame_id = match.group(1)
            if frame_id in result:
                raise ValueError(f"duplicate archive frame ID: {frame_id}")
            result[frame_id] = member
    if not result:
        raise ValueError("archive contains no LAIA JPEG frames")
    return result


def _read_frames(
    archive: tarfile.TarFile, members: dict[str, tarfile.TarInfo], frame_ids: list[str]
) -> Iterable[bytes]:
    for frame_id in frame_ids:
        handle = archive.extractfile(members[frame_id])
        if handle is None:
            raise ValueError(f"archive frame cannot be read: {frame_id}")
        payload = handle.read()
        if not payload.startswith(b"\xff\xd8"):
            raise ValueError(f"archive frame is not JPEG: {frame_id}")
        yield payload


def _verify_object(path: Path, identity: ObjectIdentity) -> None:
    if path.stat().st_size != identity.size:
        raise ValueError(f"source archive size differs: {identity.key}")
    if sha256_file(path) != identity.sha256:
        raise ValueError(f"source archive SHA-256 differs: {identity.key}")


def ensure_archive(client: Any, identity: ObjectIdentity, cache_root: Path) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / f"{identity.sha256}.tar.gz"
    if destination.exists():
        _verify_object(destination, identity)
        return destination
    named_destination = cache_root / Path(identity.key).name
    if named_destination.exists():
        _verify_object(named_destination, identity)
        return named_destination
    temporary = destination.with_suffix(".partial")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("xb") as handle:
        client.download_fileobj(
            identity.bucket, identity.key, handle,
            ExtraArgs={"VersionId": identity.version_id},
        )
    _verify_object(temporary, identity)
    os.replace(temporary, destination)
    return destination


def _metadata(
    candidate: Candidate, *, commit: str, frame_ids: list[str], input_facts: Any, target_facts: Any
) -> dict[str, Any]:
    group = candidate.group
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": "publisher-unsplit",
            "sample_id": f"{group.source_id}:{frame_ids[0]}-{frame_ids[-1]}",
            "uri": f"s3://{group.clear.bucket}/{group.clear.key}?versionId={group.clear.version_id}",
        },
        "media": {
            "input": input_facts.metadata("input"),
            "target": target_facts.metadata("target"),
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "source_id": group.source_id,
            "frame_start": candidate.frame_start,
            "frame_ids": frame_ids,
            "clear_archive": {
                "bucket": group.clear.bucket, "key": group.clear.key,
                "version_id": group.clear.version_id, "etag": group.clear.etag,
                "size": group.clear.size, "sha256": group.clear.sha256,
            },
            "rain_archive": {
                "bucket": group.rain.bucket, "key": group.rain.key,
                "version_id": group.rain.version_id, "etag": group.rain.etag,
                "size": group.rain.size, "sha256": group.rain.sha256,
            },
            "weather_pair": ["ClearNoon", "HardRainNoon"],
            "camera": "Central",
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=commit)
    return metadata


def validate_sample_directory(path: Path, *, candidate: Candidate, commit: str) -> dict[str, Any]:
    if {item.name for item in path.iterdir()} != set(FOUR_FILES):
        raise ValueError(f"sample does not contain exactly four files: {path.name}")
    if any((path / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"sample contains an empty file: {path.name}")
    if (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"sample Prompt differs: {path.name}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=commit)
    optional = metadata["optional"]
    if optional.get("source_id") != candidate.group.source_id or optional.get("frame_start") != candidate.frame_start:
        raise ValueError(f"sample source selection differs: {path.name}")
    if optional.get("clear_archive", {}).get("version_id") != candidate.group.clear.version_id:
        raise ValueError(f"sample ClearNoon identity differs: {path.name}")
    if optional.get("rain_archive", {}).get("version_id") != candidate.group.rain.version_id:
        raise ValueError(f"sample HardRainNoon identity differs: {path.name}")
    input_facts = probe_video(path / "input_video.mp4", full_decode=True)
    target_facts = probe_video(path / "target_video.mp4", full_decode=True)
    validate_pair(input_facts, target_facts)
    if optional.get("input_sha256") != input_facts.sha256 or optional.get("target_sha256") != target_facts.sha256:
        raise ValueError(f"sample video digest differs: {path.name}")
    return metadata


class LaiaWeatherPipeline:
    def __init__(self, *, output_root: Path, cache_root: Path, commit: str, s3_client: Any | None = None) -> None:
        self.output_root = output_root
        self.cache_root = cache_root
        self.commit = commit
        self.client = s3_client or boto3.client(
            "s3", region_name=REGION,
            config=Config(read_timeout=180, retries={"max_attempts": 8, "mode": "adaptive"}),
        )

    def _generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.output_root / candidate.sample_id
        if destination.exists():
            validate_sample_directory(destination, candidate=candidate, commit=self.commit)
            return {"sample_id": candidate.sample_id, "status": "skipped-valid"}
        clear_path = ensure_archive(self.client, candidate.group.clear, self.cache_root)
        rain_path = ensure_archive(self.client, candidate.group.rain, self.cache_root)
        temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.output_root))
        try:
            with tarfile.open(clear_path, "r:gz") as clear_archive, tarfile.open(rain_path, "r:gz") as rain_archive:
                clear_members = _archive_frames(clear_archive)
                rain_members = _archive_frames(rain_archive)
                clear_ids = sorted(clear_members)
                rain_ids = sorted(rain_members)
                if clear_ids != rain_ids or len(clear_ids) != candidate.group.frame_count:
                    raise ValueError(f"weather archive frame IDs differ: {candidate.group.source_id}")
                frame_ids = clear_ids[candidate.frame_start:candidate.frame_start + WINDOW_FRAMES]
                if len(frame_ids) != WINDOW_FRAMES:
                    raise ValueError("candidate does not contain one complete window")
                encode_jpegs(_read_frames(clear_archive, clear_members, frame_ids), temporary / "input_video.mp4")
                encode_jpegs(_read_frames(rain_archive, rain_members, frame_ids), temporary / "target_video.mp4")
            input_facts = probe_video(temporary / "input_video.mp4", full_decode=True)
            target_facts = probe_video(temporary / "target_video.mp4", full_decode=True)
            validate_pair(input_facts, target_facts)
            metadata = _metadata(
                candidate, commit=self.commit, frame_ids=frame_ids,
                input_facts=input_facts, target_facts=target_facts,
            )
            (temporary / "prompt.txt").write_bytes((PROMPT + "\n").encode("utf-8"))
            (temporary / "metadata.json").write_bytes(
                (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            )
            if {item.name for item in temporary.iterdir()} != set(FOUR_FILES):
                raise ValueError("new sample does not contain exactly four files")
            try:
                os.rename(temporary, destination)
            except OSError as error:
                if destination.exists():
                    raise FileExistsError(f"refusing to overwrite: {destination}") from error
                raise
            return {
                "sample_id": candidate.sample_id, "status": "generated",
                "input_sha256": input_facts.sha256, "target_sha256": target_facts.sha256,
            }
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def generate(self, candidates: Iterable[Candidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        samples = [self._generate_one(candidate) for candidate in candidates]
        return {
            "schema": "task585-generation-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "pipeline_commit": self.commit,
            "sample_count": len(samples),
            "samples": samples,
        }


def publish_sample_s3(client: Any, sample_dir: Path, *, bucket: str, prefix: str, owner: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for name in FOUR_FILES:
        path = sample_dir / name
        key = f"{prefix}{sample_dir.name}/{name}"
        sha256 = sha256_file(path)
        try:
            response = client.put_object(
                Bucket=bucket, Key=key, Body=path.read_bytes(), ServerSideEncryption="AES256",
                IfNoneMatch="*", Metadata={"sha256": sha256},
                Tagging=f"Owner={owner}&Task={TASK_ID}&Stage=Validation",
            )
            action = "created"
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
                raise
            response = client.head_object(Bucket=bucket, Key=key)
            action = "verified-existing"
        version_id = response.get("VersionId")
        request = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        remote = client.get_object(**request)
        body = remote["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError(f"S3 readback differs: s3://{bucket}/{key}")
        records.append({
            "key": key, "version_id": version_id, "bytes": len(payload),
            "sha256": sha256, "action": action,
        })
    return records
