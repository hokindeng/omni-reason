"""Generate and publish Task 465 four-file samples."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import numpy as np
from botocore.exceptions import ClientError, ResponseStreamingError
from botocore.exceptions import BotoCoreError
from PIL import Image

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    CHANNEL_ORDER,
    DATASET,
    INPUT_CHANNELS,
    OWNER_TAG_VALUE,
    PIPELINE_VERSION,
    PROMPT,
    RAW_INVENTORY_SHA256,
    RAW_INVENTORY_URI,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
)
from .inventory import Candidate, RawChannel, public_source_client
from .media import (
    FOUR_FILES,
    channel_sequence_frames,
    render_channel,
    validate_pair,
    validate_rendered_sources,
    write_video,
)


def _parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _read_raw(client: Any, channel: RawChannel) -> tuple[np.ndarray, dict[str, object]]:
    bucket, key = _parse_s3(channel.uri)
    last_error: Exception | None = None
    for _ in range(5):
        response = client.get_object(Bucket=bucket, Key=key)
        body = response["Body"]
        try:
            payload = body.read()
        except (BotoCoreError, ResponseStreamingError, TimeoutError) as exc:
            last_error = exc
            continue
        finally:
            body.close()
        if len(payload) == int(response["ContentLength"]):
            break
    else:
        raise RuntimeError(f"could not read complete Raw channel after retries: {channel.uri}") from last_error
    digest = hashlib.sha256(payload).hexdigest()
    array = np.asarray(Image.open(io.BytesIO(payload)))
    return array, {
        "uri": channel.uri,
        "bytes": len(payload),
        "etag": response["ETag"].strip('"'),
        "sha256": digest,
        "index_uri": channel.index_uri,
        "index_etag": channel.index_etag,
    }


def _metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_facts: Any,
    target_facts: Any,
    raw_channels: dict[str, dict[str, object]],
    render_stats: dict[str, dict[str, object]],
) -> dict[str, Any]:
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": candidate.source_id,
            "uri": f"{RAW_INVENTORY_URI}&candidate={candidate.ordinal}",
        },
        "media": {
            "input": input_facts.metadata("input"),
            "target": target_facts.metadata("target"),
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "candidate_ordinal": candidate.ordinal,
            "batch": candidate.batch,
            "plate": candidate.plate,
            "well": candidate.well,
            "site": candidate.site,
            "raw_inventory_sha256": RAW_INVENTORY_SHA256,
            "raw_channels": raw_channels,
            "render_stats": render_stats,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def validate_sample_directory(
    path: Path,
    *,
    expected_commit: str,
    expected_candidate: Candidate,
    s3_client: Any | None = None,
    expected_rendered: dict[str, np.ndarray] | None = None,
    expected_raw_channels: dict[str, dict[str, object]] | None = None,
    expected_render_stats: dict[str, dict[str, object]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.is_dir() or {item.name for item in path.iterdir()} != set(FOUR_FILES):
        raise ValueError(f"sample does not contain exactly four files: {path}")
    if any((path / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"sample contains an empty file: {path}")
    prompt = (path / "prompt.txt").read_text(encoding="utf-8")
    if prompt != PROMPT + "\n":
        raise ValueError(f"Prompt bytes differ: {path}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if (
        metadata["source"]["sample_id"] != expected_candidate.source_id
        or metadata["optional"]["candidate_ordinal"] != expected_candidate.ordinal
    ):
        raise ValueError(f"existing sample source identity differs: {path}")
    if expected_rendered is None:
        client = s3_client or public_source_client()
        expected_rendered = {}
        expected_raw_channels = {}
        expected_render_stats = {}
        for raw_channel in expected_candidate.channels:
            array, provenance = _read_raw(client, raw_channel)
            frame, stats = render_channel(array, raw_channel.name)
            expected_rendered[raw_channel.name] = frame
            expected_raw_channels[raw_channel.name] = provenance
            expected_render_stats[raw_channel.name] = stats
    if (
        metadata["optional"]["raw_channels"] != expected_raw_channels
        or metadata["optional"]["render_stats"] != expected_render_stats
    ):
        raise ValueError(f"Raw provenance or render statistics differ: {path}")
    input_facts, target_facts, prefix_mae = validate_pair(
        path / "input_video.mp4", path / "target_video.mp4"
    )
    source_metrics = validate_rendered_sources(
        path / "input_video.mp4", path / "target_video.mp4", expected_rendered
    )
    if metadata["media"] != {
        "input": input_facts.metadata("input"),
        "target": target_facts.metadata("target"),
    }:
        raise ValueError(f"media metadata differs: {path}")
    return metadata, {
        "input_target_prefix_mae": prefix_mae,
        "channels": source_metrics,
    }


class OrganelleChannelPipeline:
    def __init__(self, *, output_root: Path, commit: str, s3_client: Any | None = None):
        self.output_root = output_root
        self.commit = commit
        self.client = s3_client or public_source_client()

    def generate(self, candidates: Iterable[Candidate]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, object]] = []
        for candidate in candidates:
            destination = self.output_root / candidate.sample_id
            if destination.exists():
                validate_sample_directory(
                    destination,
                    expected_commit=self.commit,
                    expected_candidate=candidate,
                )
                results.append({"sample_id": candidate.sample_id, "status": "skipped-valid"})
                continue

            temporary = Path(
                tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=self.output_root)
            )
            try:
                rendered: dict[str, np.ndarray] = {}
                render_stats: dict[str, dict[str, object]] = {}
                raw_channels: dict[str, dict[str, object]] = {}
                for raw_channel in candidate.channels:
                    array, provenance = _read_raw(self.client, raw_channel)
                    frame, stats = render_channel(array, raw_channel.name)
                    rendered[raw_channel.name] = frame
                    render_stats[raw_channel.name] = stats
                    raw_channels[raw_channel.name] = provenance
                write_video(
                    temporary / "input_video.mp4",
                    channel_sequence_frames(rendered, INPUT_CHANNELS),
                )
                write_video(
                    temporary / "target_video.mp4",
                    channel_sequence_frames(rendered, CHANNEL_ORDER),
                )
                input_facts, target_facts, _ = validate_pair(
                    temporary / "input_video.mp4", temporary / "target_video.mp4"
                )
                (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
                metadata = _metadata(
                    candidate,
                    commit=self.commit,
                    input_facts=input_facts,
                    target_facts=target_facts,
                    raw_channels=raw_channels,
                    render_stats=render_stats,
                )
                (temporary / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                validate_sample_directory(
                    temporary,
                    expected_commit=self.commit,
                    expected_candidate=candidate,
                    expected_rendered=rendered,
                    expected_raw_channels=raw_channels,
                    expected_render_stats=render_stats,
                )
                try:
                    os.rename(temporary, destination)
                except OSError as exc:
                    if destination.exists():
                        raise FileExistsError(f"refusing to overwrite {destination}") from exc
                    raise
                results.append(
                    {
                        "sample_id": candidate.sample_id,
                        "status": "generated",
                        "input_sha256": input_facts.sha256,
                        "target_sha256": target_facts.sha256,
                    }
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        return {
            "schema": "task465-generation-audit/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "pipeline_commit": self.commit,
            "sample_count": len(results),
            "samples": results,
        }


def publish_sample_s3(
    client: Any, sample_dir: Path, *, bucket: str, prefix: str, stage: str
) -> list[dict[str, Any]]:
    if not prefix.endswith("/"):
        raise ValueError("S3 prefix must end with /")
    if stage not in {"Validation", "Final"}:
        raise ValueError("stage must be Validation or Final")
    records = []
    for name in FOUR_FILES:
        path = sample_dir / name
        key = f"{prefix}{sample_dir.name}/{name}"
        payload = path.read_bytes()
        sha256 = hashlib.sha256(payload).hexdigest()
        checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=payload,
                ContentType=(
                    "video/mp4" if name.endswith(".mp4") else
                    "application/json" if name.endswith(".json") else "text/plain"
                ),
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=checksum,
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
                Metadata={"sha256": sha256},
                Tagging=f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}&Stage={stage}",
            )
            version_id = response["VersionId"]
            action = "created"
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code not in {"PreconditionFailed", "412"} and status != 412:
                raise
            head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            version_id = head["VersionId"]
            action = "verified-existing"
        request = {"Bucket": bucket, "Key": key, "VersionId": version_id}
        remote = client.get_object(**request, ChecksumMode="ENABLED")
        body = remote["Body"]
        try:
            remote_payload = body.read()
        finally:
            body.close()
        tags = {
            item["Key"]: item["Value"]
            for item in client.get_object_tagging(**request)["TagSet"]
        }
        if (
            hashlib.sha256(remote_payload).hexdigest() != sha256
            or remote.get("ChecksumSHA256") != checksum
            or tags.get("Owner") != OWNER_TAG_VALUE
            or tags.get("Task") != TASK_ID
            or tags.get("Stage") != stage
        ):
            raise ValueError(f"S3 readback differs: s3://{bucket}/{key}")
        records.append(
            {
                "key": key,
                "version_id": version_id,
                "bytes": len(remote_payload),
                "sha256": sha256,
                "action": action,
            }
        )
    return records
