"""Task 296 four-file writing, validation, resume, and no-overwrite publication."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from botocore.exceptions import ClientError

from core import validate_metadata

from . import config
from .media import probe_video, validate_sparse_relationship
from .sources import Candidate, sha256_file
from .velocity import RenderStats, anchor_indices

REQUIRED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
PUBLISH_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
OPTIONAL_KEYS = (
    "structural_window_index",
    "annotation_sequence_name",
    "view",
    "window_start_frame",
    "window_end_frame_exclusive",
    "window_frames",
    "partition_count",
    "partition_index",
    "annotation_member",
    "source_video_version_id",
    "source_video_sha256",
    "sparse_frame_summary",
)
SPARSE_FRAME_SUMMARY_KEYS = (
    "anchor_stride",
    "anchor_count",
    "replaced_position_count",
    "replaced_fraction",
    "maximum_missing_run",
    "final_anchor_gap",
)
_SAMPLE_ID = re.compile(
    rf"^{re.escape(config.TASK_ID)}_{re.escape(config.TASK_NAME)}_([0-9]{{9}})$"
)
_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: dict[str, Any]


def _prompt_bytes() -> bytes:
    return (config.PROMPT + "\n").encode("utf-8")


def _validate_no_local_paths(value: Any, *, context: str = "metadata") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _validate_no_local_paths(child, context=f"{context}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_no_local_paths(child, context=f"{context}[{index}]")
    elif isinstance(value, str):
        if value.startswith(("/", "file://", "~/")) or _WINDOWS_ABSOLUTE.match(value):
            raise ValueError(f"{context} contains a forbidden local absolute path")


def _validate_sparse_frame_summary(summary: Any, *, window_frames: int) -> None:
    if not isinstance(summary, dict) or tuple(summary) != SPARSE_FRAME_SUMMARY_KEYS:
        raise ValueError("metadata sparse_frame_summary does not use the frozen keys/order")
    integer_keys = set(SPARSE_FRAME_SUMMARY_KEYS) - {"replaced_fraction"}
    if any(not isinstance(summary[key], int) or summary[key] < 0 for key in integer_keys):
        raise ValueError("metadata sparse-frame counts must be non-negative integers")
    if isinstance(summary["replaced_fraction"], bool) or not isinstance(
        summary["replaced_fraction"], (int, float)
    ):
        raise ValueError("metadata replaced_fraction must be numeric")
    anchors = anchor_indices(window_frames)
    expected = RenderStats.for_frame_count(window_frames).as_metadata()
    if summary != expected:
        raise ValueError("metadata sparse_frame_summary disagrees with the frozen anchor layout")
    if summary["anchor_count"] != len(anchors):
        raise ValueError("metadata anchor count is inconsistent")


def _validate_task_metadata(metadata: dict[str, Any], *, candidate: Candidate | None) -> None:
    if metadata["task"] != {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("metadata.task does not identify Task 296")
    if metadata["pipeline"]["name"] != config.TASK_DIRECTORY_NAME:
        raise ValueError("metadata.pipeline.name is not the canonical Task 296 pipeline")
    if metadata["pipeline"]["version"] != config.PIPELINE_VERSION:
        raise ValueError("metadata.pipeline.version is not frozen")
    match = _SAMPLE_ID.fullmatch(metadata["sample_id"])
    if match is None or int(match.group(1)) >= config.EXPECTED_CANDIDATE_COUNT:
        raise ValueError("Task 296 sample_id is outside the canonical range")
    optional = metadata["optional"]
    if tuple(optional) != OPTIONAL_KEYS:
        raise ValueError("metadata.optional does not use the frozen Task 296 keys/order")
    if not _LOWER_SHA256.fullmatch(optional["source_video_sha256"]):
        raise ValueError("metadata source_video_sha256 is invalid")
    window_frames = optional["window_frames"]
    if not isinstance(window_frames, int) or not (
        config.EXPECTED_WINDOW_LENGTH_RANGE[0]
        <= window_frames
        <= config.EXPECTED_WINDOW_LENGTH_RANGE[1]
    ):
        raise ValueError("metadata window_frames is outside the balanced near-100 range")
    _validate_sparse_frame_summary(optional["sparse_frame_summary"], window_frames=window_frames)
    _validate_no_local_paths(metadata)
    if candidate is None:
        return
    expected_source = {
        "dataset": config.DATASET_NAME,
        "split": candidate.split,
        "sample_id": candidate.source_sample_id,
        "uri": candidate.video_uri,
    }
    if metadata["source"] != expected_source:
        raise ValueError("metadata.source disagrees with the frozen candidate")
    expected_optional = {
        "structural_window_index": candidate.structural_index,
        "annotation_sequence_name": candidate.sequence,
        "view": candidate.view,
        "window_start_frame": candidate.window_start_frame,
        "window_end_frame_exclusive": candidate.window_end_frame_exclusive,
        "window_frames": candidate.window_frames,
        "partition_count": candidate.partition_count,
        "partition_index": candidate.partition_index,
        "annotation_member": candidate.annotation_member,
        "source_video_version_id": candidate.video_version_id,
        "source_video_sha256": candidate.video_sha256,
    }
    for key, value in expected_optional.items():
        if optional[key] != value:
            raise ValueError(f"metadata.optional.{key} disagrees with candidate")
    if metadata["sample_id"] != candidate.sample_id:
        raise ValueError("metadata.sample_id disagrees with candidate")


def validate_task_sample(
    sample_dir: Path,
    *,
    expected_commit: str,
    candidate: Candidate | None = None,
) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory does not exist: {sample_dir}")
    actual = {path.name for path in sample_dir.iterdir() if not path.name.startswith(".")}
    if actual != REQUIRED_FILES:
        raise ValueError(f"expected exactly {sorted(REQUIRED_FILES)}, got {sorted(actual)}")
    for filename in REQUIRED_FILES:
        if (sample_dir / filename).stat().st_size <= 0:
            raise ValueError(f"canonical sample file is empty: {filename}")
    prompt_body = (sample_dir / "prompt.txt").read_bytes()
    if prompt_body != _prompt_bytes():
        raise ValueError("prompt.txt bytes do not match the frozen Task 296 Prompt")
    if hashlib.sha256(prompt_body).hexdigest() != config.PROMPT_FILE_SHA256:
        raise ValueError("prompt.txt SHA-256 does not match Task 296 config")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
        canonical_order=True,
    )
    _validate_task_metadata(metadata, candidate=candidate)
    window_frames = int(metadata["optional"]["window_frames"])
    expected_media = {
        "width": config.WIDTH,
        "height": config.HEIGHT,
        "fps": float(config.FPS),
        "num_frames": window_frames,
    }
    hashes: dict[str, str] = {}
    for role in ("input", "target"):
        video = sample_dir / f"{role}_video.mp4"
        observed = probe_video(video, require_no_audio=True)
        if observed != expected_media:
            raise ValueError(f"{role} video violates the frozen Task 296 media contract")
        declared = metadata["media"][role].copy()
        declared.pop("file")
        if declared != observed:
            raise ValueError(f"metadata.media.{role} disagrees with decoded media")
        hashes[f"{role}_video_sha256"] = sha256_file(video)
    relationship = validate_sparse_relationship(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        frame_count=window_frames,
    )
    return {
        "schema": "task296-sample-validation/1",
        "result": "PASS",
        "sample_id": sample_dir.name,
        **hashes,
        "prompt_sha256": config.PROMPT_FILE_SHA256,
        "metadata_sha256": sha256_file(sample_dir / "metadata.json"),
        "relationship": relationship,
    }


def write_sample(sample: TaskSample, output_root: Path, *, candidate: Candidate) -> Path:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample.sample_id
    if destination.exists():
        raise FileExistsError(f"sample already exists: {destination}")
    temporary_root = output_root / f".{sample.sample_id}.partial-{uuid.uuid4().hex}"
    temporary = temporary_root / sample.sample_id
    temporary.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_bytes(_prompt_bytes())
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_task_sample(
            temporary,
            expected_commit=sample.metadata["pipeline"]["commit"],
            candidate=candidate,
        )
        temporary.replace(destination)
        temporary_root.rmdir()
    except BaseException:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)
        raise
    return destination


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def remote_sample_exists(
    sample_id: str,
    s3_uri: str,
    *,
    expected_commit: str,
    client,
    candidate: Candidate | None = None,
) -> bool:
    bucket, root = _parse_s3_uri(s3_uri)
    prefix = f"{root}/{sample_id}/"
    response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    objects = {
        item["Key"].removeprefix(prefix): int(item["Size"])
        for item in response.get("Contents", [])
    }
    if not objects:
        return False
    if set(objects) != set(PUBLISH_FILES) or any(size <= 0 for size in objects.values()):
        raise ValueError(f"existing remote sample is incomplete: s3://{bucket}/{prefix}")
    prompt = client.get_object(Bucket=bucket, Key=f"{prefix}prompt.txt")["Body"].read()
    if prompt != _prompt_bytes():
        raise ValueError(f"existing remote sample has the wrong Prompt: {sample_id}")
    metadata = json.loads(
        client.get_object(Bucket=bucket, Key=f"{prefix}metadata.json")["Body"]
        .read()
        .decode("utf-8")
    )
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    _validate_task_metadata(metadata, candidate=candidate)
    return True


def publish_sample(
    sample_dir: Path,
    s3_uri: str,
    *,
    expected_commit: str,
    client,
    candidate: Candidate,
) -> list[dict[str, Any]]:
    sample_dir = Path(sample_dir)
    validate_task_sample(sample_dir, expected_commit=expected_commit, candidate=candidate)
    bucket, root = _parse_s3_uri(s3_uri)
    prefix = f"{root}/{sample_dir.name}"
    if remote_sample_exists(
        sample_dir.name,
        s3_uri,
        expected_commit=expected_commit,
        client=client,
        candidate=candidate,
    ):
        return []
    content_types = {
        "input_video.mp4": "video/mp4",
        "target_video.mp4": "video/mp4",
        "prompt.txt": "text/plain; charset=utf-8",
        "metadata.json": "application/json",
    }
    receipts: list[dict[str, Any]] = []
    for filename in PUBLISH_FILES:
        path = sample_dir / filename
        sha256 = sha256_file(path)
        checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
        key = f"{prefix}/{filename}"
        try:
            with path.open("rb") as body:
                response = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=body,
                    ContentType=content_types[filename],
                    ServerSideEncryption="AES256",
                    ChecksumAlgorithm="SHA256",
                    ChecksumSHA256=checksum,
                    Metadata={"sha256": sha256, "task-id": config.TASK_ID},
                    IfNoneMatch="*",
                )
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code in {"PreconditionFailed", "412"}:
                raise FileExistsError(f"refused to overwrite s3://{bucket}/{key}") from error
            raise
        head = client.head_object(
            Bucket=bucket,
            Key=key,
            VersionId=response["VersionId"],
            ChecksumMode="ENABLED",
        )
        if (
            int(head["ContentLength"]) != path.stat().st_size
            or head.get("ChecksumSHA256") != checksum
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("Metadata", {}).get("sha256") != sha256
        ):
            raise RuntimeError(f"published object failed exact readback: s3://{bucket}/{key}")
        receipts.append(
            {
                "uri": f"s3://{bucket}/{key}",
                "bytes": path.stat().st_size,
                "sha256": sha256,
                "version_id": response["VersionId"],
            }
        )
    return receipts
