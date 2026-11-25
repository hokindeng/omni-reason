"""Task 278 four-file writing, validation, resume, and S3 publication."""

from __future__ import annotations

import base64
import json
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from botocore.exceptions import ClientError

from core import compute_sample_fingerprint, validate_metadata

from . import config
from .annotations import action_rle, prompt_for_interval
from .media import (
    MediaInfo,
    decode_window,
    encode_video_pair,
    probe_video,
    sha256_file,
    validate_relationship,
)
from .sources import Candidate


REQUIRED_FILES = set(config.REQUIRED_FILES)
PUBLISH_FILES = config.REQUIRED_FILES
OPTIONAL_KEYS = (
    "episode_id",
    "window_start_frame",
    "window_end_frame_exclusive",
    "freeze_start_frame",
    "freeze_end_frame_exclusive",
    "freeze_start_frame_in_window",
    "freeze_end_frame_exclusive_in_window",
    "freeze_length",
    "visible_held_run_frames",
    "encoding_qp",
    "action_category",
    "dominant_keys",
    "action_rle",
    "source_video_version_id",
    "source_video_sha256",
    "source_annotations_uri",
    "source_annotations_version_id",
    "source_annotations_sha256",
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


def optional_for_candidate(candidate: Candidate, *, encoding_qp: str) -> dict[str, Any]:
    return {
        "episode_id": candidate.source.episode_id,
        "window_start_frame": candidate.window_start,
        "window_end_frame_exclusive": candidate.window_end,
        "freeze_start_frame": candidate.freeze_start,
        "freeze_end_frame_exclusive": candidate.freeze_end,
        "freeze_start_frame_in_window": candidate.freeze_start_in_window,
        "freeze_end_frame_exclusive_in_window": candidate.freeze_end_in_window,
        "freeze_length": candidate.freeze_length,
        "visible_held_run_frames": candidate.freeze_length + 1,
        "encoding_qp": int(encoding_qp),
        "action_category": candidate.action_category,
        "dominant_keys": list(candidate.dominant_keys),
        "action_rle": action_rle(candidate.window_masks),
        "source_video_version_id": candidate.source.video_version_id,
        "source_video_sha256": candidate.source.video_sha256,
        "source_annotations_uri": candidate.source.annotations_uri,
        "source_annotations_version_id": candidate.source.annotations_version_id,
        "source_annotations_sha256": candidate.source.annotations_sha256,
    }


def metadata_for_candidate(
    candidate: Candidate,
    *,
    producing_commit: str,
    input_info: MediaInfo,
    target_info: MediaInfo,
    encoding_qp: str,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.TASK_ID,
            "name": config.TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.DATASET_NAME,
            "split": config.SOURCE_SPLIT,
            "sample_id": candidate.source.episode_id,
            "uri": candidate.source.video_uri,
        },
        "media": {
            "input": input_info.metadata("input"),
            "target": target_info.metadata("target"),
        },
        "pipeline": {
            "name": config.TASK_DIRECTORY_NAME,
            "version": config.PIPELINE_VERSION,
            "commit": producing_commit,
        },
        "optional": optional_for_candidate(candidate, encoding_qp=encoding_qp),
        "identity": {},
    }
    metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
    return metadata


def _validate_task_metadata(
    metadata: dict[str, Any], *, candidate: Candidate | None
) -> None:
    if metadata["task"] != {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("metadata.task does not identify Task 278")
    if metadata["pipeline"]["name"] != config.TASK_DIRECTORY_NAME:
        raise ValueError(
            "metadata.pipeline.name is not the canonical Task 278 pipeline"
        )
    if metadata["pipeline"]["version"] != config.PIPELINE_VERSION:
        raise ValueError("metadata.pipeline.version is not frozen")
    match = _SAMPLE_ID.fullmatch(metadata["sample_id"])
    if match is None:
        raise ValueError("Task 278 sample_id is not canonical")
    optional = metadata["optional"]
    if tuple(optional) != OPTIONAL_KEYS:
        raise ValueError("metadata.optional does not use the frozen keys/order")
    if optional["freeze_length"] not in config.FREEZE_LENGTHS:
        raise ValueError("metadata freeze_length is outside the frozen set")
    if optional["visible_held_run_frames"] != optional["freeze_length"] + 1:
        raise ValueError("metadata visible hold length is inconsistent")
    if optional["encoding_qp"] not in {
        int(value) for value in config.OUTPUT_QP_CANDIDATES
    }:
        raise ValueError("metadata encoding_qp is outside the frozen fallback set")
    if optional["action_category"] not in {"locomotion", "rotation", "combined"}:
        raise ValueError("metadata action_category is invalid")
    if not isinstance(optional["dominant_keys"], list) or not optional["dominant_keys"]:
        raise ValueError("metadata dominant_keys must be a non-empty list")
    if not isinstance(optional["action_rle"], list) or not optional["action_rle"]:
        raise ValueError("metadata action_rle must be non-empty")
    for key in ("source_video_sha256", "source_annotations_sha256"):
        if not _LOWER_SHA256.fullmatch(optional[key]):
            raise ValueError(f"metadata {key} is invalid")
    _validate_no_local_paths(metadata)
    if candidate is None:
        return
    expected_source = {
        "dataset": config.DATASET_NAME,
        "split": config.SOURCE_SPLIT,
        "sample_id": candidate.source.episode_id,
        "uri": candidate.source.video_uri,
    }
    if metadata["source"] != expected_source:
        raise ValueError("metadata.source disagrees with the candidate")
    if metadata["sample_id"] != candidate.sample_id:
        raise ValueError("metadata.sample_id disagrees with the candidate")
    if metadata["optional"] != optional_for_candidate(
        candidate, encoding_qp=str(optional["encoding_qp"])
    ):
        raise ValueError("metadata.optional disagrees with the candidate")


def validate_task_sample(
    sample_dir: Path,
    *,
    expected_commit: str,
    candidate: Candidate | None = None,
) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory does not exist: {sample_dir}")
    actual = {
        path.name for path in sample_dir.iterdir() if not path.name.startswith(".")
    }
    if actual != REQUIRED_FILES:
        raise ValueError(
            f"expected exactly {sorted(REQUIRED_FILES)}, got {sorted(actual)}"
        )
    for filename in REQUIRED_FILES:
        if (sample_dir / filename).stat().st_size <= 0:
            raise ValueError(f"canonical sample file is empty: {filename}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
        canonical_order=True,
    )
    _validate_task_metadata(metadata, candidate=candidate)
    if candidate is not None and prompt != prompt_for_interval(
        candidate.window_masks,
        freeze_start=candidate.freeze_start_in_window,
        freeze_end=candidate.freeze_end_in_window,
    ):
        raise ValueError("prompt.txt does not match the candidate frozen interval")
    if not prompt.startswith(config.PROMPT_INTERVAL_PREFIX) or not prompt.endswith("\n"):
        raise ValueError("prompt.txt violates the Task 278 prompt rule")
    observed_media: dict[str, MediaInfo] = {}
    hashes: dict[str, str] = {}
    for role in ("input", "target"):
        path = sample_dir / f"{role}_video.mp4"
        observed = probe_video(path)
        observed_media[role] = observed
        if observed.metadata(role) != metadata["media"][role]:
            raise ValueError(f"metadata.media.{role} disagrees with decoded media")
        hashes[f"{role}_video_sha256"] = sha256_file(path)
    optional = metadata["optional"]
    relationship = validate_relationship(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        freeze_start=int(optional["freeze_start_frame_in_window"]),
        freeze_end=int(optional["freeze_end_frame_exclusive_in_window"]),
    )
    return {
        "schema": "task278-sample-validation/1",
        "result": "PASS",
        "sample_id": sample_dir.name,
        **hashes,
        "prompt_sha256": sha256_file(sample_dir / "prompt.txt"),
        "metadata_sha256": sha256_file(sample_dir / "metadata.json"),
        "relationship": relationship,
    }


def render_sample(
    candidate: Candidate,
    *,
    producing_commit: str,
    work_root: Path,
) -> TaskSample:
    _source_info, target_frames = decode_window(
        candidate.source.video_path,
        candidate.window_start,
        config.WINDOW_FRAMES,
    )
    anchor = candidate.freeze_start_in_window - 1
    input_frames = list(target_frames)
    hold = target_frames[anchor]
    for index in range(
        candidate.freeze_start_in_window,
        candidate.freeze_end_in_window,
    ):
        input_frames[index] = hold
    input_path = work_root / "input_video.mp4"
    target_path = work_root / "target_video.mp4"
    encoded = encode_video_pair(
        input_path,
        input_frames,
        input_intra_frames=range(anchor, candidate.freeze_end_in_window + 1),
        target_path=target_path,
        target_frames=target_frames,
        target_intra_frames=(anchor, candidate.freeze_end_in_window),
    )
    validate_relationship(
        input_path,
        target_path,
        freeze_start=candidate.freeze_start_in_window,
        freeze_end=candidate.freeze_end_in_window,
    )
    return TaskSample(
        sample_id=candidate.sample_id,
        prompt=prompt_for_interval(
            candidate.window_masks,
            freeze_start=candidate.freeze_start_in_window,
            freeze_end=candidate.freeze_end_in_window,
        ),
        input_video=input_path,
        target_video=target_path,
        metadata=metadata_for_candidate(
            candidate,
            producing_commit=producing_commit,
            input_info=encoded.input_info,
            target_info=encoded.target_info,
            encoding_qp=encoded.qp,
        ),
    )


def write_sample(
    sample: TaskSample, output_root: Path, *, candidate: Candidate
) -> Path:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample.sample_id
    if destination.exists():
        raise FileExistsError(f"sample already exists: {destination}")
    partial_root = output_root / f".{sample.sample_id}.partial-{uuid.uuid4().hex}"
    partial = partial_root / sample.sample_id
    partial.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copyfile(sample.input_video, partial / "input_video.mp4")
        shutil.copyfile(sample.target_video, partial / "target_video.mp4")
        (partial / "prompt.txt").write_text(sample.prompt, encoding="utf-8")
        (partial / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_task_sample(
            partial,
            expected_commit=sample.metadata["pipeline"]["commit"],
            candidate=candidate,
        )
        partial.replace(destination)
        partial_root.rmdir()
    except BaseException:
        if partial_root.exists():
            shutil.rmtree(partial_root)
        raise
    return destination


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _prompt_matches_candidate(prompt: bytes, candidate: Candidate | None) -> None:
    body = prompt.decode("utf-8")
    if candidate is not None:
        if body != prompt_for_interval(
            candidate.window_masks,
            freeze_start=candidate.freeze_start_in_window,
            freeze_end=candidate.freeze_end_in_window,
        ):
            raise ValueError("remote Prompt disagrees with the candidate")
    elif not body.startswith(config.PROMPT_INTERVAL_PREFIX) or not body.endswith("\n"):
        raise ValueError("remote Prompt violates the Task 278 prompt rule")


def list_remote_sample_objects(
    s3_uri: str,
    *,
    first_candidate_index: int,
    last_candidate_index: int,
    client,
) -> dict[str, dict[str, int]]:
    """Inventory one lexically bounded candidate-index range for resume preflight."""

    if first_candidate_index < 0 or last_candidate_index < first_candidate_index:
        raise ValueError("remote sample inventory candidate range is invalid")
    bucket, root = _parse_s3_uri(s3_uri)
    stem = f"{config.TASK_ID}_{config.TASK_NAME}_"
    start_after = f"{root}/{stem}{first_candidate_index:09d}/"
    stop_at = f"{root}/{stem}{last_candidate_index + 1:09d}/"
    continuation: str | None = None
    samples: dict[str, dict[str, int]] = {}
    while True:
        arguments: dict[str, Any] = {
            "Bucket": bucket,
            "Prefix": f"{root}/{stem}",
        }
        if continuation is None:
            arguments["StartAfter"] = start_after
        else:
            arguments["ContinuationToken"] = continuation
        response = client.list_objects_v2(**arguments)
        reached_end = False
        for item in response.get("Contents", []):
            key = str(item["Key"])
            if key >= stop_at:
                reached_end = True
                break
            relative = key.removeprefix(f"{root}/")
            parts = relative.split("/")
            if len(parts) != 2 or not _SAMPLE_ID.fullmatch(parts[0]):
                raise ValueError(f"unexpected object under canonical Final: {key}")
            samples.setdefault(parts[0], {})[parts[1]] = int(item["Size"])
        if reached_end or not response.get("IsTruncated"):
            break
        continuation = response.get("NextContinuationToken")
        if not isinstance(continuation, str) or not continuation:
            raise RuntimeError("truncated S3 listing has no continuation token")
    return samples


def remote_sample_exists(
    sample_id: str,
    s3_uri: str,
    *,
    expected_commit: str,
    client,
    candidate: Candidate | None = None,
    known_objects: dict[str, int] | None = None,
) -> bool:
    bucket, root = _parse_s3_uri(s3_uri)
    prefix = f"{root}/{sample_id}/"
    if known_objects is None:
        response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        objects = {
            item["Key"].removeprefix(prefix): int(item["Size"])
            for item in response.get("Contents", [])
        }
    else:
        objects = dict(known_objects)
    if not objects:
        return False
    if set(objects) != set(PUBLISH_FILES) or any(
        size <= 0 for size in objects.values()
    ):
        raise ValueError(
            f"existing remote sample is incomplete: s3://{bucket}/{prefix}"
        )
    prompt = client.get_object(Bucket=bucket, Key=f"{prefix}prompt.txt")["Body"].read()
    _prompt_matches_candidate(prompt, candidate)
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
        canonical_order=True,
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
    known_remote_absent: bool = False,
) -> list[dict[str, Any]]:
    validate_task_sample(
        sample_dir,
        expected_commit=expected_commit,
        candidate=candidate,
    )
    bucket, root = _parse_s3_uri(s3_uri)
    prefix = f"{root}/{sample_dir.name}"
    if not known_remote_absent:
        if remote_sample_exists(
            sample_dir.name,
            s3_uri,
            expected_commit=expected_commit,
            client=client,
            candidate=candidate,
        ):
            return []
        for filename in PUBLISH_FILES:
            key = f"{prefix}/{filename}"
            try:
                client.head_object(Bucket=bucket, Key=key)
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") not in {
                    "404",
                    "NoSuchKey",
                }:
                    raise
            else:
                raise FileExistsError(f"refused to overwrite s3://{bucket}/{key}")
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
            if error.response.get("Error", {}).get("Code") in {
                "PreconditionFailed",
                "412",
            }:
                raise FileExistsError(
                    f"refused to overwrite s3://{bucket}/{key}"
                ) from error
            raise
        version_id = response.get("VersionId")
        if not isinstance(version_id, str) or not version_id:
            raise RuntimeError(
                f"published object has no VersionId: s3://{bucket}/{key}"
            )
        head = client.head_object(
            Bucket=bucket,
            Key=key,
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        if (
            int(head["ContentLength"]) != path.stat().st_size
            or head.get("ChecksumSHA256") != checksum
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("Metadata", {}).get("sha256") != sha256
        ):
            raise RuntimeError(
                f"published object failed exact readback: s3://{bucket}/{key}"
            )
        receipts.append(
            {
                "uri": f"s3://{bucket}/{key}",
                "bytes": path.stat().st_size,
                "sha256": sha256,
                "version_id": version_id,
            }
        )
    return receipts
