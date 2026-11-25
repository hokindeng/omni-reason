"""Deterministic Workflow 3.5 generator for Task_31 MM-AU samples."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import cv2
import numpy as np
from botocore.config import Config
from botocore.exceptions import ClientError
from core import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .annotations import Candidate, annotation_inventory_digest, build_candidates
from .config import (
    CAP_ANNOTATION_KEY,
    DADA_ANNOTATION_KEY,
    FINAL_URI,
    GROUP_ORDER,
    OUTPUT_FPS,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_BUCKET,
    REGION,
    TASK_ID,
    TASK_NAME,
    TASK_SLUG,
    WINDOW_FRAMES,
)
from .source_stream import (
    FramePayload,
    iter_s3_group_payloads,
    load_local_payload,
    source_inventory,
)

WORKFLOW = "engineering-workflow/3.5.0"
RUN_SCHEMA = "tv2v-generation-run-manifest/1"
ORDER = "archive-group-then-accident-type-then-video-id-ascending"
EXPECTED_ANNOTATION_SHA256 = {
    CAP_ANNOTATION_KEY: "1b5b1fa1095b570f0a329743dbe469fedbbaf169de5f66ffc9de37c93bd345f8",
    DADA_ANNOTATION_KEY: "4be873b514dc418a9fb32f94707f38c0df9146a08cdfe06793019afee7cae232",
}
S3_CLIENT_CONFIG = Config(
    connect_timeout=60,
    read_timeout=300,
    retries={"mode": "adaptive", "max_attempts": 10},
)
FOUR_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def record_digest(value: dict[str, Any], field: str) -> str:
    copy = dict(value)
    copy.pop(field, None)
    return hashlib.sha256(canonical_json(copy).encode("utf-8")).hexdigest()


def write_json_new(path: Path, value: Any) -> None:
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"refusing to overwrite different file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_root(task_root: Path) -> Path:
    result = subprocess.run(
        ["git", "-C", str(task_root), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return Path(result.stdout.strip())


def git_tree_digest(repository: Path, commit: str, paths: Sequence[str]) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "ls-tree",
            "-r",
            "--full-tree",
            "-z",
            commit,
            "--",
            *paths,
        ],
        check=True,
        capture_output=True,
    )
    records: list[dict[str, str]] = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        header, path_bytes = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path_bytes.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("task tree is empty")
    return sha256_bytes(canonical_json(records).encode("utf-8"))


def _download_annotation(client: Any, key: str, directory: Path) -> Path:
    destination = directory / Path(key).name
    expected = EXPECTED_ANNOTATION_SHA256[key]
    if destination.exists():
        if sha256_file(destination) != expected:
            raise ValueError(f"annotation cache digest mismatch: {destination}")
        return destination
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, prefix="annotation-", delete=False) as temp:
        temp_path = Path(temp.name)
        client.download_fileobj(RAW_BUCKET, key, temp)
    if sha256_file(temp_path) != expected:
        raise ValueError(f"downloaded annotation digest mismatch: {key}")
    os.replace(temp_path, destination)
    return destination


def annotation_paths(
    client: Any,
    cache_dir: Path,
    supplied_dir: Path | None,
) -> tuple[Path, Path]:
    if supplied_dir is not None:
        cap = supplied_dir / Path(CAP_ANNOTATION_KEY).name
        dada = supplied_dir / Path(DADA_ANNOTATION_KEY).name
        for key, path in ((CAP_ANNOTATION_KEY, cap), (DADA_ANNOTATION_KEY, dada)):
            if not path.is_file() or sha256_file(path) != EXPECTED_ANNOTATION_SHA256[key]:
                raise ValueError(f"supplied annotation is missing or not authoritative: {path}")
        return cap, dada
    return (
        _download_annotation(client, CAP_ANNOTATION_KEY, cache_dir),
        _download_annotation(client, DADA_ANNOTATION_KEY, cache_dir),
    )


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None,
    sample_ids: Sequence[str],
) -> list[Candidate]:
    if num_samples is not None and sample_ids:
        raise ValueError("--num-samples and --sample-id are mutually exclusive")
    if num_samples is not None:
        if num_samples < 1 or num_samples > len(candidates):
            raise ValueError(f"--num-samples must be in 1..{len(candidates)}")
        return list(candidates[:num_samples])
    if sample_ids:
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("--sample-id values must be unique")
        requested = set(sample_ids)
        selected = [item for item in candidates if item.sample_id in requested]
        missing = sorted(requested - {item.sample_id for item in selected})
        if missing:
            raise ValueError(f"unknown sample IDs: {missing}")
        return selected
    return list(candidates)


def _decode_source_frames(values: Sequence[bytes]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    output_height: int | None = None
    for index, value in enumerate(values):
        frame = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"source frame {index} cannot be decoded")
        height, width = frame.shape[:2]
        if height < 2 or width < 2:
            raise ValueError(f"source frame {index} is too small")
        proposed_height = max(2, round(height * OUTPUT_WIDTH / width))
        proposed_height += proposed_height % 2
        output_height = output_height or proposed_height
        if proposed_height != output_height:
            raise ValueError("source sequence changes aspect ratio")
        frames.append(
            cv2.resize(
                frame,
                (OUTPUT_WIDTH, output_height),
                interpolation=cv2.INTER_AREA,
            )
        )
    if len(frames) != WINDOW_FRAMES:
        raise ValueError(f"expected {WINDOW_FRAMES} source frames, got {len(frames)}")
    return frames


def _encode_video(frames: Sequence[np.ndarray], destination: Path) -> None:
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(OUTPUT_FPS),
        "-i",
        "pipe:0",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode('utf-8', errors='replace')}")


def _probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = (int(part) for part in stream["r_frame_rate"].split("/"))
    observed = {
        "codec": stream["codec_name"],
        "pix_fmt": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "num_frames": int(stream["nb_read_frames"]),
    }
    if observed["codec"] != "h264" or observed["pix_fmt"] != "yuv420p":
        raise ValueError(f"noncanonical video codec or pixel format: {path}")
    if observed["width"] != OUTPUT_WIDTH or observed["num_frames"] != WINDOW_FRAMES:
        raise ValueError(f"noncanonical video geometry or frame count: {path}")
    if abs(observed["fps"] - OUTPUT_FPS) > 1e-9:
        raise ValueError(f"noncanonical video frame rate: {path}")
    return observed


def _decoded_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


def _video_semantic_checks(
    path: Path,
    source_frames: Sequence[np.ndarray],
) -> dict[str, Any]:
    decoded = _decoded_frames(path)
    if len(decoded) != WINDOW_FRAMES:
        raise ValueError(f"decoded frame count mismatch: {path}")
    mean_absolute_errors = [
        float(np.mean(np.abs(actual.astype(np.int16) - source.astype(np.int16))))
        for actual, source in zip(decoded, source_frames)
    ]
    if max(mean_absolute_errors) > 15.0:
        raise ValueError(f"encoded video differs unexpectedly from source frames: {path}")
    temporal_differences = [
        float(np.mean(np.abs(decoded[index].astype(np.int16) - decoded[index - 1].astype(np.int16))))
        for index in range(1, len(decoded))
    ]
    if max(temporal_differences) <= 0.05:
        raise ValueError(f"video appears completely frozen: {path}")
    if min(float(np.std(frame)) for frame in decoded) <= 0.25:
        raise ValueError(f"video contains a blank frame: {path}")
    return {
        "max_source_decode_mae": round(max(mean_absolute_errors), 6),
        "max_adjacent_frame_mae": round(max(temporal_differences), 6),
        "minimum_frame_stddev": round(min(float(np.std(frame)) for frame in decoded), 6),
    }


def _metadata(
    payload: FramePayload,
    commit: str,
    input_probe: dict[str, Any],
    target_probe: dict[str, Any],
) -> dict[str, Any]:
    candidate = payload.candidate
    optional = {
        "instruction": PROMPT,
        "transformation": {
            "kind": "causal_completion",
            "window_frames": WINDOW_FRAMES,
            "boundary": "annotated-collision-onset-t_co",
            "input_role": "collision-onset-and-immediate-aftermath",
            "target_role": "immediately-pre-collision-in-chronological-order",
        },
        **candidate.optional_metadata(
            target_source_sha256=payload.target_source_sha256,
            input_source_sha256=payload.input_source_sha256,
            actual_total_frames=payload.actual_total_frames,
            first_frame_name=payload.first_frame_name,
            last_frame_name=payload.last_frame_name,
        ),
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": candidate.source_dataset,
            "split": "raw",
            "sample_id": candidate.source_sample_id,
            "uri": candidate.source_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": input_probe["width"],
                "height": input_probe["height"],
                "fps": input_probe["fps"],
                "num_frames": input_probe["num_frames"],
            },
            "target": {
                "file": "target_video.mp4",
                "width": target_probe["width"],
                "height": target_probe["height"],
                "fps": target_probe["fps"],
                "num_frames": target_probe["num_frames"],
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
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


def validate_sample(
    directory: Path,
    expected_commit: str,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    sample_id = expected_sample_id or directory.name
    observed_names = sorted(path.name for path in directory.iterdir() if path.is_file())
    if observed_names != sorted(FOUR_FILES):
        raise ValueError(f"{directory} must contain exactly the canonical four files")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != PROMPT + "\n":
        raise ValueError(f"prompt mismatch: {directory}")
    metadata_text = (directory / "metadata.json").read_text(encoding="utf-8")
    metadata = json.loads(metadata_text)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    probes = {
        role: _probe_video(directory / f"{role}_video.mp4")
        for role in ("input", "target")
    }
    for role in ("input", "target"):
        declared = metadata["media"][role]
        for field in ("width", "height", "fps", "num_frames"):
            if declared[field] != probes[role][field]:
                raise ValueError(f"metadata media mismatch: {directory}:{role}:{field}")
    return {
        "sample_id": sample_id,
        "files": {
            name: {
                "bytes": (directory / name).stat().st_size,
                "sha256": sha256_file(directory / name),
            }
            for name in FOUR_FILES
        },
        "metadata": metadata,
        "media": probes,
    }


def generate_sample(
    payload: FramePayload,
    output_root: Path,
    expected_commit: str,
) -> dict[str, Any]:
    destination = output_root / payload.candidate.sample_id
    if destination.exists():
        return validate_sample(destination, expected_commit)
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{payload.candidate.sample_id}-", dir=output_root))
    try:
        target_frames = _decode_source_frames(payload.target_frames)
        input_frames = _decode_source_frames(payload.input_frames)
        _encode_video(input_frames, staging / "input_video.mp4")
        _encode_video(target_frames, staging / "target_video.mp4")
        input_probe = _probe_video(staging / "input_video.mp4")
        target_probe = _probe_video(staging / "target_video.mp4")
        semantic = {
            "input": _video_semantic_checks(staging / "input_video.mp4", input_frames),
            "target": _video_semantic_checks(staging / "target_video.mp4", target_frames),
        }
        metadata = _metadata(payload, expected_commit, input_probe, target_probe)
        (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result = validate_sample(
            staging,
            expected_commit,
            expected_sample_id=payload.candidate.sample_id,
        )
        result["generation_checks"] = semantic
        os.replace(staging, destination)
        return result
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 URI: {uri}")
    key = parsed.path.lstrip("/")
    if key and not key.endswith("/"):
        key += "/"
    return parsed.netloc, key


def _remote_sha256(client: Any, bucket: str, key: str) -> tuple[int, str]:
    response = client.get_object(Bucket=bucket, Key=key)
    digest = hashlib.sha256()
    total = 0
    try:
        for block in iter(lambda: response["Body"].read(1024 * 1024), b""):
            total += len(block)
            digest.update(block)
    finally:
        response["Body"].close()
    return total, digest.hexdigest()


def put_new_or_identical(
    client: Any,
    *,
    bucket: str,
    key: str,
    value: bytes,
    content_type: str,
) -> str:
    digest = sha256_bytes(value)
    try:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=value,
            ContentType=content_type,
            IfNoneMatch="*",
            ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
        )
        return "created"
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code not in {"PreconditionFailed", "412"} and status != 412:
            raise
    remote_bytes, remote_digest = _remote_sha256(client, bucket, key)
    if remote_bytes != len(value) or remote_digest != digest:
        raise ValueError(f"refusing to overwrite different S3 object: s3://{bucket}/{key}")
    return "existing-identical"


def upload_file_new_or_identical(
    client: Any,
    *,
    bucket: str,
    key: str,
    path: Path,
) -> str:
    content_type = {
        ".mp4": "video/mp4",
        ".json": "application/json",
        ".txt": "text/plain; charset=utf-8",
    }.get(path.suffix.lower(), "application/octet-stream")
    return put_new_or_identical(
        client,
        bucket=bucket,
        key=key,
        value=path.read_bytes(),
        content_type=content_type,
    )


def list_prefix_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    paginator = client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(item["Key"] for item in page.get("Contents", []))
    return sorted(keys)


def upload_samples(
    client: Any,
    output_root: Path,
    output_uri: str,
    sample_ids: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    bucket, prefix = parse_s3_uri(output_uri)
    inventory: list[dict[str, Any]] = []
    events: list[dict[str, str]] = []
    for sample_id in sample_ids:
        sample_prefix = f"{prefix}{sample_id}/"
        expected_keys = [f"{sample_prefix}{name}" for name in FOUR_FILES]
        for name, key in zip(FOUR_FILES, expected_keys):
            path = output_root / sample_id / name
            status = upload_file_new_or_identical(
                client,
                bucket=bucket,
                key=key,
                path=path,
            )
            events.append({"key": key, "status": status})
            inventory.append(
                {
                    "key": f"{sample_id}/{name}",
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        observed_keys = list_prefix_keys(client, bucket, sample_prefix)
        if observed_keys != sorted(expected_keys):
            raise ValueError(f"remote sample is not exactly four files: s3://{bucket}/{sample_prefix}")
    return sorted(inventory, key=lambda item: item["key"]), events


def _tool_versions() -> tuple[str, dict[str, str]]:
    ffmpeg = subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()[0]
    tools = {
        name: importlib.metadata.version(name)
        for name in ("boto3", "numpy", "opencv-python-headless", "openpyxl", "xlrd")
    }
    return ffmpeg, tools


def _source_inventory_for_local(
    annotation_files: Sequence[Path],
    raw_root: Path,
) -> list[dict[str, Any]]:
    paths = [*annotation_files, *(path for path in raw_root.rglob("*") if path.is_file())]
    return [
        {
            "key": path.relative_to(raw_root.parent).as_posix()
            if path.is_relative_to(raw_root.parent)
            else path.name,
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
            "version_id": sha256_file(path),
        }
        for path in sorted(paths)
    ]


def _config(
    *,
    run_scope: str,
    selected: Sequence[Candidate],
    selection_mode: str,
    execution_plan: str,
) -> dict[str, Any]:
    return {
        "task": TASK_SLUG,
        "run_scope": run_scope,
        "window_frames": WINDOW_FRAMES,
        "output_fps": OUTPUT_FPS,
        "output_width": OUTPUT_WIDTH,
        "frame_transform": {
            "mode": "aspect-preserving-area-resize",
            "output_width": OUTPUT_WIDTH,
        },
        "video_codec": "libx264-crf20-yuv420p",
        "prompt": PROMPT,
        "selection_mode": selection_mode,
        "sample_ids": [item.sample_id for item in selected],
        "execution_plan": execution_plan,
    }


def _identity_arguments(
    *,
    run_scope: str,
    selected: Sequence[Candidate],
    num_samples: int | None,
    execution_plan: str,
) -> list[str]:
    values = ["--run-scope", run_scope]
    if num_samples is not None:
        values.extend(["--num-samples", str(num_samples)])
    else:
        for item in selected:
            values.extend(["--sample-id", item.sample_id])
    values.extend(["--execution-plan", execution_plan])
    return values


def _run_id(identity: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json(identity).encode("utf-8"))


def _audit_uri(run_id: str, run_scope: str) -> str:
    label = "gate-b" if run_scope == "validation" else "gate-c-audit"
    return f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_SLUG}/runs/{run_id}/{label}/_audit/"


def _output_uri(run_id: str, run_scope: str) -> str:
    if run_scope == "full":
        return FINAL_URI
    return f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_SLUG}/runs/{run_id}/gate-b/"


def _inventory_document(kind: str, values: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": f"task31-{kind}-inventory/1",
        "task": TASK_SLUG,
        "objects": list(values),
    }


def _render_payloads(
    client: Any,
    selected: Sequence[Candidate],
    raw_root: Path | None,
) -> Iterable[FramePayload]:
    by_group = {name: [] for name in GROUP_ORDER}
    for item in selected:
        by_group[item.archive_group].append(item)
    for group_name in GROUP_ORDER:
        group_candidates = by_group[group_name]
        if not group_candidates:
            continue
        if raw_root is not None:
            for candidate in group_candidates:
                yield load_local_payload(raw_root, candidate)
        else:
            # Archive member order is intentionally not a semantic order. Yield
            # promptly to keep Full memory bounded; stable IDs and inventory are
            # restored to canonical candidate order after each payload is emitted.
            yield from iter_s3_group_payloads(client, group_name, group_candidates)


def run(args: argparse.Namespace) -> dict[str, Any]:
    task_root = Path(__file__).resolve().parents[2]
    repo = repository_root(task_root)
    task_root_relative = task_root.relative_to(repo).as_posix()
    entrypoint = (Path(task_root_relative) / "scripts/generate.py").as_posix()
    commit = resolve_clean_commit(repo) if not args.allow_dirty_test else subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if args.run_scope == "full" and not args.allow_final_write:
        raise ValueError("Full generation requires --allow-final-write")
    if args.upload and args.raw_root is not None:
        raise ValueError("formal S3 publication cannot use --raw-root")
    if args.publish_existing and (
        not args.upload
        or args.generation_manifest is None
        or args.source_inventory is None
    ):
        raise ValueError(
            "--publish-existing requires --upload, --generation-manifest, and "
            "--source-inventory"
        )
    if not args.publish_existing and (
        args.generation_manifest is not None or args.source_inventory is not None
    ):
        raise ValueError(
            "--generation-manifest/--source-inventory are valid only with "
            "--publish-existing"
        )

    session = boto3.session.Session(region_name=REGION, profile_name=args.aws_profile)
    client = session.client("s3", config=S3_CLIENT_CONFIG)
    work_dir = args.work_dir.resolve()
    supplied_annotations = args.annotation_dir.resolve() if args.annotation_dir else None
    cap_path, dada_path = annotation_paths(
        client,
        work_dir / "annotation-cache",
        supplied_annotations,
    )
    candidates, exclusions = build_candidates(cap_path, dada_path)
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        sample_ids=args.sample_id,
    )
    selection_mode = "first-n" if args.num_samples is not None else (
        "explicit-representative-ids" if args.sample_id else "all-candidates"
    )
    groups = [name for name in GROUP_ORDER if any(item.archive_group == name for item in selected)]
    if args.source_inventory is not None:
        source_inventory_bytes = args.source_inventory.read_bytes()
        source_document = json.loads(source_inventory_bytes)
        source_values = source_document.get("objects")
        if (
            source_document.get("schema_version") != "task31-source-inventory/1"
            or source_document.get("task") != TASK_SLUG
            or not isinstance(source_values, list)
            or not source_values
        ):
            raise ValueError("supplied source inventory is not canonical Task_31 data")
    elif args.raw_root is None:
        source_values = source_inventory(client, groups)
        if any(not item.get("version_id") for item in source_values):
            raise ValueError("formal source inventory requires S3 VersionId for every object")
        source_document = _inventory_document("source", source_values)
        source_inventory_bytes = (json.dumps(source_document, indent=2) + "\n").encode(
            "utf-8"
        )
    else:
        source_values = _source_inventory_for_local(
            (cap_path, dada_path),
            args.raw_root.resolve(),
        )
        source_document = _inventory_document("source", source_values)
        source_inventory_bytes = (json.dumps(source_document, indent=2) + "\n").encode(
            "utf-8"
        )
    source_digest = sha256_bytes(source_inventory_bytes)

    requirement_path = task_root / "requirements.txt"
    config = _config(
        run_scope=args.run_scope,
        selected=selected,
        selection_mode=selection_mode,
        execution_plan=args.execution_plan,
    )
    identity_arguments = _identity_arguments(
        run_scope=args.run_scope,
        selected=selected,
        num_samples=args.num_samples,
        execution_plan=args.execution_plan,
    )
    identity = {
        "code_commit": commit,
        "task_tree_sha256": git_tree_digest(repo, commit, [task_root_relative]),
        "dependency_lock_sha256": sha256_file(requirement_path),
        "container_image_digest": None,
        "source_inventory_sha256": source_digest,
        "entrypoint": entrypoint,
        "arguments": identity_arguments,
        "config_sha256": sha256_bytes(canonical_json(config).encode("utf-8")),
        "seed": None,
        "order": ORDER,
    }
    run_id = _run_id(identity)
    output_uri = _output_uri(run_id, args.run_scope)
    audit_uri = _audit_uri(run_id, args.run_scope)
    run_root = work_dir / "runs" / run_id
    output_root = run_root / "samples"
    output_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    if args.publish_existing:
        for candidate in selected:
            directory = output_root / candidate.sample_id
            if not directory.is_dir():
                raise ValueError(f"computed sample is missing: {directory}")
            results.append(validate_sample(directory, commit))
    else:
        for payload in _render_payloads(client, selected, args.raw_root):
            results.append(generate_sample(payload, output_root, commit))
    results_by_id = {item["sample_id"]: item for item in results}
    if len(results_by_id) != len(results):
        raise ValueError("generation emitted duplicate sample IDs")
    expected_ids = [item.sample_id for item in selected]
    if set(results_by_id) != set(expected_ids):
        raise ValueError("generation output differs from deterministic candidate selection")
    results = [results_by_id[sample_id] for sample_id in expected_ids]

    local_inventory = sorted([
        {
            "key": f"{result['sample_id']}/{name}",
            **result["files"][name],
        }
        for result in results
        for name in FOUR_FILES
    ], key=lambda item: item["key"])
    upload_events: list[dict[str, str]] = []
    resume_events: list[dict[str, str]] = []
    if args.upload:
        remote_inventory, upload_events = upload_samples(
            client,
            output_root,
            output_uri,
            [item.sample_id for item in selected],
        )
        if remote_inventory != local_inventory:
            raise ValueError("remote payload inventory differs from local inventory")
        second_inventory, resume_events = upload_samples(
            client,
            output_root,
            output_uri,
            [item.sample_id for item in selected],
        )
        if second_inventory != local_inventory or any(
            event["status"] != "existing-identical" for event in resume_events
        ):
            raise ValueError("resume/no-overwrite verification failed")

    output_document = _inventory_document("output", local_inventory)
    output_inventory_bytes = (json.dumps(output_document, indent=2) + "\n").encode("utf-8")
    output_digest = sha256_bytes(output_inventory_bytes)
    reproducibility = {
        "schema_version": "task31-reproducibility-audit/1",
        "generation_run_id": run_id,
        "clean_checkout_verified": not args.allow_dirty_test,
        "resume_verified": bool(args.upload),
        "no_overwrite_verified": bool(args.upload),
        "conditional_write": "S3 If-None-Match:* then streamed SHA-256 equality",
        "first_pass_events": upload_events,
        "resume_pass_events": resume_events,
        "sample_validation": [
            {
                "sample_id": item["sample_id"],
                "four_file_valid": True,
                "metadata_1_2_valid": True,
                "media_valid": True,
            }
            for item in results
        ],
    }
    reproducibility_bytes = (json.dumps(reproducibility, indent=2) + "\n").encode("utf-8")
    reproducibility_digest = sha256_bytes(reproducibility_bytes)
    ffmpeg_version, tool_versions = _tool_versions()
    audit_bucket, audit_prefix = parse_s3_uri(audit_uri)
    source_inventory_uri = f"s3://{audit_bucket}/{audit_prefix}source-inventory.json"
    output_inventory_uri = f"s3://{audit_bucket}/{audit_prefix}output-inventory.json"
    reproducibility_uri = f"s3://{audit_bucket}/{audit_prefix}reproducibility-audit.json"
    preserved_environment = None
    if args.generation_manifest is not None:
        generation_draft = json.loads(
            args.generation_manifest.read_text(encoding="utf-8")
        )
        if generation_draft.get("identity") != identity:
            raise ValueError("generation draft identity differs from publisher identity")
        if generation_draft.get("generation_run_id") != run_id:
            raise ValueError("generation draft run ID differs from publisher run ID")
        if generation_draft.get("outputs", {}).get("inventory_sha256") != output_digest:
            raise ValueError("generation draft output inventory differs from computed samples")
        created_at_utc = generation_draft["created_at_utc"]
        preserved_environment = generation_draft["environment"]
    else:
        existing_manifest_path = run_root / "audit" / "generation-run-manifest.json"
        generation_draft = None
    if args.generation_manifest is None and existing_manifest_path.exists():
        existing_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("generation_run_id") != run_id:
            raise ValueError("existing local manifest belongs to a different generation run")
        created_at_utc = existing_manifest["created_at_utc"]
    elif args.generation_manifest is None:
        created_at_utc = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": RUN_SCHEMA,
        "workflow": WORKFLOW,
        "run_scope": args.run_scope,
        "work_type": "pipeline",
        "task": {"id": TASK_ID, "name": TASK_NAME, "root": task_root_relative},
        "identity": identity,
        "environment": preserved_environment
        or {
            "python": platform.python_version(),
            "ffmpeg": ffmpeg_version,
            "tools": tool_versions,
        },
        "sources": {
            "inventory_uri": source_inventory_uri,
            "inventory_sha256": source_digest,
            "object_count": len(source_values),
            "total_bytes": sum(int(item["size"]) for item in source_values),
            "versioned": True,
        },
        "invocation": {
            "command": "python " + entrypoint + " " + " ".join(identity_arguments),
            "config": config,
            "credentials_mode": "environment",
        },
        "outputs": {
            "s3_prefix": output_uri,
            "sample_count": len(selected),
            "payload_object_count": len(local_inventory),
            "payload_bytes": sum(int(item["bytes"]) for item in local_inventory),
            "inventory_uri": output_inventory_uri,
            "inventory_sha256": output_digest,
        },
        "reproducibility": {
            "resume_verified": bool(args.upload),
            "no_overwrite_verified": bool(args.upload),
            "clean_checkout_verified": not args.allow_dirty_test,
            "equivalence": "decoded-frame-identical",
            "audit_uri": reproducibility_uri,
            "audit_sha256": reproducibility_digest,
        },
        "created_at_utc": created_at_utc,
        "generation_run_id": run_id,
        "manifest_digest": "0" * 64,
    }
    manifest["manifest_digest"] = record_digest(manifest, "manifest_digest")
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    audit_dir = run_root / "audit"
    write_json_new(audit_dir / "source-inventory.json", source_document)
    write_json_new(audit_dir / "output-inventory.json", output_document)
    write_json_new(audit_dir / "reproducibility-audit.json", reproducibility)
    write_json_new(audit_dir / "generation-run-manifest.json", manifest)
    write_json_new(
        audit_dir / "candidate-summary.json",
        {
            "schema_version": "task31-candidate-summary/1",
            "candidate_count": len(candidates),
            "exclusions": exclusions,
            "annotation_inventory_sha256": annotation_inventory_digest((cap_path, dada_path)),
            "selected_sample_ids": [item.sample_id for item in selected],
        },
    )
    if args.upload:
        for name, value in (
            ("source-inventory.json", source_inventory_bytes),
            ("output-inventory.json", output_inventory_bytes),
            ("reproducibility-audit.json", reproducibility_bytes),
            ("generation-run-manifest.json", manifest_bytes),
        ):
            put_new_or_identical(
                client,
                bucket=audit_bucket,
                key=f"{audit_prefix}{name}",
                value=value,
                content_type="application/json",
            )
    return {
        "status": "PASS",
        "generation_run_id": run_id,
        "manifest_digest": manifest["manifest_digest"],
        "manifest_path": str(audit_dir / "generation-run-manifest.json"),
        "output_uri": output_uri,
        "sample_count": len(selected),
        "payload_object_count": len(local_inventory),
        "candidate_count": len(candidates),
        "exclusions": exclusions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task_31 fixed-window V2V samples"
    )
    parser.add_argument("--run-scope", choices=("validation", "full"), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--annotation-dir", type=Path)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument(
        "--execution-plan",
        choices=("direct-conditional-publish", "compute-then-conditional-publish"),
        default="direct-conditional-publish",
    )
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--publish-existing", action="store_true")
    parser.add_argument("--generation-manifest", type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--allow-final-write", action="store_true")
    parser.add_argument(
        "--allow-dirty-test",
        action="store_true",
        help="local synthetic tests only; prohibited for formal Validation/Full",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (ClientError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"ERROR: {error}\n")
    print(json.dumps(result, indent=2))
    return 0
