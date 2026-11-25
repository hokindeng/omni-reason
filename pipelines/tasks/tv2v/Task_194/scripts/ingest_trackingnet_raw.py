#!/usr/bin/env python3
"""Audit and ingest official TrackingNet train sequences without overwriting Raw.

The script keeps the official per-chunk zip/annotation artifacts and adds one
small stable descriptor per sequence. It downloads only bounded per-worker
temporary files, so a complete intake does not require dataset-sized local disk.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import boto3
import requests
from botocore.config import Config
from botocore.exceptions import ClientError
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.hf_api import RepoFile
from PIL import Image


REPO_ID = "SilvioGiancola/TrackingNet"
REPO_REVISION = "73fab8edc3a84ef7c35b3c4e68dca58e50627935"
RAW_SCHEMA = "task194-trackingnet-raw-sequence/1"
DEFAULT_PREFIX = "raw/taxonomy/Task_194_tracking_error_correction_data-pipeline"
VALID_CHUNKS = ("TRAIN_0", "TRAIN_1", "TRAIN_2")
STEM_RE = re.compile(r"^[A-Za-z0-9_-]+$")
FRAME_RE = re.compile(r"^(?P<index>[0-9]+)\.(?:jpg|jpeg)$", re.IGNORECASE)
_LOG_LOCK = threading.Lock()


@dataclass(frozen=True)
class UpstreamArtifact:
    path: str
    size: int
    sha256: str | None


@dataclass(frozen=True)
class SequencePair:
    chunk: str
    sequence_id: str
    frames: UpstreamArtifact
    annotation: UpstreamArtifact


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lfs_sha256(item: RepoFile) -> str | None:
    lfs = getattr(item, "lfs", None)
    if lfs is None:
        return None
    value = getattr(lfs, "sha256", None)
    return str(value) if value else None


def build_inventory(chunks: Iterable[str]) -> list[SequencePair]:
    api = HfApi()
    pairs: list[SequencePair] = []
    for chunk in chunks:
        files = [
            item
            for item in api.list_repo_tree(
                REPO_ID,
                path_in_repo=chunk,
                recursive=True,
                revision=REPO_REVISION,
                repo_type="dataset",
            )
            if isinstance(item, RepoFile)
        ]
        zips: dict[str, UpstreamArtifact] = {}
        annotations: dict[str, UpstreamArtifact] = {}
        for item in files:
            name = Path(item.path).name
            if item.path.startswith(f"{chunk}/zips/") and name.endswith(".zip"):
                stem = name[:-4]
                zips[stem] = UpstreamArtifact(
                    item.path, int(item.size), lfs_sha256(item)
                )
            elif item.path.startswith(f"{chunk}/anno/") and name.endswith(".txt"):
                stem = name[:-4]
                annotations[stem] = UpstreamArtifact(
                    item.path, int(item.size), lfs_sha256(item)
                )
        missing_zip = sorted(set(annotations) - set(zips))
        missing_annotation = sorted(set(zips) - set(annotations))
        if missing_zip or missing_annotation:
            raise RuntimeError(
                f"{chunk} inventory mismatch: missing_zip={missing_zip[:5]} "
                f"missing_annotation={missing_annotation[:5]}"
            )
        if len(zips) != 2511:
            raise RuntimeError(f"{chunk} expected 2511 pairs, observed {len(zips)}")
        for stem in sorted(zips):
            if not STEM_RE.fullmatch(stem):
                raise RuntimeError(f"unsafe sequence stem: {stem!r}")
            pairs.append(SequencePair(chunk, stem, zips[stem], annotations[stem]))
    pairs.sort(key=lambda item: (item.sequence_id, item.chunk))
    if len({(item.chunk, item.sequence_id) for item in pairs}) != len(pairs):
        raise RuntimeError("duplicate (chunk, sequence_id) in official inventory")
    return pairs


def download_artifact(
    artifact: UpstreamArtifact, destination: Path, retries: int
) -> str:
    url = hf_hub_url(
        REPO_ID,
        filename=artifact.path,
        repo_type="dataset",
        revision=REPO_REVISION,
    )
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        digest = hashlib.sha256()
        received = 0
        destination.unlink(missing_ok=True)
        try:
            with requests.get(url, stream=True, timeout=(30, 600)) as response:
                response.raise_for_status()
                with destination.open("xb") as handle:
                    for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if not block:
                            continue
                        handle.write(block)
                        digest.update(block)
                        received += len(block)
            if received != artifact.size:
                raise RuntimeError(
                    f"size mismatch for {artifact.path}: expected {artifact.size}, got {received}"
                )
            observed = digest.hexdigest()
            if artifact.sha256 and observed != artifact.sha256:
                raise RuntimeError(
                    f"SHA-256 mismatch for {artifact.path}: expected {artifact.sha256}, got {observed}"
                )
            return observed
        except Exception as exc:  # retries are recorded in the final result
            last_error = exc
            destination.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(30, 2**attempt))
    raise RuntimeError(
        f"download failed after {retries} attempts: {artifact.path}: {last_error}"
    )


def audit_zip(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        indexes: list[int] = []
        by_index: dict[int, zipfile.ZipInfo] = {}
        unexpected: list[str] = []
        for info in infos:
            match = FRAME_RE.fullmatch(Path(info.filename).name)
            if not match or Path(info.filename).parent != Path("."):
                unexpected.append(info.filename)
                continue
            index = int(match.group("index"))
            if index in by_index:
                raise RuntimeError(f"duplicate numeric frame index {index}")
            indexes.append(index)
            by_index[index] = info
        if unexpected:
            raise RuntimeError(f"unexpected zip members: {unexpected[:5]}")
        indexes.sort()
        if indexes != list(range(len(indexes))):
            raise RuntimeError(
                f"numeric frame sequence is not contiguous 0..N-1: first={indexes[:5]} last={indexes[-5:]}"
            )
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise RuntimeError(f"ZIP CRC failure: {corrupt_member}")
        sampled_dimensions: list[list[int]] = []
        if indexes:
            sample_indexes = sorted(
                {indexes[0], indexes[len(indexes) // 2], indexes[-1]}
            )
            for index in sample_indexes:
                with archive.open(by_index[index]) as handle:
                    with Image.open(handle) as image:
                        image.load()
                        sampled_dimensions.append([int(image.width), int(image.height)])
        if not indexes:
            raise RuntimeError("zip contains no JPEG frames")
        return {
            "frame_count": len(indexes),
            "first_frame_index": indexes[0],
            "last_frame_index": indexes[-1],
            "sampled_dimensions": sampled_dimensions,
            "zip_crc": "pass",
            "sampled_jpeg_decode": "pass",
        }


def audit_annotation(path: Path) -> dict[str, Any]:
    boxes: list[list[float]] = []
    nonpositive = 0
    out_of_frame_origin = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                raise RuntimeError(f"blank annotation line {line_number}")
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 4:
                raise RuntimeError(
                    f"annotation line {line_number} has {len(parts)} values"
                )
            try:
                box = [float(part) for part in parts]
            except ValueError as exc:
                raise RuntimeError(
                    f"annotation line {line_number} is not numeric"
                ) from exc
            if not all(math.isfinite(value) for value in box):
                raise RuntimeError(
                    f"annotation line {line_number} contains non-finite values"
                )
            if box[2] <= 0 or box[3] <= 0:
                nonpositive += 1
            if box[0] < 0 or box[1] < 0:
                out_of_frame_origin += 1
            boxes.append(box)
    if not boxes:
        raise RuntimeError("annotation file is empty")
    return {
        "box_count": len(boxes),
        "nonpositive_box_count": nonpositive,
        "negative_origin_box_count": out_of_frame_origin,
        "parse": "pass",
    }


def s3_keys(prefix: str, pair: SequencePair) -> dict[str, str]:
    base = f"{prefix.rstrip('/')}/{pair.chunk}"
    return {
        "frames": f"{base}/zips/{pair.sequence_id}.zip",
        "annotation": f"{base}/anno/{pair.sequence_id}.txt",
        "descriptor": f"{base}/sequences/{pair.sequence_id}/source.json",
    }


def head_or_none(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def verify_existing(
    client: Any, bucket: str, key: str, expected_size: int, expected_sha256: str | None
) -> bool:
    head = head_or_none(client, bucket, key)
    if head is None:
        return False
    if int(head["ContentLength"]) != expected_size:
        raise RuntimeError(
            f"existing object size mismatch s3://{bucket}/{key}: "
            f"expected {expected_size}, got {head['ContentLength']}"
        )
    stored_sha = head.get("Metadata", {}).get("sha256")
    if expected_sha256 and stored_sha != expected_sha256:
        raise RuntimeError(
            f"existing object SHA metadata mismatch s3://{bucket}/{key}: "
            f"expected {expected_sha256}, got {stored_sha}"
        )
    return True


def put_if_absent(
    client: Any,
    *,
    bucket: str,
    key: str,
    path: Path | None = None,
    body: bytes | None = None,
    content_type: str,
    sha256: str,
    upstream_path: str,
) -> str:
    if (path is None) == (body is None):
        raise ValueError("provide exactly one of path or body")
    size = path.stat().st_size if path is not None else len(body or b"")
    if verify_existing(client, bucket, key, size, sha256):
        return "verified-existing"
    metadata = {
        "sha256": sha256,
        "upstream-revision": REPO_REVISION,
        "upstream-path": upstream_path,
    }
    payload = path.open("rb") if path is not None else body
    try:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=payload,
            ContentLength=size,
            ContentType=content_type,
            Metadata=metadata,
            IfNoneMatch="*",
        )
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"PreconditionFailed", "412"} and verify_existing(
            client, bucket, key, size, sha256
        ):
            return "verified-race-existing"
        raise
    finally:
        if path is not None and hasattr(payload, "close"):
            payload.close()
    return "uploaded"


def process_pair(
    pair: SequencePair,
    *,
    bucket: str,
    prefix: str,
    profile: str,
    region: str,
    work_dir: Path,
    retries: int,
) -> dict[str, Any]:
    started = time.monotonic()
    session = boto3.Session(profile_name=profile, region_name=region)
    client = session.client(
        "s3",
        region_name=region,
        config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
    )
    keys = s3_keys(prefix, pair)
    descriptor_head = head_or_none(client, bucket, keys["descriptor"])
    if descriptor_head is not None:
        descriptor = json.loads(
            client.get_object(Bucket=bucket, Key=keys["descriptor"])["Body"].read()
        )
        if (
            descriptor.get("schema_version") == RAW_SCHEMA
            and descriptor.get("upstream", {}).get("revision") == REPO_REVISION
            and descriptor.get("sequence_id") == pair.sequence_id
            and descriptor.get("chunk") == pair.chunk
        ):
            verify_existing(
                client,
                bucket,
                keys["frames"],
                pair.frames.size,
                descriptor["artifacts"]["frames_zip"]["sha256"],
            )
            verify_existing(
                client,
                bucket,
                keys["annotation"],
                pair.annotation.size,
                descriptor["artifacts"]["annotation"]["sha256"],
            )
            return {
                "status": "verified-existing",
                "chunk": pair.chunk,
                "sequence_id": pair.sequence_id,
                "frame_count": descriptor["audit"]["frame_count"],
                "box_count": descriptor["audit"]["box_count"],
                "window_count": descriptor["audit"]["window_count"],
                "seconds": round(time.monotonic() - started, 3),
            }
        raise RuntimeError(
            f"existing descriptor identity mismatch: s3://{bucket}/{keys['descriptor']}"
        )

    with tempfile.TemporaryDirectory(
        dir=work_dir, prefix=f"{pair.chunk}-{pair.sequence_id}-"
    ) as temp:
        temp_root = Path(temp)
        frames_path = temp_root / "frames.zip"
        annotation_path = temp_root / "annotation.txt"
        frames_sha = download_artifact(pair.frames, frames_path, retries)
        annotation_sha = download_artifact(pair.annotation, annotation_path, retries)
        zip_audit = audit_zip(frames_path)
        annotation_audit = audit_annotation(annotation_path)
        frame_count = int(zip_audit["frame_count"])
        box_count = int(annotation_audit["box_count"])
        pair_status = "pass" if frame_count == box_count else "frame_box_count_mismatch"
        window_count = min(2, frame_count // 180) if pair_status == "pass" else 0
        complete_spans_over_cap = max(0, (frame_count // 180) - 2)
        upload_states = {
            "frames_zip": put_if_absent(
                client,
                bucket=bucket,
                key=keys["frames"],
                path=frames_path,
                content_type="application/zip",
                sha256=frames_sha,
                upstream_path=pair.frames.path,
            ),
            "annotation": put_if_absent(
                client,
                bucket=bucket,
                key=keys["annotation"],
                path=annotation_path,
                content_type="text/plain; charset=utf-8",
                sha256=annotation_sha,
                upstream_path=pair.annotation.path,
            ),
        }
        descriptor = {
            "schema_version": RAW_SCHEMA,
            "dataset": "TrackingNet",
            "split": "train",
            "chunk": pair.chunk,
            "sequence_id": pair.sequence_id,
            "source_uri": f"s3://{bucket}/{prefix.rstrip('/')}/{pair.chunk}/sequences/{pair.sequence_id}/",
            "upstream": {
                "repository": REPO_ID,
                "revision": REPO_REVISION,
            },
            "artifacts": {
                "frames_zip": {
                    "uri": f"s3://{bucket}/{keys['frames']}",
                    "bytes": pair.frames.size,
                    "sha256": frames_sha,
                    "upstream_path": pair.frames.path,
                },
                "annotation": {
                    "uri": f"s3://{bucket}/{keys['annotation']}",
                    "bytes": pair.annotation.size,
                    "sha256": annotation_sha,
                    "upstream_path": pair.annotation.path,
                },
            },
            "audit": {
                "status": pair_status,
                **zip_audit,
                **annotation_audit,
                "source_fps": 30.0,
                "source_fps_method": "official-ytbb-decode-cadence-pending-cross-chunk-anchor-audit",
                "window_count": window_count,
                "unused_incomplete_tail_frames": frame_count % 180,
                "complete_spans_unused_due_to_two_window_cap": complete_spans_over_cap,
                "frames_unused_due_to_two_window_cap": complete_spans_over_cap * 180,
            },
        }
        descriptor_bytes = canonical_json_bytes(descriptor)
        descriptor_sha = hashlib.sha256(descriptor_bytes).hexdigest()
        upload_states["descriptor"] = put_if_absent(
            client,
            bucket=bucket,
            key=keys["descriptor"],
            body=descriptor_bytes,
            content_type="application/json",
            sha256=descriptor_sha,
            upstream_path=f"derived-from:{pair.frames.path}+{pair.annotation.path}",
        )
    return {
        "status": "ingested",
        "chunk": pair.chunk,
        "sequence_id": pair.sequence_id,
        "frame_count": frame_count,
        "box_count": box_count,
        "window_count": window_count,
        "pair_status": pair_status,
        "frames_bytes": pair.frames.size,
        "annotation_bytes": pair.annotation.size,
        "upload_states": upload_states,
        "seconds": round(time.monotonic() - started, 3),
    }


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    encoded = canonical_json_bytes(value)
    with _LOG_LOCK:
        with path.open("ab") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument(
        "--chunks", nargs="+", choices=VALID_CHUNKS, default=list(VALID_CHUNKS)
    )
    parser.add_argument("--sequence-id", action="append", default=[])
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--result-jsonl", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_sequences is not None and args.max_sequences < 1:
        raise SystemExit("--max-sequences must be >= 1")
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("--workers must be in [1,16]")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.result_jsonl.parent.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory(args.chunks)
    if args.sequence_id:
        wanted = set(args.sequence_id)
        inventory = [pair for pair in inventory if pair.sequence_id in wanted]
        observed = {pair.sequence_id for pair in inventory}
        if observed != wanted:
            raise SystemExit(f"unknown sequence IDs: {sorted(wanted - observed)}")
    if args.max_sequences is not None:
        inventory = inventory[: args.max_sequences]
    print(
        json.dumps(
            {
                "event": "inventory",
                "pairs": len(inventory),
                "revision": REPO_REVISION,
                "bucket": args.bucket,
                "prefix": args.prefix,
                "workers": args.workers,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    failures = 0
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_pair = {
            executor.submit(
                process_pair,
                pair,
                bucket=args.bucket,
                prefix=args.prefix,
                profile=args.profile,
                region=args.region,
                work_dir=args.work_dir,
                retries=args.retries,
            ): pair
            for pair in inventory
        }
        for future in concurrent.futures.as_completed(future_to_pair):
            pair = future_to_pair[future]
            completed += 1
            try:
                result = future.result()
            except Exception as exc:
                failures += 1
                result = {
                    "status": "failed",
                    "chunk": pair.chunk,
                    "sequence_id": pair.sequence_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            append_jsonl(args.result_jsonl, result)
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "completed": completed,
                        "total": len(inventory),
                        "failures": failures,
                        **result,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "event": "complete",
                "total": len(inventory),
                "completed": completed,
                "failures": failures,
                "result_jsonl": str(args.result_jsonl),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
