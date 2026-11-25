#!/usr/bin/env python3
"""Offline regression checks for Task 17 Raw-cache identity and safe resume behavior."""

from __future__ import annotations

import json
import tempfile
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import SampleExistsError, TaskSample, media_info, sample_fingerprint, write_sample
from src.pipeline.config import DATASET_DIRECTORY, PROMPT, RAW_URI_PREFIX, canonical_sample_id
from src.pipeline.pipeline import Candidate, _encode_h264, _sample_metadata, generate
from src.pipeline.raw_s3 import _cache_manifest_path, materialize_raw_s3


class _FakeBody:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def iter_chunks(self, chunk_size: int) -> list[bytes]:
        return [self.payload[offset : offset + chunk_size] for offset in range(0, len(self.payload), chunk_size)]


class _FakeS3:
    """Small in-memory S3 double that enforces IfMatch/VersionId download pinning."""

    def __init__(self, payload: bytes, etag: str, version_id: str | None = None) -> None:
        self.payload = payload
        self.etag = etag
        self.version_id = version_id
        self.get_requests: list[dict[str, object]] = []

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        response: dict[str, object] = {"ContentLength": len(self.payload), "ETag": self.etag}
        if self.version_id is not None:
            response["VersionId"] = self.version_id
        return response

    def get_object(self, **request: object) -> dict[str, object]:
        if request.get("IfMatch") not in (None, self.etag):
            raise RuntimeError("download was not pinned to the HeadObject ETag")
        if request.get("VersionId") not in (None, self.version_id):
            raise RuntimeError("download was not pinned to the HeadObject VersionId")
        self.get_requests.append(dict(request))
        return {"Body": _FakeBody(self.payload)}


def check_same_size_etag_change_redownloads() -> None:
    """A changed ETag must invalidate a same-byte-length cache object."""

    with tempfile.TemporaryDirectory() as temporary_directory:
        cache_root = Path(temporary_directory) / "cache"
        client = _FakeS3(b"AAAA", '"etag-v1"')
        first = materialize_raw_s3("s3://example-bucket/raw/simb", cache_root, ("train",), client=client)
        if first.downloaded != ("train.hkl",) or first.reused:
            raise RuntimeError("first Raw materialization must download train.hkl")
        if len(client.get_requests) != 1 or client.get_requests[0].get("IfMatch") != '"etag-v1"':
            raise RuntimeError("unversioned S3 download must use the HeadObject ETag as IfMatch")

        second = materialize_raw_s3("s3://example-bucket/raw/simb", cache_root, ("train",), client=client)
        if second.reused != ("train.hkl",) or len(client.get_requests) != 1:
            raise RuntimeError("matching ETag and cache sidecar must reuse the local object")

        client.payload = b"BBBB"  # Same length; only the S3 version identity changes.
        client.etag = '"etag-v2"'
        third = materialize_raw_s3("s3://example-bucket/raw/simb", cache_root, ("train",), client=client)
        if third.downloaded != ("train.hkl",) or len(client.get_requests) != 2:
            raise RuntimeError("a changed same-size ETag must force a Raw re-download")
        if (cache_root / "train.hkl").read_bytes() != b"BBBB":
            raise RuntimeError("changed-ETag materialization did not replace the cached bytes")
        manifest = json.loads(_cache_manifest_path(cache_root / "train.hkl").read_text(encoding="utf-8"))
        if manifest.get("etag") != '"etag-v2"' or manifest.get("content_length") != 4:
            raise RuntimeError("cache sidecar does not bind the replacement to its new remote identity")

        _cache_manifest_path(cache_root / "train.hkl").unlink()
        fourth = materialize_raw_s3("s3://example-bucket/raw/simb", cache_root, ("train",), client=client)
        if fourth.downloaded != ("train.hkl",) or len(client.get_requests) != 3:
            raise RuntimeError("a same-size cache file without a sidecar must never be reused")


def check_version_id_is_used_when_available() -> None:
    """Versioned buckets must pin the GetObject request to the HeadObject VersionId."""

    with tempfile.TemporaryDirectory() as temporary_directory:
        client = _FakeS3(b"versioned", '"multipart-etag"', version_id="version-7")
        materialize_raw_s3(
            "s3://example-bucket/raw/simb", Path(temporary_directory) / "cache", ("test",), client=client
        )
        if len(client.get_requests) != 1 or client.get_requests[0].get("VersionId") != "version-7":
            raise RuntimeError("versioned S3 download must request the exact HeadObject VersionId")


def check_resume_rejects_wrong_source_identity() -> None:
    """A four-file sample with the wrong Raw source must not be silently skipped by generate()."""

    candidate = Candidate(
        split="train",
        source_index=0,
        source_path=Path("/fixture/train.hkl"),
        source_uri=f"{RAW_URI_PREFIX}/train.hkl",
    )
    sample_id = canonical_sample_id("train", 0)
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        input_video = root / "input.mp4"
        target_video = root / "target.mp4"
        frames = np.zeros((50, 64, 64, 3), dtype=np.uint8)
        _encode_h264(frames, input_video)
        _encode_h264(frames, target_video)
        metadata = _sample_metadata(
            candidate,
            sample_id,
            np.zeros((100, 3, 4), dtype=np.float64),
            np.zeros((100,), dtype=bool),
            media_info(input_video),
            media_info(target_video),
            "a" * 40,
        )
        metadata["source"]["sample_id"] = "train:000001"
        metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
        output_root = root / "output"
        output_directory = output_root / DATASET_DIRECTORY / sample_id
        write_sample(
            TaskSample(
                prompt=PROMPT,
                input_video=input_video,
                target_video=target_video,
                metadata=metadata,
            ),
            output_directory,
        )
        with patch("src.pipeline.pipeline.candidates_from_raw", return_value=[candidate]):
            try:
                generate(
                    root / "unused-raw",
                    output_root,
                    splits=("train",),
                    num_samples=1,
                    pipeline_commit="a" * 40,
                    fail_fast=True,
                )
            except SampleExistsError:
                return
        raise RuntimeError("generate() silently accepted an existing sample with the wrong source identity")


def main() -> int:
    check_same_size_etag_change_redownloads()
    check_version_id_is_used_when_available()
    check_resume_rejects_wrong_source_identity()
    print("verified Raw-cache version identity and resume source binding")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
