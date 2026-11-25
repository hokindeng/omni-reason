from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Iterator

import requests
from pytest import MonkeyPatch, raises

from scripts import stage_raw


class FakeResponse:
    def __init__(
        self,
        payload: bytes,
        *,
        content_range: str,
        fail_after_first_fragment: bool = False,
    ) -> None:
        self.payload = payload
        self.status_code = 206
        self.headers = {
            "Content-Range": content_range,
            "Content-Length": str(len(payload)),
        }
        self.fail_after_first_fragment = fail_after_first_fragment
        self.closed = False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, *, chunk_size: int) -> Iterator[bytes]:
        del chunk_size
        midpoint = max(1, len(self.payload) // 2)
        yield self.payload[:midpoint]
        if self.fail_after_first_fragment:
            raise requests.ConnectionError("simulated interrupted response")
        yield self.payload[midpoint:]

    def close(self) -> None:
        self.closed = True


def test_frozen_archive_file_and_corrected_identities() -> None:
    assert (
        hashlib.sha256(stage_raw.VIDOR_ARCHIVE_IDENTITY_PATH.read_bytes()).hexdigest()
        == stage_raw.VIDOR_ARCHIVE_IDENTITY_SHA256
    )
    by_name = {item[0]: item[1:] for item in stage_raw.VIDOR_VIDEO_ARCHIVES}
    assert by_name["training-video-part3.zip"] == (
        3_493_516_581,
        "959eda0e269de1bf79827d22f615a90c66cc59ec369ff64cae63837cd1ec743f",
    )
    assert by_name["training-video-part7.zip"] == (
        3_481_183_960,
        "1cff42b9cfcb254050ed4c2490f1eab8e2595a383d9a347ad4f4802b9b4eaee0",
    )


def test_exact_range_download_resumes_without_duplicate_bytes(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    payload = b"0123456789"
    destination = tmp_path / "archive.zip"
    destination.write_bytes(payload[:3])
    requested_ranges: list[str] = []
    responses: list[FakeResponse] = []

    def fake_get(url: str, **kwargs: object) -> FakeResponse:
        assert url == "https://example.invalid/archive.zip"
        headers = kwargs["headers"]
        assert isinstance(headers, dict)
        requested = str(headers["Range"])
        requested_ranges.append(requested)
        start_text, end_text = requested.removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        response = FakeResponse(
            payload[start : end + 1],
            content_range=f"bytes {start}-{end}/{len(payload)}",
        )
        responses.append(response)
        return response

    monkeypatch.setattr(stage_raw.requests, "get", fake_get)
    stage_raw.download_exact_ranges(
        "https://example.invalid/archive.zip",
        destination,
        expected_bytes=len(payload),
        chunk_bytes=4,
        retries=1,
    )

    assert destination.read_bytes() == payload
    assert requested_ranges == ["bytes=3-6", "bytes=7-9"]
    assert all(response.closed for response in responses)


def test_exact_range_download_discards_interrupted_chunk_before_retry(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    payload = b"abcdefgh"
    destination = tmp_path / "archive.zip"
    destination.write_bytes(payload[:2])
    attempts = 0

    def fake_get(url: str, **kwargs: object) -> FakeResponse:
        del url
        nonlocal attempts
        attempts += 1
        headers = kwargs["headers"]
        assert isinstance(headers, dict)
        requested = str(headers["Range"])
        start_text, end_text = requested.removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        return FakeResponse(
            payload[start : end + 1],
            content_range=f"bytes {start}-{end}/{len(payload)}",
            fail_after_first_fragment=attempts == 1,
        )

    monkeypatch.setattr(stage_raw.requests, "get", fake_get)
    monkeypatch.setattr(stage_raw.time, "sleep", lambda seconds: None)
    stage_raw.download_exact_ranges(
        "https://example.invalid/archive.zip",
        destination,
        expected_bytes=len(payload),
        chunk_bytes=6,
        retries=2,
    )

    assert attempts == 2
    assert destination.read_bytes() == payload
    assert not list(tmp_path.glob(".*.part"))


def test_raw_checkpoint_is_digest_sealed_and_execution_bound(
    tmp_path: Path,
) -> None:
    plan = {
        "plan_sha256": "a" * 64,
        "archive_index_sha256": "b" * 64,
        "entries": [{"ordinal": ordinal} for ordinal in range(10)],
    }
    checkpoint = stage_raw.seal_raw_checkpoint(
        plan=plan,
        intake_commit="c" * 40,
        shared_archive_bindings=[{"archive_name": "frozen.zip"}],
        video_records=[{"ordinal": ordinal} for ordinal in range(10)],
        task_objects=[{"key": "authority"}],
    )
    checkpoint_path = tmp_path / "checkpoint.json"
    stage_raw.write_json_atomic(checkpoint_path, checkpoint)

    assert stage_raw.load_raw_checkpoint(
        checkpoint_path,
        plan=plan,
        intake_commit="c" * 40,
    ) == checkpoint

    tampered = {**checkpoint, "completed_video_count": 9}
    stage_raw.write_json_atomic(checkpoint_path, tampered)
    with raises(ValueError, match="digest differs"):
        stage_raw.load_raw_checkpoint(
            checkpoint_path,
            plan=plan,
            intake_commit="c" * 40,
        )


def test_stable_object_record_removes_only_transient_status() -> None:
    assert stage_raw.stable_object_record(
        {"key": "raw/video.mp4", "status": "CREATED", "sha256": "d" * 64}
    ) == {"key": "raw/video.mp4", "sha256": "d" * 64}


def test_resumed_supplement_is_fully_read_back() -> None:
    payload = b"official-video"
    digest = hashlib.sha256(payload).hexdigest()
    crc32 = "1234abcd"
    bucket = "raw-bucket"
    task_prefix = "raw/task311/"
    object_key = task_prefix + "NExTVideo/example.mp4"
    version_id = "version-1"
    tags = {"Owner": "task-owner", "Task": "Task_311", "Stage": "Raw"}

    class FakeS3:
        def head_object(self, **kwargs: str) -> dict[str, object]:
            assert kwargs == {
                "Bucket": bucket,
                "Key": object_key,
                "VersionId": version_id,
            }
            return {
                "ContentLength": len(payload),
                "Metadata": {"sha256": digest},
                "ServerSideEncryption": "AES256",
            }

        def get_object_tagging(self, **kwargs: str) -> dict[str, object]:
            assert kwargs["VersionId"] == version_id
            return {
                "TagSet": [
                    {"Key": key, "Value": value} for key, value in tags.items()
                ]
            }

        def get_object(self, **kwargs: str) -> dict[str, object]:
            assert kwargs["VersionId"] == version_id
            return {"Body": io.BytesIO(payload)}

    entry = {
        "logical_member": "NExTVideo/example.mp4",
        "vidor_relative_id": "example",
        "backend": "task311_supplement_object",
        "bytes": len(payload),
        "nextvideo_crc32": crc32,
        "supplement_key": "NExTVideo/example.mp4",
    }
    object_record = {
        "s3_uri": f"s3://{bucket}/{object_key}",
        "key": object_key,
        "version_id": version_id,
        "bytes": len(payload),
        "sha256": digest,
        "server_side_encryption": "AES256",
        "tags": tags,
        "full_readback_status": "PASS",
        "source_archive_crc32": crc32,
    }
    video_record = {
        "logical_member": entry["logical_member"],
        "vidor_relative_id": entry["vidor_relative_id"],
        "backend": entry["backend"],
        "bytes": len(payload),
        "sha256": digest,
        "crc32": crc32,
        "uri": object_record["s3_uri"],
        "version_id": version_id,
        "object_key": object_key,
        "full_readback_status": "PASS",
    }
    base_objects = [{"key": "authority"}]
    checkpoint = {
        "shared_archive_bindings": [],
        "completed_video_count": 1,
        "video_records": [video_record],
        "task_objects": [*base_objects, object_record],
    }

    resumed_videos, resumed_objects = stage_raw.validate_resumed_checkpoint(
        FakeS3(),
        bucket=bucket,
        task_prefix=task_prefix,
        plan={"entries": [entry]},
        checkpoint=checkpoint,
        base_task_objects=base_objects,
        shared_records={},
        shared_archive_bindings=[],
    )

    assert resumed_videos == [video_record]
    assert resumed_objects == [*base_objects, object_record]
