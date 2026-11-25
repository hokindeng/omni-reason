from __future__ import annotations

import hashlib
import importlib.util
import io
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("task372_stage_raw", ROOT / "scripts" / "stage_raw.py")
assert SPEC is not None and SPEC.loader is not None
STAGE_RAW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STAGE_RAW)


class FakeS3:
    def __init__(self, *, fail_part: int | None = None) -> None:
        self.fail_part = fail_part
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_multipart_upload(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(("create", kwargs))
        return {"UploadId": "upload-1"}

    def upload_part(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(("part", kwargs))
        if kwargs["PartNumber"] == self.fail_part:
            raise RuntimeError("injected upload failure")
        return {
            "ETag": f"etag-{kwargs['PartNumber']}",
            "ChecksumSHA256": kwargs["ChecksumSHA256"],
        }

    def complete_multipart_upload(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(("complete", kwargs))
        return {"VersionId": "version-1"}

    def abort_multipart_upload(self, **kwargs: Any) -> None:
        self.calls.append(("abort", kwargs))

    def put_object(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(("put", kwargs))
        return {"VersionId": "version-put"}


class ExistingFakeS3:
    def __init__(self, archive: dict[str, Any], *, encryption: str = "AES256") -> None:
        self.archive = archive
        self.encryption = encryption

    def head_object(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "ContentLength": self.archive["bytes"],
            "Metadata": {
                "sha256": self.archive["sha256"],
                "upstream-revision": STAGE_RAW.DEFAULT_CONFIG.upstream_revision,
                "upstream-path": self.archive["path"],
            },
            "VersionId": "version-existing",
            "ETag": '"etag-existing"',
            "ServerSideEncryption": self.encryption,
        }

    def get_object_tagging(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "TagSet": [
                {"Key": "Owner", "Value": "task-owner"},
                {"Key": "Task", "Value": "Task_372"},
            ]
        }


class Task372RawStagingTests(unittest.TestCase):
    def archive(self, payload: bytes) -> dict[str, Any]:
        return {
            "path": "House/Data_omni/P0000/image_lcam_front.zip",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def test_large_archive_uses_conditional_multipart(self) -> None:
        payload = b"abcdefghijkl"
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary) / "source.zip"
            local.write_bytes(payload)
            client = FakeS3()
            response = STAGE_RAW._upload_create_only(
                client,
                "__OMNI_TV2V_BUCKET__",
                "raw/task/source.zip",
                self.archive(payload),
                local,
                single_put_max_bytes=4,
                multipart_part_size=5 << 20,
            )
        self.assertEqual(response["VersionId"], "version-1")
        self.assertEqual([name for name, _ in client.calls], ["create", "part", "complete"])
        complete = client.calls[-1][1]
        self.assertEqual(complete["IfNoneMatch"], "*")
        self.assertEqual(complete["MpuObjectSize"], len(payload))
        create = client.calls[0][1]
        self.assertEqual(create["Tagging"], "Owner=task-owner&Task=Task_372")
        self.assertEqual(create["ChecksumAlgorithm"], "SHA256")

    def test_failed_multipart_is_aborted(self) -> None:
        payload = b"abcdefghijkl"
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary) / "source.zip"
            local.write_bytes(payload)
            client = FakeS3(fail_part=1)
            with self.assertRaisesRegex(RuntimeError, "injected upload failure"):
                STAGE_RAW._upload_create_only(
                    client,
                    "__OMNI_TV2V_BUCKET__",
                    "raw/task/source.zip",
                    self.archive(payload),
                    local,
                    single_put_max_bytes=4,
                    multipart_part_size=5 << 20,
                )
        self.assertEqual([name for name, _ in client.calls], ["create", "part", "abort"])

    def test_small_archive_keeps_conditional_put(self) -> None:
        payload = b"small"
        with tempfile.TemporaryDirectory() as temporary:
            local = Path(temporary) / "source.zip"
            local.write_bytes(payload)
            client = FakeS3()
            response = STAGE_RAW._upload_create_only(
                client,
                "__OMNI_TV2V_BUCKET__",
                "raw/task/source.zip",
                self.archive(payload),
                local,
            )
        self.assertEqual(response["VersionId"], "version-put")
        self.assertEqual([name for name, _ in client.calls], ["put"])
        self.assertEqual(client.calls[0][1]["IfNoneMatch"], "*")

    def test_worker_bound_is_frozen(self) -> None:
        self.assertEqual(STAGE_RAW.SINGLE_PUT_MAX_BYTES, 5_000_000_000)
        self.assertEqual(STAGE_RAW.MULTIPART_PART_SIZE, 64 << 20)
        self.assertEqual(STAGE_RAW.LOCAL_STAGE_BUDGET_BYTES, 32 << 30)
        self.assertEqual(STAGE_RAW.LOCAL_STAGE_SAFETY_BYTES, 8 << 30)
        self.assertEqual(STAGE_RAW.DOWNLOAD_ATTEMPTS, 5)

    def test_effective_budget_keeps_filesystem_reserve(self) -> None:
        self.assertEqual(
            STAGE_RAW.effective_local_stage_budget(48 << 30),
            32 << 30,
        )
        self.assertEqual(
            STAGE_RAW.effective_local_stage_budget(20 << 30),
            12 << 30,
        )
        with self.assertRaisesRegex(ValueError, "8 GiB safety reserve"):
            STAGE_RAW.effective_local_stage_budget(8 << 30)

    def test_byte_budget_blocks_until_capacity_is_released(self) -> None:
        budget = STAGE_RAW.ByteBudget(10)
        attempted = threading.Event()
        entered = threading.Event()

        def reserve_second() -> None:
            attempted.set()
            with budget.reserve(1):
                entered.set()

        with budget.reserve(10):
            worker = threading.Thread(target=reserve_second)
            worker.start()
            self.assertTrue(attempted.wait(timeout=1))
            self.assertFalse(entered.is_set())
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertTrue(entered.is_set())

    def test_oversize_archive_runs_alone_within_budget(self) -> None:
        budget = STAGE_RAW.ByteBudget(10)
        with budget.reserve(20):
            self.assertEqual(budget._used, 10)
        self.assertEqual(budget._used, 0)

    def test_failed_transfer_removes_partial_local_archive(self) -> None:
        archive = self.archive(b"expected")

        def fail_after_partial(_archive: dict[str, Any], destination: Path) -> None:
            destination.write_bytes(b"partial")
            raise OSError("injected download failure")

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            with mock.patch.object(STAGE_RAW, "download_upstream", side_effect=fail_after_partial):
                with self.assertRaisesRegex(OSError, "injected download failure"):
                    STAGE_RAW.create_and_readback(
                        FakeS3(),
                        "__OMNI_TV2V_BUCKET__",
                        "raw/task/source.zip",
                        archive,
                        work_dir,
                    )
            self.assertEqual(list(work_dir.iterdir()), [])

    def test_upstream_download_retries_transient_failure(self) -> None:
        payload = b"complete archive"
        archive = self.archive(payload)
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "source.zip"
            with (
                mock.patch.object(
                    STAGE_RAW.urllib.request,
                    "urlopen",
                    side_effect=[OSError("transient"), io.BytesIO(payload)],
                ) as urlopen,
                mock.patch.object(STAGE_RAW.time, "sleep") as sleep,
            ):
                STAGE_RAW.download_upstream(archive, destination)
            self.assertEqual(destination.read_bytes(), payload)
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_existing_identity_requires_aes256(self) -> None:
        archive = self.archive(b"existing")
        with self.assertRaisesRegex(ValueError, "identity drift"):
            STAGE_RAW.existing_identity(
                ExistingFakeS3(archive, encryption="aws:kms"),
                "__OMNI_TV2V_BUCKET__",
                "raw/task/source.zip",
                archive,
            )

    def test_existing_identity_binds_version_and_tags(self) -> None:
        archive = self.archive(b"existing")
        observed = STAGE_RAW.existing_identity(
            ExistingFakeS3(archive),
            "__OMNI_TV2V_BUCKET__",
            "raw/task/source.zip",
            archive,
        )
        assert observed is not None
        self.assertEqual(observed["version_id"], "version-existing")
        self.assertEqual(observed["server_side_encryption"], "AES256")


if __name__ == "__main__":
    unittest.main()
