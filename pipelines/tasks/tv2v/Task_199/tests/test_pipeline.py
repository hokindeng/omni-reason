from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import pipeline  # noqa: E402
from scripts import generate as generate_script  # noqa: E402


class TargetEncodingCompatibilityTests(unittest.TestCase):
    def test_relies_on_default_autorotation_without_version_specific_option(self) -> None:
        with mock.patch.object(pipeline.subprocess, "run") as run:
            pipeline._encode_target(
                Path("source-with-rotation.mov"), Path("target.mp4"), 7, 12
            )

        command = run.call_args.args[0]
        self.assertNotIn("-autorotate", command)
        self.assertEqual(command[command.index("-i") + 1], "source-with-rotation.mov")
        filter_graph = command[command.index("-vf") + 1]
        self.assertIn("trim=start_frame=7:end_frame=19", filter_graph)
        run.assert_called_once_with(command, check=True)

    def test_x264_vui_explicitly_binds_complete_bt709_limited_contract(self) -> None:
        options = pipeline._common_encode_options()
        parameters = options[options.index("-x264-params") + 1].split(":")

        self.assertIn("colorprim=bt709", parameters)
        self.assertIn("transfer=bt709", parameters)
        self.assertIn("colormatrix=bt709", parameters)
        self.assertIn("range=limited", parameters)


class BalancedWindowPlanningTests(unittest.TestCase):
    def test_nearest_window_count_balances_full_source_without_tail_drop(self) -> None:
        windows = pipeline.plan_source_windows(313)

        self.assertEqual(windows, [(0, 79), (79, 157), (157, 235), (235, 313)])
        self.assertEqual([end - start for start, end in windows], [79, 78, 78, 78])

    def test_exact_multiple_stays_at_81_frames(self) -> None:
        self.assertEqual(
            pipeline.plan_source_windows(243),
            [(0, 81), (81, 162), (162, 243)],
        )

    def test_round_half_up_window_count_matches_task198_policy(self) -> None:
        windows = pipeline.plan_source_windows(122)

        self.assertEqual(windows, [(0, 61), (61, 122)])
        self.assertEqual(sum(end - start for start, end in windows), 122)


class ProducingCommitBindingTests(unittest.TestCase):
    def test_formal_generation_rejects_requested_commit_other_than_head(self) -> None:
        head = "1" * 40
        requested = "2" * 40
        with mock.patch.object(
            generate_script.subprocess, "check_output", return_value=head + "\n"
        ):
            with self.assertRaisesRegex(SystemExit, "equal the clean checkout HEAD"):
                generate_script.resolve_pipeline_commit(requested, allow_dirty=False)

    def test_development_mode_can_bind_an_explicit_non_head_commit(self) -> None:
        head = "1" * 40
        requested = "2" * 40
        with mock.patch.object(
            generate_script.subprocess, "check_output", return_value=head + "\n"
        ):
            self.assertEqual(
                generate_script.resolve_pipeline_commit(requested, allow_dirty=True),
                requested,
            )


class _FakeS3:
    def __init__(self, payload: bytes, descriptor: dict[str, object]) -> None:
        self.payload = payload
        self.descriptor = descriptor
        self.head_calls: list[dict[str, object]] = []
        self.get_calls: list[dict[str, object]] = []

    def head_object(self, **arguments: object) -> dict[str, object]:
        self.head_calls.append(arguments)
        return {
            "ContentLength": len(self.payload),
            "VersionId": self.descriptor["version_id"],
            "ETag": f'"{self.descriptor["etag"]}"',
            "ChecksumSHA256": self.descriptor["checksum_sha256"],
        }

    def get_object(self, **arguments: object) -> dict[str, object]:
        self.get_calls.append(arguments)
        byte_range = str(arguments["Range"])
        start_text, end_text = byte_range.removeprefix("bytes=").split("-", 1)
        start, end = int(start_text), int(end_text)
        return {
            "VersionId": self.descriptor["version_id"],
            "Body": io.BytesIO(self.payload[start : end + 1]),
        }


class S3RangeReaderTests(unittest.TestCase):
    def _fixture(self) -> tuple[bytes, dict[str, object]]:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("bdd100k/videos/train/a.mov", b"a" * 4096)
            archive.writestr("bdd100k/videos/train/b.mov", b"0123456789" * 900)
        payload = buffer.getvalue()
        descriptor: dict[str, object] = {
            "uri": "s3://fixture/archive.zip",
            "bytes": len(payload),
            "version_id": "version-1",
            "etag": "fixture-etag",
            "checksum_sha256": "fixture-checksum",
        }
        return payload, descriptor

    def test_zipfile_reads_selected_members_only_through_versioned_ranges(self) -> None:
        payload, descriptor = self._fixture()
        client = _FakeS3(payload, descriptor)
        audit = pipeline.RangeReadAudit()
        with pipeline.S3RangeReader(
            descriptor, client=client, block_size=32, audit=audit
        ) as reader:
            with zipfile.ZipFile(reader) as archive:
                self.assertEqual(
                    archive.read("bdd100k/videos/train/b.mov"), b"0123456789" * 900
                )

        self.assertEqual(len(client.head_calls), 2)
        self.assertGreater(len(client.get_calls), 0)
        self.assertTrue(all("Range" in call for call in client.get_calls))
        self.assertTrue(
            all(call.get("VersionId") == "version-1" for call in client.get_calls)
        )
        snapshot = audit.snapshot()
        self.assertEqual(snapshot["requests"], len(client.get_calls))
        self.assertGreater(snapshot["bytes"], 0)

    def test_current_object_identity_drift_fails_before_any_range_read(self) -> None:
        payload, descriptor = self._fixture()
        client = _FakeS3(payload, descriptor)
        original_head = client.head_object

        def drifted_head(**arguments: object) -> dict[str, object]:
            response = original_head(**arguments)
            if "VersionId" not in arguments:
                response["VersionId"] = "new-current-version"
            return response

        client.head_object = drifted_head  # type: ignore[method-assign]
        with self.assertRaisesRegex(ValueError, "current S3 object identity mismatch"):
            pipeline.S3RangeReader(descriptor, client=client)
        self.assertEqual(client.get_calls, [])


if __name__ == "__main__":
    unittest.main()
