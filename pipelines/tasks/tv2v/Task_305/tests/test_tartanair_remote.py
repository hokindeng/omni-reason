"""Tests for immutable remote TartanAir population census helpers."""

from __future__ import annotations

import io
import unittest
import zipfile

from PIL import Image

from src.pipeline.tartanair_remote import ManifestArchive, inspect_zip_contents


def png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (640, 640), (23, 45, 67)).save(output, format="PNG")
    return output.getvalue()


def pose_text(count: int = 60) -> str:
    return "\n".join(
        f"{index / 10.0} 0 0 0 0 0 1" for index in range(count)
    )


class TartanAirRemoteCensusTest(unittest.TestCase):
    def setUp(self) -> None:
        self.archive = ManifestArchive(
            line_number=1,
            row="Demo/Data_easy/image_lcam_front.zip 0.000000001 G",
            official_path="Demo/Data_easy/image_lcam_front.zip",
            declared_bytes=1,
            environment="Demo",
            difficulty="Data_easy",
        )

    def bundle(self, *, frame_count: int = 60) -> zipfile.ZipFile:
        payload = io.BytesIO()
        frame = png_bytes()
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_STORED) as output:
            output.writestr(
                "Demo/Data_easy/P000/pose_lcam_front.txt", pose_text()
            )
            for index in range(frame_count):
                output.writestr(
                    "Demo/Data_easy/P000/image_lcam_front/"
                    f"{index:06d}_lcam_front.png",
                    frame,
                )
        payload.seek(0)
        bundle = zipfile.ZipFile(payload, "r")
        bundle._test_payload = payload
        return bundle

    def test_eligible_trajectory_is_content_bound(self) -> None:
        with self.bundle() as bundle:
            result = inspect_zip_contents(bundle, self.archive)
        self.assertEqual(result["eligible_count"], 1)
        self.assertEqual(result["excluded_count"], 0)
        record = result["trajectories"][0]
        self.assertEqual(record["logical_id"], "Demo/Data_easy/P000/lcam_front")
        self.assertEqual(record["source_frame_count"], 60)
        self.assertEqual(record["window_frame_count"], 60)
        self.assertEqual((record["image_width"], record["image_height"]), (640, 640))
        self.assertEqual(len(record["selected_frame_content_sha256"]), 64)

    def test_missing_image_is_explicitly_excluded(self) -> None:
        with self.bundle(frame_count=59) as bundle:
            result = inspect_zip_contents(bundle, self.archive)
        self.assertEqual(result["eligible_count"], 0)
        self.assertEqual(result["excluded_count"], 1)
        self.assertIn(
            "image/pose counts", result["trajectories"][0]["exclusion_reason"]
        )

    def test_case_collision_fails_archive(self) -> None:
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as output:
            output.writestr("Demo/Data_easy/P000/pose_lcam_front.txt", pose_text())
            output.writestr("demo/data_easy/p000/POSE_LCAM_FRONT.TXT", pose_text())
        payload.seek(0)
        with zipfile.ZipFile(payload, "r") as bundle:
            with self.assertRaisesRegex(ValueError, "case-colliding"):
                inspect_zip_contents(bundle, self.archive)


if __name__ == "__main__":
    unittest.main()
