from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
from scripts.audit import answer_green_mask, audit_sample  # noqa: E402
from src.pipeline.config import CONTENT_HEIGHT, RAW_PREFIX  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402
from src.pipeline.render import answer_box  # noqa: E402

COMMIT = "a" * 40


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def _write_source_video(path: Path) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (160, 96),
        fps=20,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
    )
    writer.send(None)
    try:
        for index in range(200):
            frame = np.full((96, 160, 3), 30 + index % 180, dtype=np.uint8)
            frame[:, index % 150 : index % 150 + 10] = (255, 40, 20)
            frame[5:30, 5:55] = (20, 240, 40)
            writer.send(frame.tobytes())
    finally:
        writer.close()


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_fixture(root: Path) -> tuple[Path, Path, Path]:
    ride = root / "ride_42_bot_20260920000000"
    recordings = ride / "recordings"
    recordings.mkdir(parents=True)
    source_mp4 = root / "source.mp4"
    _write_source_video(source_mp4)
    playlist = recordings / "front_video.m3u8"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(source_mp4),
            "-c",
            "copy",
            "-hls_time",
            "2",
            "-hls_list_size",
            "0",
            "-hls_segment_filename",
            str(recordings / "front_%03d.ts"),
            str(playlist),
        ],
        check=True,
    )
    _write_csv(
        ride / "front_camera_timestamps_42.csv",
        ["frame_id", "timestamp"],
        [
            {"frame_id": str(index), "timestamp": f"{1000 + index / 20:.6f}"}
            for index in range(200)
        ],
    )
    _write_csv(
        ride / "gps_data_42.csv",
        ["latitude", "longitude", "timestamp"],
        [{"latitude": "37.8044", "longitude": "-122.2712", "timestamp": "1004000"}],
    )
    shard = root / "minirover-test.tar"
    with tarfile.open(shard, "w") as archive:
        archive.add(ride, arcname=ride.name)
    inventory = root / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "schema_version": "task552-frodobots-raw-inventory/1",
                "raw_prefix": RAW_PREFIX,
                "dataset_revision": "b" * 40,
                "shards": [
                    {
                        "name": shard.name,
                        "s3_uri": RAW_PREFIX + "shards/" + shard.name,
                        "version_id": "synthetic-version",
                        "bytes": shard.stat().st_size,
                        "sha256": _sha256(shard),
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    places = [
        {
            "city": "Oakland",
            "country": "United States",
            "latitude": 37.8044,
            "longitude": -122.2712,
        },
        {
            "city": "Berkeley",
            "country": "United States",
            "latitude": 37.8715,
            "longitude": -122.2730,
        },
        {
            "city": "Hayward",
            "country": "United States",
            "latitude": 37.6688,
            "longitude": -122.0808,
        },
        {
            "city": "San Leandro",
            "country": "United States",
            "latitude": 37.7249,
            "longitude": -122.1561,
        },
        {
            "city": "Vancouver",
            "country": "Canada",
            "latitude": 49.2827,
            "longitude": -123.1207,
        },
        {
            "city": "Tokyo",
            "country": "Japan",
            "latitude": 35.6762,
            "longitude": 139.6503,
        },
    ]
    catalog = root / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "schema_version": "task552-frodobots-candidate-catalog/2",
                "dataset_revision": "b" * 40,
                "places": places,
                "candidates": [
                    {
                        "ride_id": "42",
                        "folder": ride.name,
                        "shard": shard.name,
                        "device_ref_id": "robot-test",
                        "city": "Oakland",
                        "country": "United States",
                        "city_latitude": 37.8044,
                        "city_longitude": -122.2712,
                        "playlist_member": f"{ride.name}/recordings/{playlist.name}",
                        "timestamp_member": f"{ride.name}/front_camera_timestamps_42.csv",
                        "gps_member": f"{ride.name}/gps_data_42.csv",
                        "window_start_time": 1000.0,
                        "distractors": {
                            "near_same_country": {
                                "city": "Berkeley",
                                "country": "United States",
                            },
                            "similar_foreign": {
                                "city": "Vancouver",
                                "country": "Canada",
                            },
                            "far_foreign": {"city": "Tokyo", "country": "Japan"},
                        },
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return catalog, inventory, shard.parent


class FullPipelineTest(unittest.TestCase):
    def test_generates_four_file_package_and_safe_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            catalog, inventory, archives = source_fixture(root)
            output = root / "output"
            arguments = {
                "catalog_path": catalog,
                "inventory_path": inventory,
                "output_root": output,
                "cache_dir": root / "cache",
                "archive_dir": archives,
                "commit": COMMIT,
                "gate_b": False,
                "first_n": None,
            }
            report = generate(**arguments, resume=False)
            self.assertEqual(report["sample_count"], 1)
            sample = next(output.iterdir())
            self.assertEqual(
                {item.name for item in sample.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            record = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(record["optional"]["source_frame_ids"]), 80)
            self.assertEqual(len(set(record["optional"]["source_frame_ids"])), 80)
            for role in ("input", "target"):
                capture = cv2.VideoCapture(str(sample / f"{role}_video.mp4"))
                try:
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 80)
                finally:
                    capture.release()
            input_capture = cv2.VideoCapture(str(sample / "input_video.mp4"))
            target_capture = cv2.VideoCapture(str(sample / "target_video.mp4"))
            correct = record["optional"]["correct_option_index"]
            x1, y1, x2, y2 = answer_box(correct)
            unchanged = np.ones((640, 960), dtype=bool)
            unchanged[y1 - 14 : y2 + 15, x1 - 14 : x2 + 15] = False
            try:
                for _ in range(80):
                    input_ok, input_value = input_capture.read()
                    target_ok, target_value = target_capture.read()
                    self.assertTrue(input_ok and target_ok)
                    difference = np.abs(
                        target_value.astype(np.int16) - input_value.astype(np.int16)
                    )[unchanged]
                    self.assertLess(float(np.mean(difference)), 1.5)
                    blue, green, red = cv2.split(target_value)
                    green_pixels = (
                        (green > 150)
                        & (green.astype(np.int16) - red.astype(np.int16) > 60)
                        & (green.astype(np.int16) - blue.astype(np.int16) > 40)
                    )
                    self.assertGreater(np.count_nonzero(green_pixels[y1:y2, x1:x2]), 500)
                    answer_pixels = answer_green_mask(target_value)
                    self.assertFalse(np.any(answer_pixels[:CONTENT_HEIGHT]))
                    self.assertGreater(np.count_nonzero(answer_pixels[y1:y2, x1:x2]), 500)
            finally:
                input_capture.release()
                target_capture.release()
            audited = audit_sample(sample, COMMIT)
            self.assertEqual(audited["sample_id"], sample.name)
            resumed = generate(**arguments, resume=True)
            self.assertEqual(resumed["records"][0]["disposition"], "resumed")
            with self.assertRaises(FileExistsError):
                generate(**arguments, resume=False)


if __name__ == "__main__":
    unittest.main()
