from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import unittest
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_metadata
from scripts.generate import candidates_from_census
from src.pipeline.config import (
    AZIMUTH_BINS,
    CAMERAS,
    CLIP_FRAMES,
    DATASET_REVISION,
    ELEVATION_BINS,
    FPS,
    PROMPT,
    RANGE_MAX_M,
    STRIDE,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import generate
from src.pipeline.render import (
    encode,
    multiview_frame,
    range_visualization,
    rasterize,
    read_ply_xyz,
)


def point(azimuth_deg: float, elevation_deg: float, distance: float) -> np.ndarray:
    azimuth = np.deg2rad(azimuth_deg)
    elevation = np.deg2rad(elevation_deg)
    horizontal = distance * np.cos(elevation)
    return np.array(
        [
            horizontal * np.cos(azimuth),
            horizontal * np.sin(azimuth),
            -distance * np.sin(elevation),
        ],
        dtype=np.float64,
    )


def write_ply(path: Path, points: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    payload = b"".join(struct.pack("<fff", *row) for row in points)
    path.write_bytes(header + payload)


def raw_provenance(identity: str) -> dict:
    return {
        "schema_version": "task396-sample-raw-provenance/1",
        "dataset_revision": DATASET_REVISION,
        "identity": identity,
        "raw_audit": {
            "uri": "s3://__OMNI_TV2V_BUCKET__/raw/task396/audit.json?versionId=audit-version",
            "version_id": "audit-version",
            "sha256": "a" * 64,
        },
        "object_count": 1,
        "total_bytes": 10,
        "objects": [
            {
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/task396/frame.png?versionId=raw-version",
                "version_id": "raw-version",
                "bytes": 10,
                "sha256": "b" * 64,
                "member": "frame.png",
            }
        ],
    }


def metadata(sample_id: str, commit: str, identity: str, split: str, start: int) -> dict:
    provenance = raw_provenance(identity)
    value = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "TartanGround",
            "split": split,
            "sample_id": f"{identity}:{start}-{start + CLIP_FRAMES - 1}",
            "uri": provenance["raw_audit"]["uri"],
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": 640,
                "height": 640,
                "fps": FPS,
                "num_frames": CLIP_FRAMES,
            },
            "target": {
                "file": "target_video.mp4",
                "width": 1024,
                "height": 384,
                "fps": FPS,
                "num_frames": CLIP_FRAMES,
            },
        },
        "pipeline": {
            "name": "task396_multiview_rgb_to_lidar_range_video",
            "version": "0.1.0",
            "commit": commit,
        },
        "optional": {
            "dataset_revision": DATASET_REVISION,
            "source_identity": identity,
            "window": {
                "start_frame": start,
                "end_frame": start + CLIP_FRAMES - 1,
            },
            "raw_provenance": provenance,
        },
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    return value


class ContractTests(unittest.TestCase):
    def test_frozen_contract(self) -> None:
        self.assertEqual((CLIP_FRAMES, FPS, STRIDE), (40, 10.0, 20))
        self.assertEqual(
            CAMERAS,
            ("lcam_front", "lcam_right", "lcam_left", "lcam_back"),
        )
        self.assertEqual((ELEVATION_BINS, AZIMUTH_BINS), (32, 1024))
        self.assertEqual(RANGE_MAX_M, 100.0)
        self.assertEqual(
            DATASET_REVISION,
            "388faf9c800568cfc6828fa47e063f8369397eb3",
        )

    def test_prompt_freezes_layout_scale_and_invalid_state(self) -> None:
        for token in (
            "top-left: front",
            "top-right: right",
            "bottom-left: left",
            "bottom-right: rear",
            "not an image pixel",
            "column=floor((θ+180)/360×1024)",
            "row=floor(φ+16.5)",
            "q=clip(rint(254d/100)+1,1,255)",
            "Pure black means no valid return",
        ):
            self.assertIn(token, PROMPT)
        self.assertNotIn("sample", PROMPT.lower())
        self.assertLessEqual(len(PROMPT.split()), 150)


class LidarTests(unittest.TestCase):
    def test_binary_little_endian_xyz_ply(self) -> None:
        expected = np.array([[1.0, 2.0, 3.0], [4.5, -2.0, 0.25]])
        with TemporaryDirectory() as name:
            path = Path(name) / "scan.ply"
            write_ply(path, expected)
            np.testing.assert_allclose(read_ply_xyz(path), expected)

    def test_ply_rejects_nonfinite_payload(self) -> None:
        with TemporaryDirectory() as name:
            path = Path(name) / "scan.ply"
            write_ply(path, np.array([[np.nan, 0.0, 0.0]]))
            with self.assertRaisesRegex(ValueError, "invalid PLY"):
                read_ply_xyz(path)

    def test_euclidean_range_row_and_azimuth_mapping(self) -> None:
        raster = rasterize(np.array([point(0.0, -15.0, 5.0)]))
        self.assertAlmostEqual(float(raster[1, 512]), 5.0, places=5)

    def test_azimuth_seam_wraps_positive_180_to_column_zero(self) -> None:
        raster = rasterize(np.array([[-2.0, 0.0, 0.0]]))
        self.assertAlmostEqual(float(raster[16, 0]), 2.0, places=5)

    def test_cardinal_azimuth_columns_match_prompt(self) -> None:
        raster = rasterize(
            np.array(
                [
                    point(-90.0, 0.0, 4.0),
                    point(0.0, 0.0, 5.0),
                    point(90.0, 0.0, 6.0),
                ]
            )
        )
        self.assertAlmostEqual(float(raster[16, 256]), 4.0, places=5)
        self.assertAlmostEqual(float(raster[16, 512]), 5.0, places=5)
        self.assertAlmostEqual(float(raster[16, 768]), 6.0, places=5)

    def test_nearest_first_return_wins(self) -> None:
        raster = rasterize(
            np.array([point(30.0, 3.0, 20.0), point(30.0, 3.0, 7.0)])
        )
        valid = raster[np.isfinite(raster)]
        self.assertEqual(valid.size, 1)
        self.assertAlmostEqual(float(valid[0]), 7.0, places=5)

    def test_range_and_elevation_bounds_are_fail_closed(self) -> None:
        raster = rasterize(
            np.array(
                [
                    point(0.0, 0.0, 0.0),
                    point(0.0, 0.0, 100.1),
                    point(0.0, 16.0, 5.0),
                    point(0.0, -17.0, 5.0),
                ]
            )
        )
        self.assertFalse(np.isfinite(raster).any())

    def test_invalid_black_and_nearest_neighbor_display_expansion(self) -> None:
        raster = np.full((32, 1024), np.nan, dtype=np.float32)
        raster[3, 7] = 50.0
        image = range_visualization(raster)
        self.assertEqual(image.shape, (384, 1024, 3))
        self.assertTrue(np.all(image[0, 0] == 0))
        for row in range(36, 48):
            np.testing.assert_array_equal(image[row, 7], image[36, 7])
        self.assertTrue(np.any(image[36, 7] != 0))

    def test_range_color_quantization_matches_prompt(self) -> None:
        raster = np.full((32, 1024), np.nan, dtype=np.float32)
        raster[0, :3] = (0.001, 50.0, 100.0)
        image = range_visualization(raster)
        expected_codes = np.array([[1, 128, 255]], dtype=np.uint8)
        expected = cv2.applyColorMap(expected_codes, cv2.COLORMAP_TURBO)[0]
        np.testing.assert_array_equal(image[0, :3], expected)


class InputAndMediaTests(unittest.TestCase):
    def test_compositor_uses_front_right_left_back_quadrants(self) -> None:
        colors = [(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)]
        with TemporaryDirectory() as name:
            paths = []
            for index, color in enumerate(colors):
                frame = np.full((640, 640, 3), color, dtype=np.uint8)
                path = Path(name) / f"{index}.png"
                self.assertTrue(cv2.imwrite(str(path), frame))
                paths.append(path)
            output = multiview_frame(paths)
        self.assertEqual(output.shape, (640, 640, 3))
        for pixel, color in zip(
            (output[10, 10], output[10, 330], output[330, 10], output[330, 330]),
            colors,
            strict=True,
        ):
            np.testing.assert_array_equal(pixel, color)

    def test_encoder_is_deterministic_and_pts_monotonic(self) -> None:
        frames = [np.full((384, 1024, 3), index, dtype=np.uint8) for index in range(40)]
        with TemporaryDirectory() as name:
            first = Path(name) / "first.mp4"
            second = Path(name) / "second.mp4"
            encode(frames, first, target=True)
            encode(frames, second, target=True)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "frame=best_effort_timestamp_time",
                    "-of",
                    "csv=p=0",
                    str(first),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        pts = [
            float(line.rstrip(","))
            for line in probe.stdout.splitlines()
            if line.strip()
        ]
        self.assertEqual(len(pts), 40)
        self.assertTrue(all(b > a for a, b in pairwise(pts)))
        self.assertAlmostEqual(pts[-1], 3.9, places=6)

    def test_input_encoder_contract_is_yuv420p_crf_zero(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with TemporaryDirectory() as name, mock.patch(
            "src.pipeline.render.subprocess.run"
        ) as run:
            encode([frame], Path(name) / "input.mp4", target=False)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-crf") + 1], "0")
        self.assertEqual(command[command.index("-pix_fmt") + 1], "yuv420p")
        self.assertEqual(command[command.index("-threads") + 1], "1")


class CensusAndIdentityTests(unittest.TestCase):
    def test_formal_selection_is_frozen_before_target_generation(self) -> None:
        selection = json.loads(
            (TASK_ROOT / "config" / "formal-validation-selection.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertTrue(selection["selection_frozen_before_target_generation"])
        self.assertFalse(selection["selection_uses_target_qc"])
        self.assertEqual(selection["count"], 8)
        self.assertEqual(selection["split_counts"], {"train": 3, "val": 3, "test": 2})
        self.assertEqual(len({row["identity"].split("/", 1)[0] for row in selection["samples"]}), 8)
        self.assertEqual(
            {row["identity"].split("/")[1] for row in selection["samples"]},
            {"Data_omni", "Data_diff"},
        )
        payload = "".join(f"{row['sample_key']}\n" for row in selection["samples"])
        self.assertEqual(
            hashlib.sha256(payload.encode()).hexdigest(), selection["selection_digest"]
        )
        reserve_payload = "".join(
            f"{row['sample_key']}\n" for row in selection["ordered_reserve"]
        )
        self.assertEqual(
            hashlib.sha256(reserve_payload.encode()).hexdigest(),
            selection["reserve_digest"],
        )

    def test_census_selection_is_reproducible_and_split_exclusive(self) -> None:
        census = TASK_ROOT / "config" / "frozen-census.json"
        first = candidates_from_census(census, Path("/raw"))
        second = candidates_from_census(census, Path("/raw"))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10_000)
        counts = {split: sum(row["split"] == split for row in first) for split in ("train", "val", "test")}
        self.assertEqual(counts, {"train": 8000, "val": 1000, "test": 1000})
        environments: dict[str, set[str]] = {split: set() for split in counts}
        trajectories: dict[str, set[str]] = {split: set() for split in counts}
        for row in first:
            environments[row["split"]].add(row["identity"].split("/", 1)[0])
            trajectories[row["split"]].add(row["identity"])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(environments[left] & environments[right])
            self.assertFalse(trajectories[left] & trajectories[right])
        self.assertEqual(first[0]["sample_id"], f"{TASK_ID}_{TASK_NAME}_000000000")
        self.assertEqual(first[-1]["sample_id"], f"{TASK_ID}_{TASK_NAME}_000009999")

    def test_metadata_1_2_and_sample_fingerprint(self) -> None:
        commit = "a" * 40
        value = metadata("sample", commit, "Env/Data_omni/P0001", "train", 20)
        validate_metadata(value, sample_id="sample", expected_commit=commit, require_1_2=True)
        before = value["identity"]["sample_fingerprint"]
        value["pipeline"]["version"] = "9.9.9"
        self.assertEqual(compute_sample_fingerprint(value), before)
        value["optional"]["window"]["start_frame"] = 21
        self.assertNotEqual(compute_sample_fingerprint(value), before)

    def test_resume_is_no_overwrite_and_source_bound(self) -> None:
        commit = "b" * 40
        candidate = {
            "sample_id": f"{TASK_ID}_{TASK_NAME}_000000000",
            "identity": "Env/Data_diff/P1000",
            "split": "train",
            "start_frame": 0,
            "source_root": "unused-on-resume",
            "raw_provenance": raw_provenance("Env/Data_diff/P1000"),
        }
        with TemporaryDirectory() as name:
            output = Path(name)
            sample = output / candidate["sample_id"]
            sample.mkdir()
            original = {}
            for filename in ("input_video.mp4", "target_video.mp4"):
                payload = f"frozen-{filename}".encode()
                (sample / filename).write_bytes(payload)
                original[filename] = payload
            (sample / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            value = metadata(candidate["sample_id"], commit, candidate["identity"], "train", 0)
            (sample / "metadata.json").write_text(json.dumps(value), encoding="utf-8")
            self.assertEqual(generate(candidate, output, commit), sample)
            for filename, payload in original.items():
                self.assertEqual((sample / filename).read_bytes(), payload)
            candidate["identity"] = "Other/Data_diff/P1000"
            with self.assertRaisesRegex(ValueError, "source identity drift"):
                generate(candidate, output, commit)


if __name__ == "__main__":
    unittest.main()
