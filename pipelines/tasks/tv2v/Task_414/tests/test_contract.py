from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.io import savemat

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.auditor import audit
from src.pipeline.config import PROMPT, RENDERER_DIGEST, RENDER_SPEC
from src.pipeline.pipeline import same_media_contract
from src.pipeline.render import render_frame, validate_pose_block
from src.pipeline.source import SourceError, contiguous_windows


class ContractTests(unittest.TestCase):
    def test_prompt_and_renderer_are_frozen(self) -> None:
        self.assertEqual(
            PROMPT,
            "Given event-camera frames that visualize brightness changes as sparse light and dark edges, contours, and corners rather than normal RGB images, render the publisher-provided object mask, 3D bounding box, and 6D pose over each frame without any in-frame text labels or legend. Use one fixed object-identity color for each mask and its matching 3D box across all frames: object 1 amber RGB(255,194,66), object 2 cyan RGB(62,207,255), object 3 pink RGB(255,99,146), object 4 light green RGB(155,235,120), and object 5 purple RGB(198,142,255). Independently draw the 6D pose axes as +X red RGB(255,70,70), +Y green RGB(80,235,105), and +Z blue RGB(70,145,255) in the fixed camera coordinate system, with a white origin dot outlined in black.",
        )
        self.assertEqual(RENDER_SPEC["text_policy"], "no in-frame object labels, class labels, or legend")
        self.assertEqual(
            [item["name"] for item in RENDER_SPEC["object_identity_color_policy"]],
            ["amber", "cyan", "pink", "light green", "purple"],
        )
        self.assertEqual([item["axis"] for item in RENDER_SPEC["axis_color_policy"]], ["+X", "+Y", "+Z"])
        self.assertEqual(RENDERER_DIGEST, "6e751fb2bd56d5e643bc1ee265b9def643029cfe8cf5aecfa347f408fc578ce1")

    def test_windows_are_contiguous_non_overlapping_81_frames(self) -> None:
        frames = list(range(1, 163))
        windows = contiguous_windows(frames)
        self.assertEqual(windows, [list(range(1, 82)), list(range(82, 163))])
        self.assertEqual(contiguous_windows(list(range(1, 81)) + list(range(82, 163))), [list(range(82, 163))])

    def test_auditor_rejects_partial_selection(self) -> None:
        selection = {
            "schema": "epose-selection/1",
            "samples": [{"sample_id": "missing", "archive": "a.rar", "sequence": "a/r_01_gl", "split": "train", "frame_ids": list(range(1, 82)), "object_count": 1}],
        }
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "output/selection identity mismatch"):
                audit(Path(temp), selection, "ffprobe", "0" * 40)

    def test_input_target_filenames_do_not_change_media_equality(self) -> None:
        common = {"width": 640, "height": 360, "fps": 30, "num_frames": 81}
        self.assertTrue(same_media_contract({"file": "input_video.mp4", **common}, {"file": "target_video.mp4", **common}))
        self.assertFalse(same_media_contract({"file": "input_video.mp4", **common}, {"file": "target_video.mp4", **common, "num_frames": 80}))

    def test_noisy_publisher_pose_is_preserved_but_degenerate_pose_fails(self) -> None:
        pose = np.eye(4)
        pose[:3, :3] = np.array([[1.0, 0.12, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        pose[2, 3] = 0.6
        diagnostics = validate_pose_block(pose, sequence="synthetic/r_01_gl", frame=1, object_index=0)
        self.assertGreater(diagnostics["orthogonality_max_abs_error"], 0.1)
        np.testing.assert_array_equal(pose[:3, :3], np.array([[1.0, 0.12, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        pose[:3, :3] = 0
        with self.assertRaises(SourceError):
            validate_pose_block(pose, sequence="synthetic/r_01_gl", frame=1, object_index=0)

    def test_known_bbox_txt_defect_uses_independent_mat_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sequence_dir = Path(temp) / "five_obj_clut" / "r_01_gl"
            sequence_dir.mkdir(parents=True)
            prefix = "0001"
            Image.fromarray(np.full((48, 64), 32, dtype=np.uint8)).save(sequence_dir / f"{prefix}_event_image.png")
            for object_index in range(1, 6):
                mask = np.zeros((48, 64), dtype=np.uint8)
                mask[object_index:object_index + 3, object_index:object_index + 3] = 255
                Image.fromarray(mask).save(sequence_dir / f"{prefix}_mask_image_obj{object_index}.png")

            intrinsic = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]])
            keypoints = np.zeros((8, 25), dtype=np.float64)
            poses = np.zeros((4, 20), dtype=np.float64)
            bbox_rows = []
            cube = np.array([
                [-0.04, -0.04, 0.00], [0.04, -0.04, 0.00], [-0.04, 0.04, 0.00], [0.04, 0.04, 0.00],
                [-0.04, -0.04, 0.08], [0.04, -0.04, 0.08], [-0.04, 0.04, 0.08], [0.04, 0.04, 0.08],
            ])
            for index in range(5):
                origin = np.array([(index - 2) * 0.08, 0.0, 1.0 + index * 0.03])
                xyz = cube + origin
                uvw = (intrinsic @ xyz.T).T
                uv = uvw[:, :2] / uvw[:, 2:3]
                keypoints[:, index * 5:(index + 1) * 5] = np.column_stack([uv, xyz])
                pose = np.eye(4)
                pose[:3, 3] = origin
                poses[:, index * 4:(index + 1) * 4] = pose
                bbox_rows.append(uv[:4].reshape(-1))
            written_rows = [bbox_rows[0], bbox_rows[1], bbox_rows[2], bbox_rows[2], bbox_rows[2]]
            (sequence_dir / f"{prefix}_bbox.txt").write_text(
                "\n".join(" ".join(f"{value:.12f}" for value in row) for row in written_rows) + "\n",
                encoding="utf-8",
            )
            savemat(
                sequence_dir / f"{prefix}_data.mat",
                {"intrinsicMatrix": intrinsic, "keypointprojections": keypoints, "pose": poses, "cls_index": np.arange(1, 6)},
            )
            output = Path(temp) / "render.png"
            with patch("PIL.ImageDraw.ImageDraw.text", side_effect=AssertionError("renderer must not draw text")):
                result = render_frame(sequence_dir, "five_obj_clut/r_01_gl", 1, 5, output)
            comparisons = result["bbox_txt_comparison"]
            self.assertTrue(all(item["within_tolerance"] for item in comparisons[:3]))
            self.assertTrue(all(not item["within_tolerance"] for item in comparisons[3:]))
            self.assertTrue(all(item["duplicates_third_txt_row"] for item in comparisons[3:]))
            self.assertTrue(all(item["independent_mat_block"] for item in comparisons[3:]))
            self.assertEqual(len(set(result["keypoint_block_sha256"])), 5)
            self.assertEqual(len(set(result["pose_block_sha256"])), 5)
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
