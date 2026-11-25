#!/usr/bin/env python3
"""Focused tests for the frozen Task 6 label-only target contract."""
import os
import json
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

try:
    from . import render_task6 as rt
except ImportError:
    import render_task6 as rt


class BlackTargetTests(unittest.TestCase):
    def test_each_dataset_keeps_only_declared_task_colours(self):
        for source_key, source in rt.CONTRACT_SOURCES.items():
            palette = rt.PALETTES[source["palette_key"]]
            with self.subTest(source=source_key):
                colours = [entry["rgb"] for entry in palette["classes"]]
                label_rgb = np.array([colours], dtype=np.uint8)
                target_bgr = rt.label_only_target(label_rgb[:, :, ::-1], source_key)
                target_rgb = target_bgr[:, :, ::-1]
                for index, entry in enumerate(palette["classes"]):
                    expected = entry["rgb"] if entry["class"] in rt.TASK_CLASSES[source_key] else [0, 0, 0]
                    self.assertEqual(target_rgb[0, index].tolist(), expected)

    def test_target_does_not_depend_on_input_rgb(self):
        label = np.zeros((2, 2, 3), dtype=np.uint8)
        first = rt.label_only_target(label, "laia")
        second = rt.label_only_target(label.copy(), "laia")
        np.testing.assert_array_equal(first, second)
        self.assertFalse(first.any())

    def test_synthia_id_mask_keeps_only_task_classes(self):
        raw = np.zeros((1, 2, 3), dtype=np.uint16)
        raw[0, 0, 2] = 8  # car
        raw[0, 1, 2] = 3  # road
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            path = handle.name
        try:
            self.assertTrue(cv2.imwrite(path, raw))
            target = rt.synthia_label_only_target(
                path, (1, 2, 3), rt.ID2CLASS_SYNTHIA_SEQS, "synthia_seqs"
            )
        finally:
            os.unlink(path)

        car_rgb = next(
            entry["rgb"]
            for entry in rt.PALETTES["synthia"]["classes"]
            if entry["class"] == "car"
        )
        expected_car = np.array(car_rgb[::-1], dtype=np.uint8)
        np.testing.assert_array_equal(target[0, 0], expected_car)
        np.testing.assert_array_equal(target[0, 1], np.zeros(3, dtype=np.uint8))

    def test_prompts_and_metadata_explicitly_forbid_overlay(self):
        for source_key in rt.CONTRACT_SOURCES:
            prompt = rt.build_prompt(source_key).lower()
            self.assertIn("black canvas", prompt)
            self.assertIn("do not copy or blend", prompt)
            self.assertIn("intended target colour legend", prompt)
            self.assertNotIn("h.264/yuv420p", prompt)
            self.assertNotIn("class-map round-trip", prompt)
            metadata = rt.palette_meta(source_key)
            self.assertEqual(metadata["render"]["mode"], "label_only_on_black")
            self.assertFalse(metadata["render"]["rgb_overlay"])
            self.assertEqual(metadata["target_encoding"]["crf"], 14)

    def test_contract_resolves_every_retained_class_to_one_rgb(self):
        for source_key, source in rt.CONTRACT_SOURCES.items():
            with self.subTest(source=source_key):
                palette_names = [
                    entry["class"]
                    for entry in rt.PALETTES[source["palette_key"]]["classes"]
                ]
                self.assertEqual(len(source["retained_classes"]), len(set(source["retained_classes"])))
                for class_name in source["retained_classes"]:
                    self.assertEqual(palette_names.count(class_name), 1)

    def test_h264_yuv420p_round_trip_preserves_interior_semantic_classes(self):
        if not hasattr(cv2, "VideoCapture"):
            self.skipTest("OpenCV video support unavailable")
        for source_key in rt.TASK_CLASSES:
            with self.subTest(source=source_key):
                colours = rt.declared_rgb(source_key).astype(np.uint8)
                height, width = 96, 160
                yy, xx = np.indices((height, width))
                source_rgb = colours[((xx // 3) + (yy // 5)) % len(colours)]
                frames = [source_rgb[:, :, ::-1].copy() for _ in range(4)]
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
                    path = handle.name
                try:
                    self.assertTrue(rt.write_mp4(
                        frames, path, crf=rt.TARGET_ENCODING["crf"]
                    ))
                    audit = rt.target_round_trip_audit(frames, path, source_key)
                    capture = cv2.VideoCapture(path)
                    decoded_frames = []
                    while True:
                        ok, decoded = capture.read()
                        if not ok:
                            break
                        decoded_frames.append(decoded)
                    capture.release()
                    probe = json.loads(subprocess.run(
                        [
                            "ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,profile,pix_fmt",
                            "-of", "json", path,
                        ],
                        check=True, capture_output=True, text=True,
                    ).stdout)["streams"][0]
                finally:
                    os.unlink(path)

                self.assertEqual(len(decoded_frames), len(frames))
                self.assertEqual(probe["codec_name"], "h264")
                self.assertEqual(probe["pix_fmt"], "yuv420p")
                self.assertEqual(audit["status"], "pass")
                self.assertEqual(audit["decoded_frames"], len(frames))
                self.assertRegex(audit["target_sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
