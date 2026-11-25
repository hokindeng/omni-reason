from __future__ import annotations
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline.annotations import build_candidate_inventory, candidates_from_inventory
from src.pipeline.pipeline import audit_sample, generate_sample
from src.pipeline.video import probe_video
COMMIT = "a" * 40

class Task669Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="task669-test-"); self.root = Path(self.temp.name)
        self.raw = self.root / "raw"; self.annotation = self.root / "train.txt"; lines = []
        for folder, stem, class_id, fps, duration in [
                ("typing", "typing_250603114031_00197", 23, 30, 1),
                ("slap", "clap_250604174714_00031", 18, 25, 1),
                ("sleeping", "sleeping_250607172945_00196", 19, 30, 15),
                ("walk", "walk_250607160600_00022", 25, 25, 12)]:
            target = self.raw / "ARIM_v1" / "videos" / "Thermal" / folder / f"{stem}_inf.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                f"testsrc2=size=320x240:rate={fps}:duration={duration}", "-c:v", "libx264", "-an", str(target)], check=True)
            lines.append(f"RGB/{folder}/{stem}_rgb.mp4 Thermal/{folder}/{stem}_inf.mp4 {class_id}")
        self.annotation.write_text("\n".join(lines) + "\n", encoding="utf-8")
    def tearDown(self): self.temp.cleanup()
    def test_inventory_preserves_publisher_and_archive_names(self):
        inventory = build_candidate_inventory(self.annotation, enforce_counts=False)
        rows = candidates_from_inventory(inventory)
        self.assertEqual(inventory["candidate_count"], 4)
        self.assertEqual([row.index for row in rows], [0, 1, 2, 3])
        self.assertEqual((rows[1].publisher_label, rows[1].folder_label, rows[1].filename_prefix),
                         ("clapping", "slap", "clap"))
    def test_pair_identity_mismatch_fails(self):
        bad = self.root / "bad.txt"; bad.write_text("RGB/typing/a_rgb.mp4 Thermal/typing/b_inf.mp4 23\n")
        with self.assertRaisesRegex(ValueError, "identities differ"):
            build_candidate_inventory(bad, enforce_counts=False)
    def test_end_to_end_native_fps_panel_and_resume(self):
        inv = build_candidate_inventory(self.annotation, enforce_counts=False); candidate = candidates_from_inventory(inv)[0]
        out = self.root / "out"; result = generate_sample(candidate, raw_root=self.raw, output_root=out,
            expected_commit=COMMIT, annotation_sha256=inv["annotation_sha256"])
        self.assertEqual(result["status"], "generated"); sample = out / candidate.sample_id()
        left, right = probe_video(sample / "input_video.mp4"), probe_video(sample / "target_video.mp4")
        self.assertEqual((left.width, left.height, left.fps, left.num_frames), (320, 240, 30.0, 30))
        self.assertEqual((right.width, right.height, right.fps, right.num_frames), (560, 240, 30.0, 30))
        metadata = json.loads((sample / "metadata.json").read_text())
        self.assertFalse(metadata["optional"]["normalization"]["rgb_used_for_temperature_inference"])
        self.assertEqual(metadata["optional"]["publisher_class_id"], 23)
        self.assertEqual(metadata["optional"]["label_panel"]["publisher_label"], "typing")
        self.assertNotIn("class_id", metadata["optional"]["label_panel"])
        self.assertNotIn("class ID", (sample / "prompt.txt").read_text())
        self.assertEqual(generate_sample(candidate, raw_root=self.raw, output_root=out,
            expected_commit=COMMIT, annotation_sha256=inv["annotation_sha256"])["status"], "verified-existing")
        self.assertEqual(audit_sample(sample, expected_commit=COMMIT)["status"], "valid")
    def test_25fps_source_is_preserved(self):
        inv = build_candidate_inventory(self.annotation, enforce_counts=False); candidate = candidates_from_inventory(inv)[1]
        out = self.root / "out25"; generate_sample(candidate, raw_root=self.raw, output_root=out,
            expected_commit=COMMIT, annotation_sha256=inv["annotation_sha256"])
        sample = out / candidate.sample_id()
        self.assertEqual(probe_video(sample / "input_video.mp4").fps, 25.0)
        self.assertEqual(probe_video(sample / "target_video.mp4").fps, 25.0)

    def test_over_12_seconds_keeps_center_six_seconds(self):
        inv = build_candidate_inventory(self.annotation, enforce_counts=False); candidate = candidates_from_inventory(inv)[2]
        out = self.root / "out-long"; generate_sample(candidate, raw_root=self.raw, output_root=out,
            expected_commit=COMMIT, annotation_sha256=inv["annotation_sha256"])
        sample = out / candidate.sample_id(); metadata = json.loads((sample / "metadata.json").read_text())
        window = metadata["optional"]["normalization"]["temporal_window"]
        self.assertEqual(probe_video(sample / "input_video.mp4").num_frames, 180)
        self.assertEqual((window["mode"], window["source_frame_start_inclusive"],
                          window["source_frame_end_exclusive"]), ("center-six-seconds", 135, 315))

    def test_exactly_12_seconds_remains_complete(self):
        inv = build_candidate_inventory(self.annotation, enforce_counts=False); candidate = candidates_from_inventory(inv)[3]
        out = self.root / "out-boundary"; generate_sample(candidate, raw_root=self.raw, output_root=out,
            expected_commit=COMMIT, annotation_sha256=inv["annotation_sha256"])
        sample = out / candidate.sample_id(); metadata = json.loads((sample / "metadata.json").read_text())
        self.assertEqual(probe_video(sample / "input_video.mp4").num_frames, 300)
        self.assertEqual(metadata["optional"]["normalization"]["temporal_window"]["mode"], "complete-source")

if __name__ == "__main__": unittest.main()
