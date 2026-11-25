"""Small synthetic tests; no publisher Raw is placed on the local machine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline.task633 import generate, parse_case, probe_video, sha256_file, source_ids, target_filter  # noqa: E402


class Task633Tests(unittest.TestCase):
    def test_source_case_and_filter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("123/action_log.json", json.dumps({
                    "task_id": 123, "action_log": [
                        {"action_type": "MOVE_TO", "timestamp": 0.2, "action_params": {"x": 20, "y": 30}},
                        {"action_type": "CLICK", "timestamp": 1.0, "action_params": {"x": 100, "y": 100, "numClicks": 2}},
                        {"action_type": "DRAG_TO", "timestamp": 3.0, "action_params": {"x": 300, "y": 200}},
                    ]}))
                archive.writestr("123/video/video_metadata.json", json.dumps({
                    "width": 640, "height": 360, "fps": 30.0, "total_frames": 180,
                    "duration_seconds": 6.0, "can_be_played": True}))
                archive.writestr("123/video/video.mp4", b"placeholder")
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(source_ids(archive), [123])
                _, events = parse_case(archive, 123)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0].clicks, 2)
            graph = target_filter(events, 640, 360)
            self.assertEqual(graph.count("drawbox="), 3)

    def test_typing_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("1/action_log.json", json.dumps({"task_id": 1, "action_log": [
                    {"action_type": "CLICK", "timestamp": 1, "action_params": {"x": 1, "y": 1}},
                    {"action_type": "TYPING", "timestamp": 2, "action_params": {"text": "secret"}},
                ]}))
                archive.writestr("1/video/video_metadata.json", json.dumps({
                    "width": 640, "height": 360, "fps": 30.0, "total_frames": 180,
                    "duration_seconds": 6.0, "can_be_played": True}))
                archive.writestr("1/video/video.mp4", b"placeholder")
            with zipfile.ZipFile(path) as archive:
                with self.assertRaisesRegex(ValueError, "typed-content"):
                    parse_case(archive, 1)

    @unittest.skipUnless(bool(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode == 0), "ffmpeg missing")
    def test_synthetic_generation_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            video = base / "fake.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "testsrc=size=640x360:rate=30:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-threads", "1", str(video)], check=True)
            archive_path = base / "fake.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("123/action_log.json", json.dumps({"task_id": 123, "action_log": [
                    {"action_type": "CLICK", "timestamp": 1.0, "action_params": {"x": 100, "y": 100, "numClicks": 1}},
                    {"action_type": "CLICK", "timestamp": 2.0, "action_params": {"x": 200, "y": 150, "numClicks": 2}},
                    {"action_type": "DRAG_TO", "timestamp": 3.0, "action_params": {"x": 300, "y": 200}},
                ]}))
                archive.writestr("123/video/video_metadata.json", json.dumps({
                    "width": 640, "height": 360, "fps": 30.0, "total_frames": 180,
                    "duration_seconds": 6.0, "can_be_played": True}))
                archive.write(video, "123/video/video.mp4")
            kwargs = {"app": "Synthetic", "commit": "a" * 40, "source_uri": "s3://example/task633/fake.zip",
                      "source_version_id": "test-version", "expected_sha256": sha256_file(archive_path)}
            output = base / "output"
            created = generate(archive_path, 123, output, **kwargs)
            self.assertEqual(created["status"], "created")
            root = output / created["sample_id"]
            self.assertEqual({p.name for p in root.iterdir()}, {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"})
            input_probe, target_probe = probe_video(root / "input_video.mp4"), probe_video(root / "target_video.mp4")
            self.assertEqual((input_probe["num_frames"], target_probe["num_frames"]), (180, 180))
            self.assertEqual(generate(archive_path, 123, output, **kwargs)["status"], "verified-existing")
            metadata = json.loads((root / "metadata.json").read_text())
            self.assertNotIn("secret", json.dumps(metadata))


if __name__ == "__main__":
    unittest.main()
