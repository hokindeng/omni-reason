import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.media import encode_frames, probe_video, validate_frame_window


class MediaTest(unittest.TestCase):
    def make_frames(self, root: Path) -> list[Path]:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=64x48:rate=30", "-frames:v", "4",
                "-threads", "1", str(root / "%04d.png"),
            ],
            check=True,
        )
        frames = sorted(root.glob("*.png"))
        self.assertEqual([path.name for path in frames],
                         ["0001.png", "0002.png", "0003.png", "0004.png"])
        return frames

    def test_encode_and_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = self.make_frames(root)
            output = root / "video.mp4"
            encode_frames(frames, output, 30)
            self.assertEqual(
                probe_video(output),
                {"width": 64, "height": 48, "fps": 30.0, "num_frames": 4},
            )

    def test_rejects_gap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = self.make_frames(root)
            with self.assertRaisesRegex(ValueError, "contiguous"):
                validate_frame_window([frames[0], frames[2]])

    def test_rejects_cross_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            frames = self.make_frames(first)
            other = second / frames[1].name
            other.write_bytes(frames[1].read_bytes())
            with self.assertRaisesRegex(ValueError, "one directory"):
                validate_frame_window([frames[0], other])


if __name__ == "__main__":
    unittest.main()
