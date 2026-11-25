from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.pipeline.contract import FRAME_COUNT
from src.pipeline.media import CANVAS_HEIGHT, CANVAS_WIDTH, encode_timestamped_frames


class MediaTests(unittest.TestCase):
    def test_encoder_assigns_exact_microsecond_publisher_pts(self):
        frame = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
        frames = [frame] * FRAME_COUNT
        relative_us = [index * index * 1_003 for index in range(FRAME_COUNT)]
        timestamps_us = [1_700_000_000_000_000 + item for item in relative_us]
        probe = {
            "nb_read_frames": str(FRAME_COUNT),
            "codec_name": "h264",
            "width": CANVAS_WIDTH,
            "height": CANVAS_HEIGHT,
            "pix_fmt": "yuv420p",
            "avg_frame_rate": "1/1",
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch("src.pipeline.media.subprocess.run") as run,
            mock.patch("src.pipeline.media.ffprobe_video", return_value=probe),
            mock.patch(
                "src.pipeline.media.ffprobe_frame_timestamps_us",
                return_value=relative_us,
            ),
        ):
            destination = Path(directory) / "timestamped.mp4"
            encode_timestamped_frames(
                frames,
                timestamps_us,
                destination,
                ffmpeg="/approved/ffmpeg",
                ffprobe="/approved/ffprobe",
            )
        command = run.call_args.args[0]
        self.assertIn("-framerate", command)
        self.assertEqual(command[command.index("-framerate") + 1], "1")
        self.assertEqual(command[command.index("-fps_mode") + 1], "passthrough")
        self.assertEqual(command[command.index("-enc_time_base") + 1], "1:1000000")
        timestamp_filter = command[command.index("-vf") + 1]
        self.assertTrue(timestamp_filter.startswith("settb=expr=1/1000000,setpts="))
        self.assertIn("eq(N\\,80)*6419200", timestamp_filter)


if __name__ == "__main__":
    unittest.main()
