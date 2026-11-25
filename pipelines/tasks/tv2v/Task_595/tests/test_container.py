from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.container import (  # noqa: E402
    MANIM_IMAGE,
    RENDER_COMPLETE_MARKER,
    container_create_command,
    extract_output_archive,
)


class ContainerTests(unittest.TestCase):
    def test_command_pins_runtime_and_security_limits(self) -> None:
        command = container_create_command(Path("job"), "Demo", "task595-test")
        joined = " ".join(command)
        self.assertIn(MANIM_IMAGE, command)
        self.assertIn("--network none", joined)
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop ALL", joined)
        self.assertIn("no-new-privileges", command)
        self.assertIn("--pids-limit 128", joined)
        self.assertIn("--memory 4g", joined)
        self.assertIn("--user 1000:1000", joined)
        self.assertIn("/output:rw,nosuid,nodev,noexec,size=2g", command)
        self.assertIn(
            "PATH=/usr/local/texlive/bin/x86_64-linux:/usr/local/bin:/usr/bin:/bin",
            command,
        )
        self.assertNotIn("/var/run/docker.sock", joined)
        self.assertEqual(command[-3:-1], ["bash", "-c"])
        self.assertIn("/job/scene.py Demo", command[-1])
        self.assertIn(f"touch {RENDER_COMPLETE_MARKER}", command[-1])
        self.assertTrue(command[-1].endswith("sleep infinity"))

    def test_output_archive_extraction_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "output.tar"
            with tarfile.open(archive_path, mode="w") as archive:
                member = tarfile.TarInfo("../escape.mp4")
                payload = b"not-a-video"
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            with self.assertRaisesRegex(RuntimeError, "unsafe path"):
                extract_output_archive(archive_path, root / "render")
            self.assertFalse((root / "escape.mp4").exists())


if __name__ == "__main__":
    unittest.main()
