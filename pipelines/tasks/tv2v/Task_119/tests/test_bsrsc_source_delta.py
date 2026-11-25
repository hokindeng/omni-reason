from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.pipeline.pipeline import _metadata
from src.pipeline.sources import SceneSource, discover_scenes


class BsrscDiscoveryTests(unittest.TestCase):
    def _write_bsrsc_zip(self, root: Path, *, omit: str | None = None) -> Path:
        archive_path = root / "BS-RSC.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for role in ("RS", "GS"):
                for index in range(50):
                    member = f"BS-RSC/train/Scene1/{role}/{index:05d}.png"
                    if member != omit:
                        archive.writestr(member, b"png")
        return archive_path

    def test_discovers_one_complete_whole_scene(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = self._write_bsrsc_zip(Path(temporary))
            scenes = discover_scenes(archive_path)
            try:
                self.assertEqual(len(scenes), 1)
                scene = scenes[0]
                self.assertEqual(scene.dataset, "BS-RSC")
                self.assertEqual(scene.stable_key, "train/Scene1")
                self.assertEqual(scene.frame_ids, tuple(f"{index:05d}" for index in range(50)))
                self.assertEqual((scene.width, scene.height, scene.fps), (1024, 768, 25.0))
                self.assertEqual(scene.read_input("00000"), b"png")
                self.assertEqual(scene.read_target("00049"), b"png")
            finally:
                for scene in scenes:
                    scene.close()

    def test_rejects_incomplete_rs_gs_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = self._write_bsrsc_zip(
                Path(temporary), omit="BS-RSC/train/Scene1/GS/00049.png"
            )
            with self.assertRaisesRegex(ValueError, "expected paired frame IDs 00000..00049"):
                discover_scenes(archive_path)


class MetadataRegressionTests(unittest.TestCase):
    @staticmethod
    def _carla_scene() -> SceneSource:
        return SceneSource(
            dataset="Carla-RS",
            split="train",
            town="Carla_town01",
            scene="seq_1",
            archive_name="carla_rs_train.zip",
            frame_ids=tuple(f"{index:04d}" for index in range(10)),
            fps=20.0,
            width=640,
            height=448,
            input_member=lambda frame_id: f"{frame_id}_rs.png",
            target_member=lambda frame_id: f"{frame_id}_gs_m.png",
            read_input=lambda frame_id: b"",
            read_target=lambda frame_id: b"",
        )

    def test_carla_source_identity_remains_backward_compatible(self) -> None:
        observed = {"width": 640, "height": 448, "fps": 20.0, "num_frames": 10}
        with patch("src.pipeline.pipeline.video_metadata", return_value=observed):
            metadata = _metadata(
                "Task_119_rolling_shutter_correction_000000001",
                self._carla_scene(),
                Path("input_video.mp4"),
                Path("target_video.mp4"),
            )
        self.assertEqual(metadata["source"], {
            "dataset": "Carla-RS",
            "split": "train",
            "sample_id": "train/Carla_town01/seq_1",
            "uri": (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_119_rolling_shutter_correction_data-pipeline/"
                "carla_rs_train.zip#train/Carla_town01/seq_1/0000_rs.png-0009_rs.png"
            ),
        })
        self.assertEqual(metadata["optional"]["source_window"], {
            "town": "Carla_town01",
            "scene": "seq_1",
            "first_frame_id": "0000",
            "last_frame_id": "0009",
            "num_frames": 10,
        })


if __name__ == "__main__":
    unittest.main()
