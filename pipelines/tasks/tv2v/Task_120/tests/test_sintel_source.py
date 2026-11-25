from __future__ import annotations

import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.pipeline.config import PIPELINE_VERSION
from src.pipeline.flow import FLO_MAGIC, decode_mask, read_flo
from src.pipeline.pipeline import EXPECTED_SINTEL_CANDIDATES, PipelineConfig, TaskPipeline
from src.pipeline.sources import discover_sequences


def _flo(flow: np.ndarray) -> bytes:
    height, width, channels = flow.shape
    if channels != 2:
        raise ValueError("fixture flow must have two channels")
    return struct.pack("<fii", FLO_MAGIC, width, height) + flow.astype("<f4").tobytes()


def _png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("fixture PNG encoding failed")
    return encoded.tobytes()


class SintelSourceTest(unittest.TestCase):
    def _archive(self, path: Path, include_invalid: bool = True) -> None:
        prefix = "MPI-Sintel-complete/training"
        flow = np.zeros((4, 8, 2), dtype=np.float32)
        flow[..., 0] = 2.0
        invalid = np.zeros((4, 8), dtype=np.uint8)
        invalid[0, 0] = 255
        with zipfile.ZipFile(path, "w") as archive:
            for render_pass in ("clean", "final"):
                for frame_id in ("0001", "0002"):
                    archive.writestr(
                        f"{prefix}/{render_pass}/scene_1/frame_{frame_id}.png",
                        _png(np.zeros((4, 8, 3), dtype=np.uint8)),
                    )
            archive.writestr(f"{prefix}/flow/scene_1/frame_0001.flo", _flo(flow))
            if include_invalid:
                archive.writestr(
                    f"{prefix}/invalid/scene_1/frame_0001.png",
                    _png(invalid),
                )

    def test_discovers_clean_and_final_with_n_to_n_minus_one_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "MPI-Sintel-complete.zip"
            self._archive(archive_path)
            sources = discover_sequences(archive_path)
            try:
                self.assertEqual(
                    [source.stable_key for source in sources],
                    ["clean/scene_1", "final/scene_1"],
                )
                for source in sources:
                    self.assertEqual(source.rgb_frame_ids, ["0001", "0002"])
                    self.assertEqual(source.flow_frame_ids, ["0001"])
                    flow = read_flo(source.read_flow("0001"), "fixture flow")
                    invalid = decode_mask(
                        source.read_invalid("0001"), flow.shape[:2], "fixture mask"
                    )
                    self.assertEqual(flow.shape, (4, 8, 2))
                    self.assertTrue(np.all(flow[..., 0] == 2.0))
                    self.assertEqual(int(invalid.sum()), 1)
            finally:
                for source in sources:
                    source.close()

    def test_rejects_missing_invalid_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "MPI-Sintel-complete.zip"
            self._archive(archive_path, include_invalid=False)
            with self.assertRaisesRegex(ValueError, "missing invalid mask"):
                discover_sequences(archive_path)

    def test_read_flo_rejects_nonfinite_vectors(self) -> None:
        flow = np.zeros((4, 8, 2), dtype=np.float32)
        flow[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite vectors"):
            read_flo(_flo(flow), "fixture flow")

    def test_pipeline_contract_is_sintel_only(self) -> None:
        self.assertEqual(EXPECTED_SINTEL_CANDIDATES, 46)
        self.assertEqual(PIPELINE_VERSION, "1.8.0-sintel-clarity")
        self.assertNotIn("dynamic_replica_root", PipelineConfig.__dataclass_fields__)

    def test_pipeline_fails_closed_when_candidate_count_is_not_46(self) -> None:
        source = Mock()
        with tempfile.TemporaryDirectory() as temporary, patch(
            "src.pipeline.pipeline.discover_sequences", return_value=[source]
        ):
            config = PipelineConfig(
                dataset_root=Path(temporary),
                output_root=Path(temporary) / "output",
                pipeline_commit="a" * 40,
            )
            with self.assertRaisesRegex(ValueError, "Expected 46 Sintel candidates"):
                TaskPipeline(config).run()
        source.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
