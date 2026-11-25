from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import av
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO))

from core.base import load_annotations  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.pipeline.renderer import render_sample  # noqa: E402


def _video(path: Path) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(81):
            image = Image.new("RGB", (64, 48), "#224466")
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class Task527PipelineTest(unittest.TestCase):
    def test_renderer_and_metadata_contract(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task527-test-") as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "001-test.mp4"
            _video(video)
            annotations_csv = tmp_path / "boxes.csv"
            annotations_csv.write_text(
                "species_id;species;video_name;frame;bounding_boxes\n"
                "0;Mallard;001-test;0;[(5, 5, 20, 20, 0, 0)]\n"
                "0;Mallard;001-test;1;[(5, 5, 20, 20, 0, 0)]\n",
                encoding="utf-8",
            )
            guide = tmp_path / "guide"
            guide.mkdir()
            (guide / "guide.json").write_text('{"species":"Mallard"}\n', encoding="utf-8")
            sample = render_sample(
                video_path=video, output_root=tmp_path / "out",
                sample_id="Task_527_wetland_bird_species_localization_visualization_000000001",
                source_sample_id="001-test:0:80", split="train", start_frame=0,
                annotations=load_annotations(annotations_csv), video_id="001-test",
                reference_source=guide,
                commit="83c02dab946131a05671268cf0df71a76126a7e0",
            )
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["task"]["modality"], "rv2v")
            self.assertEqual(metadata["media"]["input"]["num_frames"], 81)
            validate_sample_directory(sample, expected_commit="83c02dab946131a05671268cf0df71a76126a7e0")
