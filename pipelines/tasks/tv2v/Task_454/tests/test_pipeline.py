from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    CANONICAL_FILES,
    Selection,
    build_metadata,
    decode_video,
    decoded_psnr,
    file_inventory,
    generate_sample,
    load_selection_document,
    open_source,
    resolve_ffmpeg,
)
from src.pipeline.config import EXPECTED_DEMOS_PER_FILE, EXPECTED_SUITES  # noqa: E402


COMMIT = "a" * 40


class Task454PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.hdf5"
        self.selection = Selection(
            candidate_ordinal=13,
            strata=("suite-libero-10", "synthetic-test"),
            selection_reason="synthetic deterministic unit test",
            source_path=(
                "libero_10/"
                "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5"
            ),
            s3_key=(
                "raw/taxonomy/"
                "Task_454_libero_language_conditioned_video_continuation_data-pipeline/"
                "libero_10/"
                "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5"
            ),
            version_id="unit-test-version",
            source_bytes=1,
            source_sha256="0" * 64,
            demo="demo_13",
            frames=60,
            instruction="turn on the stove and put the moka pot on it",
            problem_name="libero_kitchen_tabletop_manipulation",
            bddl_file_name=(
                "libero/libero/bddl_files/libero_10/"
                "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl"
            ),
        )
        self._create_source()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _create_source(self) -> None:
        frames = np.empty((60, 128, 128, 3), dtype=np.uint8)
        y, x = np.indices((128, 128))
        for index in range(60):
            frames[index, :, :, 0] = (x + index * 3) % 256
            frames[index, :, :, 1] = (y + index * 5) % 256
            frames[index, :, :, 2] = (x + y + index * 7) % 256
        with h5py.File(self.source, "w") as root:
            data = root.create_group("data")
            data.attrs["problem_info"] = json.dumps(
                {
                    "domain_name": "robosuite",
                    "problem_name": self.selection.problem_name,
                    "language_instruction": self.selection.instruction,
                }
            )
            data.attrs["env_args"] = json.dumps(
                {"env_kwargs": {"control_freq": 20}}
            )
            data.attrs["bddl_file_name"] = self.selection.bddl_file_name
            data.attrs["macros_image_convention"] = "opengl"
            demo = data.create_group(self.selection.demo)
            obs = demo.create_group("obs")
            obs.create_dataset("agentview_rgb", data=frames)
            obs.create_dataset("eye_in_hand_rgb", data=np.flip(frames, axis=2))
            demo.create_dataset("actions", data=np.zeros((60, 7), dtype=np.float32))
            demo.create_dataset("states", data=np.zeros((60, 10), dtype=np.float32))
            rewards = np.zeros(60, dtype=np.uint8)
            rewards[-1] = 1
            dones = rewards.copy()
            demo.create_dataset("rewards", data=rewards)
            demo.create_dataset("dones", data=dones)

    def test_generate_resume_and_reproduce(self) -> None:
        ffmpeg = resolve_ffmpeg()
        output_root = self.root / "output"
        first = generate_sample(
            self.selection,
            hdf5_path=self.source,
            output_root=output_root,
            commit=COMMIT,
            ffmpeg=ffmpeg,
        )
        self.assertEqual({item.name for item in first.iterdir()}, CANONICAL_FILES)
        before = file_inventory(first)
        resumed = generate_sample(
            self.selection,
            hdf5_path=self.source,
            output_root=output_root,
            commit=COMMIT,
            ffmpeg=ffmpeg,
        )
        self.assertEqual(before, file_inventory(resumed))
        reproduced = generate_sample(
            self.selection,
            hdf5_path=self.source,
            output_root=self.root / "reproduction",
            commit=COMMIT,
            ffmpeg=ffmpeg,
        )
        self.assertEqual(before, file_inventory(reproduced))
        decoded_input = decode_video(first / "input_video.mp4", ffmpeg=ffmpeg)
        self.assertEqual(decoded_input.shape[0], 20)
        self.assertEqual(decode_video(first / "target_video.mp4", ffmpeg=ffmpeg).shape[0], 40)
        with h5py.File(self.source, "r") as source:
            raw_input = np.asarray(
                source["data"][self.selection.demo]["obs"]["agentview_rgb"][:20],
                dtype=np.uint8,
            )
        upright_input = np.flip(raw_input, axis=1)
        upright_psnr = decoded_psnr(upright_input, decoded_input)
        raw_psnr = decoded_psnr(raw_input, decoded_input)
        self.assertGreater(upright_psnr, 30.0)
        self.assertGreater(upright_psnr, raw_psnr + 10.0)
        metadata = json.loads((first / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=self.selection.sample_id, expected_commit=COMMIT)
        self.assertEqual(metadata["optional"]["input_frame_range"], [0, 20])
        self.assertEqual(metadata["optional"]["target_frame_range"], [20, 60])
        self.assertEqual(
            metadata["optional"]["source_to_output_transform"], "vertical-flip"
        )
        self.assertEqual(metadata["optional"]["output_image_convention"], "opencv")
        self.assertNotIn("selection_strata", metadata["optional"])

    def test_review_strata_do_not_change_logical_sample_identity(self) -> None:
        root, context = open_source(self.selection, self.source)
        try:
            first = build_metadata(context, commit=COMMIT)
        finally:
            root.close()
        changed = replace(
            self.selection,
            strata=("different-review-stratum",),
            selection_reason="different review-only reason",
        )
        root, changed_context = open_source(changed, self.source)
        try:
            second = build_metadata(changed_context, commit=COMMIT)
        finally:
            root.close()
        self.assertEqual(first, second)

    def test_complete_full_selection_schema(self) -> None:
        rows = []
        ordinal = 0
        for suite, file_count in EXPECTED_SUITES.items():
            for file_index in range(file_count):
                source_path = f"{suite}/source-{file_index:03d}.hdf5"
                for demo_index in range(EXPECTED_DEMOS_PER_FILE):
                    rows.append(
                        {
                            "candidate_ordinal": ordinal,
                            "strata": [f"suite-{suite}", "duration-short"],
                            "selection_reason": "complete-frozen-population",
                            "source_path": source_path,
                            "s3_key": "raw/taxonomy/Task_454/" + source_path,
                            "version_id": f"version-{file_index}",
                            "source_bytes": 1,
                            "source_sha256": f"{ordinal + 1:064x}"[-64:],
                            "demo": f"demo_{demo_index}",
                            "frames": 60,
                            "instruction": f"instruction for {source_path}",
                            "problem_name": "synthetic",
                            "bddl_file_name": "synthetic.bddl",
                        }
                    )
                    ordinal += 1
        document = {
            "schema_version": "task454-full-selection/1",
            "source_revision": (
                "f13aa24a3da8c43c7225569f28c562979fa0e35a"
            ),
            "raw_manifest_version_id": "66onsDhCd3v.0GNAJS0L53Zyr1Q5AATt",
            "raw_manifest_digest_sha256": (
                "c26f889789281f5787e64da269f4250567e169bfddeee3e187d3dc952564b6c5"
            ),
            "candidate_count": len(rows),
            "eligible_count": len(rows),
            "exclusion_count": 0,
            "suite_candidate_counts": {
                suite: count * EXPECTED_DEMOS_PER_FILE
                for suite, count in EXPECTED_SUITES.items()
            },
            "selections": rows,
            "exclusions": [],
        }
        path = self.root / "full-selection.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        scope, selections, exclusions, _ = load_selection_document(path)
        self.assertEqual(scope, "full")
        self.assertEqual(len(selections), 6500)
        self.assertEqual(exclusions, [])

    def test_existing_output_rejects_commit_drift(self) -> None:
        ffmpeg = resolve_ffmpeg()
        output_root = self.root / "output"
        generate_sample(
            self.selection,
            hdf5_path=self.source,
            output_root=output_root,
            commit=COMMIT,
            ffmpeg=ffmpeg,
        )
        with self.assertRaisesRegex(ValueError, "commit"):
            generate_sample(
                self.selection,
                hdf5_path=self.source,
                output_root=output_root,
                commit="b" * 40,
                ffmpeg=ffmpeg,
            )


if __name__ == "__main__":
    unittest.main()
