from __future__ import annotations

import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import TaskSample, verify_video_encoding, write_sample  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BASE_FPS,
    MAX_DURATION_SECONDS,
    OUTPUT_WIDTH,
    PIPELINE_VERSION,
    PROMPT,
    STATUS_HEIGHT,
    output_frame_rate,
    phase_labels,
)
from src.pipeline.pipeline import (  # noqa: E402
    CENSUS_CONFIG_SHA256,
    CENSUS_EXECUTION_SNAPSHOT_SHA256,
    CENSUS_PIPELINE_SHA256,
    CENSUS_SCRIPT_SHA256,
    CENSUS_SERVICE_UNIT_SHA256,
    ELIGIBILITY_RULE,
    canonical_candidates,
    canonical_json,
    choose_frames,
    eligible_candidates,
    encode,
    generate,
    load_eligible_population,
    load_population_inventory,
    load_selection,
    load_source_manifest,
    population_ordinal,
    semantic_phase_index,
    stable,
    stable_symbol,
    status_panel,
    validate_selection_replay,
    validate_source_extraction,
    verify_locked_dependencies,
)
from scripts.audit_samples import native_timeline_metrics  # noqa: E402


class Task375PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source_manifest = load_source_manifest(
            ROOT / "source_manifests" / "2026-09-01_vima-data.json"
        )
        cls.population = load_population_inventory(
            ROOT / "source_manifests" / "2026-09-01_vima-data-population.json.gz"
        )
        cls.eligible_population = load_eligible_population(
            ROOT
            / "source_manifests"
            / "2026-09-03_vima-data-fresh-replay-eligible.json.gz",
            source_manifest=cls.source_manifest,
            population_inventory=cls.population,
        )

    def test_population_ordinals_cover_all_three_families(self) -> None:
        self.assertEqual(population_ordinal("follow_order", "000000", self.population), 0)
        self.assertEqual(population_ordinal("follow_order", "100262", self.population), 49_999)
        self.assertEqual(
            population_ordinal("pick_in_order_then_restore", "000000", self.population),
            50_000,
        )
        self.assertEqual(
            population_ordinal("rearrange_then_restore", "100161", self.population),
            149_999,
        )

    def test_first_n_is_deterministic_and_counts_skipped_candidates(self) -> None:
        self.assertEqual(
            canonical_candidates(self.population, 3),
            [
                {"family": "follow_order", "trajectory_id": "000000", "population_ordinal": 0},
                {"family": "follow_order", "trajectory_id": "000001", "population_ordinal": 1},
                {"family": "follow_order", "trajectory_id": "000002", "population_ordinal": 2},
            ],
        )

    def test_eligible_population_is_source_bound_and_keeps_sparse_ordinals(self) -> None:
        records = [
            {
                "family": "follow_order",
                "trajectory_id": "000000",
                "population_ordinal": 0,
                "oracle_action_count": 2,
                "restore_action_index": None,
            },
            {
                "family": "pick_in_order_then_restore",
                "trajectory_id": "000000",
                "population_ordinal": 50_000,
                "oracle_action_count": 3,
                "restore_action_index": None,
            },
        ]
        document = {
            "schema": "task375-fresh-replay-eligible-population/1",
            "inventory_builder_sha256": "",
            "source_population_inventory_digest": "d64f29ca101b3255f8a373d58397b268d7445d4336c66b0e7f7195bf8d330311",
            "source_archive_sha256": "65d3f1bec7d95ca80214eb1ce1c5deb1a79f0ceb9517eb516b8a5e88dae52510",
            "vima_bench_commit": "97e0af11e126fd477c9d81eeabfb6c739021c680",
            "census_script_sha256": CENSUS_SCRIPT_SHA256,
            "census_service_unit_sha256": CENSUS_SERVICE_UNIT_SHA256,
            "census_pipeline_sha256": CENSUS_PIPELINE_SHA256,
            "census_config_sha256": CENSUS_CONFIG_SHA256,
            "census_execution_snapshot_sha256": CENSUS_EXECUTION_SNAPSHOT_SHA256,
            "population_inventory_file_sha256": "15a0094d6fa65e4ad0ba3a656f8a65778b89d019056a76e4d4ac74b907aea058",
            "eligibility_rule": ELIGIBILITY_RULE,
            "source_candidate_units": 150_000,
            "eligible_units": 2,
            "excluded_units": 149_998,
            "records": records,
            "inventory_digest": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            task_root = Path(directory)
            inventory_path = task_root / "source_manifests" / "eligible.json.gz"
            report_path = task_root / "design" / "census.json"
            builder_path = task_root / "scripts" / "build_eligibility_inventory.py"
            inventory_path.parent.mkdir()
            report_path.parent.mkdir()
            builder_path.parent.mkdir()
            builder_path.write_bytes(b"synthetic builder")
            document["inventory_builder_sha256"] = hashlib.sha256(
                builder_path.read_bytes()
            ).hexdigest()
            unsigned = dict(document)
            unsigned.pop("inventory_digest")
            document["inventory_digest"] = hashlib.sha256(
                canonical_json(unsigned)
            ).hexdigest()
            payload = gzip.compress(canonical_json(document), mtime=0)
            inventory_path.write_bytes(payload)
            report = {
                "schema": "task375-fresh-replay-census-report/1",
                "status": "complete",
                "inventory_builder_sha256": document["inventory_builder_sha256"],
                "source_candidate_units": 150_000,
                "eligible_units": 2,
                "excluded_units": 149_998,
                "eligible_inventory_bytes": len(payload),
                "eligible_inventory_sha256": hashlib.sha256(payload).hexdigest(),
                "eligible_inventory_digest": document["inventory_digest"],
            }
            report["report_sha256"] = hashlib.sha256(
                canonical_json(report)
            ).hexdigest()
            report_payload = (
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            report_path.write_bytes(report_payload)
            source_manifest = {
                "eligibility_inventory": {
                    "relative_path": "source_manifests/eligible.json.gz",
                    "file_sha256": hashlib.sha256(payload).hexdigest(),
                    "inventory_digest": document["inventory_digest"],
                    "source_candidate_units": 150_000,
                    "included_units": 2,
                    "excluded_units": 149_998,
                    "census_report": {
                        "relative_path": "design/census.json",
                        "file_sha256": hashlib.sha256(report_payload).hexdigest(),
                        "report_sha256": report["report_sha256"],
                    },
                }
            }
            loaded = load_eligible_population(
                inventory_path,
                source_manifest=source_manifest,
                population_inventory=self.population,
            )
            self.assertEqual(
                [row["population_ordinal"] for row in eligible_candidates(loaded)],
                [0, 50_000],
            )
            self.assertEqual(
                [row["eligible_population_ordinal"] for row in eligible_candidates(loaded)],
                [0, 1],
            )

    def test_gate_b_selection_is_eight_risk_weighted_rows_in_canonical_order(self) -> None:
        records = load_selection(
            ROOT / "eval" / "2026-09-01_gate-b-selection.json",
            self.population,
            self.eligible_population,
        )
        self.assertEqual(len(records), 8)
        self.assertEqual(records[0]["population_ordinal"], 0)
        self.assertEqual(records[-1]["population_ordinal"], 107_604)
        self.assertEqual(
            [record["population_ordinal"] for record in records],
            [0, 50_000, 50_146, 100_000, 100_004, 100_280, 100_610, 107_604],
        )
        self.assertEqual(
            {record["oracle_action_count"] for record in records}, set(range(1, 8))
        )

    def test_human_prompt_and_readme_version_match_runtime_constants(self) -> None:
        self.assertEqual((ROOT / "prompt_v1.txt").read_text(encoding="utf-8"), PROMPT + "\n")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"Pipeline version: `{PIPELINE_VERSION}`.", readme)

    def test_runtime_matches_every_pinned_dependency(self) -> None:
        observed = verify_locked_dependencies(ROOT / "requirements.lock.txt")
        self.assertIn("pybullet", observed)
        self.assertIn("torch", observed)
        self.assertGreater(len(observed), 20)

    def test_source_extraction_report_binds_every_selected_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "vima_v6"
            source = data_root / "follow_order" / "000000"
            source.mkdir(parents=True)
            member_hashes = {}
            for name, payload in (
                ("trajectory.pkl", b"trajectory"),
                ("action.pkl", b"action"),
            ):
                (source / name).write_bytes(payload)
                member_hashes[name] = hashlib.sha256(payload).hexdigest()
            candidates = [
                {
                    "family": "follow_order",
                    "trajectory_id": "000000",
                    "population_ordinal": 0,
                }
            ]
            report = {
                "schema": "task375-source-extraction/3",
                "archive": {"bytes": 10, "sha256": "a" * 64},
                "source_population_inventory_sha256": "15a0094d6fa65e4ad0ba3a656f8a65778b89d019056a76e4d4ac74b907aea058",
                "eligible_population_inventory_sha256": "b" * 64,
                "eligible_population_inventory_digest": "c" * 64,
                "output_root": str(data_root.resolve()),
                "record_count": 1,
                "records": [
                    {
                        **candidates[0],
                        "relative_directory": "follow_order/000000",
                        "member_sha256": member_hashes,
                    }
                ],
            }
            report_path = root / "extraction.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            source_manifest = {
                "eligibility_inventory": {
                    "file_sha256": "b" * 64,
                    "inventory_digest": "c" * 64,
                }
            }
            validate_source_extraction(
                report_path,
                data_root=data_root,
                archive_identity=report["archive"],
                candidates=candidates,
                source_manifest=source_manifest,
            )
            unexpected = data_root / "unexpected-empty-family"
            unexpected.mkdir()
            with self.assertRaises(ValueError):
                validate_source_extraction(
                    report_path,
                    data_root=data_root,
                    archive_identity=report["archive"],
                    candidates=candidates,
                    source_manifest=source_manifest,
                )
            unexpected.rmdir()
            (source / "action.pkl").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                validate_source_extraction(
                    report_path,
                    data_root=data_root,
                    archive_identity=report["archive"],
                    candidates=candidates,
                    source_manifest=source_manifest,
                )

    def test_source_runtime_namespace_and_asset_roots_normalize_semantically(self) -> None:
        self.assertEqual(
            stable_symbol("vimasim.tasks.example", "Thing"),
            stable_symbol("vima_bench.tasks.example", "Thing"),
        )
        self.assertEqual(
            stable("/old/checkout/vimasim/tasks/assets/textures/example.jpg"),
            stable("/opt/runtime/vima_bench/tasks/assets/textures/example.jpg"),
        )

    def test_frame_selection_retains_every_native_capture(self) -> None:
        captures = [
            {"rgb": np.full((2, 2, 3), index, dtype=np.uint8), "phase": 0, "sim_step": index}
            for index in range(100)
        ]
        selected, report = choose_frames(captures)
        self.assertEqual(len(selected), 100)
        self.assertEqual(report["selected_unique_scene_count"], 100)
        self.assertEqual(report["repeated_frame_slots"], 0)
        self.assertEqual(report["selected_capture_indices"], list(range(100)))
        self.assertEqual([row["sim_step"] for row in selected], list(range(100)))

    def test_frame_selection_never_synthesizes_repeats(self) -> None:
        for available in range(1, 82):
            with self.subTest(available=available):
                captures = [
                    {
                        "rgb": np.full((2, 2, 3), index, dtype=np.uint8),
                        "phase": 0,
                        "sim_step": index,
                    }
                    for index in range(available)
                ]
                selected, report = choose_frames(captures)
                self.assertEqual(len(selected), available)
                self.assertEqual(
                    report["selected_unique_annotated_state_count"], available
                )
                self.assertEqual(report["repeated_frame_slots"], 0)
                self.assertEqual(report["dropped_frame_slots"], 0)
                self.assertEqual(report["interpolated_frame_slots"], 0)
                self.assertEqual(report["selected_capture_indices"], list(range(available)))

    def test_frame_selection_keeps_a_stage_change_when_scene_pixels_repeat(self) -> None:
        shared = np.zeros((2, 2, 3), dtype=np.uint8)
        captures = [
            {"rgb": shared, "phase": 0, "sim_step": 0},
            {"rgb": shared, "phase": 1, "sim_step": 1},
        ]
        selected, report = choose_frames(captures)
        self.assertEqual(len(selected), 2)
        self.assertEqual(report["unique_scene_count"], 1)
        self.assertEqual(report["phase_aware_unique_state_count"], 2)
        self.assertEqual(report["repeated_frame_slots"], 0)
        self.assertEqual(report["naturally_repeated_scene_slots"], 1)
        self.assertEqual(sorted({row["phase"] for row in selected}), [0, 1])

    def test_frame_selection_keeps_every_stage_and_state(self) -> None:
        captures = [
            {
                "rgb": np.full((2, 2, 3), index % 256, dtype=np.uint8),
                "phase": 0 if index < 98 else index - 97,
                "sim_step": index,
            }
            for index in range(100)
        ]
        selected, report = choose_frames(captures)
        self.assertEqual(len(selected), 100)
        self.assertEqual(sorted({row["phase"] for row in selected}), [0, 1, 2])
        self.assertEqual(report["repeated_frame_slots"], 0)

    def test_native_timeline_audit_requires_one_to_one_capture_indices(self) -> None:
        scenes = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(64)]
        metrics = native_timeline_metrics(scenes, list(range(64)))
        self.assertEqual(metrics["decoded_native_capture_count"], 64)
        self.assertEqual(metrics["decoded_artificial_repeat_slots"], 0)
        with self.assertRaisesRegex(ValueError, "complete and contiguous"):
            native_timeline_metrics(scenes, list(reversed(range(64))))

    def test_output_frame_rate_keeps_short_rollouts_at_base_rate(self) -> None:
        self.assertEqual(float(output_frame_rate(64)), float(BASE_FPS))
        self.assertLessEqual(64 / float(output_frame_rate(64)), MAX_DURATION_SECONDS)

    def test_output_frame_rate_caps_long_rollouts_at_ten_seconds(self) -> None:
        for frame_count in (165, 225, 258, 386, 466):
            with self.subTest(frame_count=frame_count):
                rate = output_frame_rate(frame_count)
                self.assertEqual(frame_count / float(rate), MAX_DURATION_SECONDS)

    def test_annotation_changes_only_the_status_band_contract(self) -> None:
        neutral = status_panel("follow_order", 0, 2, annotated=False)
        active = status_panel("follow_order", 0, 2, annotated=True)
        self.assertEqual(neutral.shape, (STATUS_HEIGHT, OUTPUT_WIDTH, 3))
        self.assertEqual(active.shape, neutral.shape)
        self.assertFalse(np.array_equal(neutral, active))

    @mock.patch("core.base.subprocess.run")
    @mock.patch("core.base.imageio_ffmpeg.get_ffmpeg_exe", return_value="/bundled/ffmpeg")
    @mock.patch("core.base.imageio_ffmpeg.read_frames")
    def test_encoding_validation_uses_the_pinned_ffmpeg_without_ffprobe(
        self, read_frames: mock.Mock, _get_ffmpeg: mock.Mock, run: mock.Mock
    ) -> None:
        read_frames.return_value = iter(
            [
                {"codec": "h264", "pix_fmt": "yuv420p"},
                b"frame-0",
                b"frame-1",
            ]
        )
        run.return_value = mock.Mock(
            stderr=(
                "  Stream #0:0(und): Video: h264 (High), yuv420p, 960x600\n"
                "Stream mapping:\n"
                "  Stream #0:0 -> #0:0\n"
                "[Parsed_showinfo_0] n: 0 pts: 0 pts_time:0\n"
                "[Parsed_showinfo_0] n: 1 pts: 1024 pts_time:0.1\n"
            )
        )
        verify_video_encoding("sample.mp4", 2)
        command = run.call_args.args[0]
        self.assertEqual(command[0], "/bundled/ffmpeg")
        self.assertNotIn("ffprobe", command)

    @mock.patch("core.base.imageio_ffmpeg.get_ffmpeg_exe", return_value="/bundled/ffmpeg")
    @mock.patch("core.base.imageio_ffmpeg.read_frames")
    @mock.patch("core.base.subprocess.run")
    def test_encoding_validation_rejects_an_audio_stream(
        self, run: mock.Mock, read_frames: mock.Mock, _get_ffmpeg: mock.Mock
    ) -> None:
        read_frames.return_value = iter(
            [{"codec": "h264", "pix_fmt": "yuv420p"}, b"frame-0"]
        )
        run.return_value = mock.Mock(
            stderr=(
                "  Stream #0:0(und): Video: h264 (High), yuv420p, 960x600\n"
                "  Stream #0:1(und): Audio: aac, 44100 Hz, stereo\n"
                "Stream mapping:\n"
                "  Stream #0:0 -> #0:0\n"
                "[Parsed_showinfo_0] n: 0 pts: 0 pts_time:0\n"
            )
        )
        with self.assertRaises(ValueError):
            verify_video_encoding("sample.mp4", 1)

    @mock.patch("src.pipeline.pipeline.imageio_ffmpeg.get_ffmpeg_exe", return_value="/bundled/ffmpeg")
    @mock.patch("src.pipeline.pipeline.subprocess.run")
    def test_video_encoder_is_create_only(
        self, run: mock.Mock, _get_ffmpeg: mock.Mock
    ) -> None:
        encode(Path("frames"), Path("output.mp4"), output_frame_rate(165))
        command = run.call_args.args[0]
        self.assertIn("-n", command)
        self.assertNotIn("-y", command)
        self.assertEqual(command[command.index("-framerate") + 1], "33/2")

    def test_rearrange_labels_use_two_semantic_stages_for_every_action_count(self) -> None:
        cases = ((1, 0), (2, 1), (3, 1), (4, 2), (5, 3), (6, 3), (7, 3))
        for action_count, restore_action_index in cases:
            with self.subTest(
                action_count=action_count,
                restore_action_index=restore_action_index,
            ):
                labels = phase_labels(
                    "rearrange_then_restore",
                    action_count,
                    restore_action_index=restore_action_index,
                )
                self.assertEqual(
                    labels,
                    ("Match reference arrangement", "Restore original layout"),
                )

    def test_rearrange_labels_require_a_valid_restore_boundary(self) -> None:
        for restore_action_index in (None, -1, 4):
            with self.subTest(restore_action_index=restore_action_index):
                with self.assertRaises(ValueError):
                    phase_labels(
                        "rearrange_then_restore",
                        4,
                        restore_action_index=restore_action_index,
                    )

    def test_pick_retry_does_not_create_a_fake_fourth_subgoal(self) -> None:
        self.assertEqual(
            phase_labels("pick_in_order_then_restore", 4),
            (
                "Move object to target 1",
                "Move object to target 2",
                "Restore object to start",
            ),
        )

    def test_semantic_phase_uses_remaining_goals_not_action_ordinal(self) -> None:
        task = mock.Mock(goals=[object()], _deduped_achieved=0, _n_deduped_goals=1)
        env = mock.Mock(task=task)
        self.assertEqual(
            semantic_phase_index(env, "pick_in_order_then_restore", 4), 2
        )
        task.goals = []
        self.assertEqual(
            semantic_phase_index(env, "pick_in_order_then_restore", 4), 3
        )

    def test_initially_satisfied_rearrange_starts_on_restore_stage(self) -> None:
        task = mock.Mock(goals=[object()], _deduped_achieved=1, _n_deduped_goals=1)
        env = mock.Mock(task=task)
        self.assertEqual(
            semantic_phase_index(env, "rearrange_then_restore", 1), 1
        )

    def test_gate_b_replay_must_match_frozen_action_count_and_boundary(self) -> None:
        selected = {"oracle_action_count": 1, "expected_restore_action_index": 0}
        validate_selection_replay(
            selected, {"steps": 1, "restore_action_index": 0}
        )
        with self.assertRaises(ValueError):
            validate_selection_replay(
                selected, {"steps": 1, "restore_action_index": 1}
            )

    def test_atomic_staging_uses_the_canonical_sample_directory_name(self) -> None:
        sample_id = "Task_375_prompt_conditioned_robot_subgoal_progress_visualization_000000000"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_video = root / "input.mp4"
            target_video = root / "target.mp4"
            reference_image = root / "reference.png"
            for path in (input_video, target_video):
                path.write_bytes(b"video")
            reference_image.write_bytes(b"png")
            sample = TaskSample(
                sample_id=sample_id,
                input_video=input_video,
                target_video=target_video,
                reference_image=reference_image,
                prompt="prompt",
                metadata={"pipeline": {"commit": "1" * 40}},
            )

            def verify(path: Path, **_: object) -> dict:
                self.assertEqual(Path(path).name, sample_id)
                return {}

            with mock.patch("core.base.validate_sample", side_effect=verify):
                destination, resumed = write_sample(sample, root / "output")
            self.assertFalse(resumed)
            self.assertEqual(destination.name, sample_id)

    def test_stale_partial_staging_is_preserved_and_rejected(self) -> None:
        sample_id = "Task_375_prompt_conditioned_robot_subgoal_progress_visualization_000000000"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / f".staging-{sample_id}"
            staging.mkdir()
            sample = TaskSample(
                sample_id=sample_id,
                input_video=root / "unused-input.mp4",
                target_video=root / "unused-target.mp4",
                reference_image=root / "unused-reference.png",
                prompt="prompt",
                metadata={"pipeline": {"commit": "1" * 40}},
            )
            with self.assertRaises(FileExistsError):
                write_sample(sample, root)
            self.assertTrue(staging.is_dir())

    def test_failed_sample_validation_preserves_staging_for_diagnosis(self) -> None:
        sample_id = "Task_375_prompt_conditioned_robot_subgoal_progress_visualization_000000000"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_video = root / "input.mp4"
            target_video = root / "target.mp4"
            reference_image = root / "reference.png"
            input_video.write_bytes(b"input")
            target_video.write_bytes(b"target")
            reference_image.write_bytes(b"reference")
            sample = TaskSample(
                sample_id=sample_id,
                input_video=input_video,
                target_video=target_video,
                reference_image=reference_image,
                prompt="prompt",
                metadata={"pipeline": {"commit": "1" * 40}},
            )
            with mock.patch(
                "core.base.validate_sample", side_effect=ValueError("invalid media")
            ):
                with self.assertRaisesRegex(ValueError, "invalid media"):
                    write_sample(sample, root / "output")
            staging = root / "output" / f".staging-{sample_id}" / sample_id
            self.assertTrue((staging / "input_video.mp4").is_file())
            self.assertTrue((staging / "reference" / "reference_image.png").is_file())

    def test_generation_rejects_an_unexpected_output_before_rendering(self) -> None:
        candidate = {
            "family": "follow_order",
            "trajectory_id": "000000",
            "population_ordinal": 0,
            "eligible_population_ordinal": 0,
            "oracle_action_count": 2,
            "restore_action_index": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            (output / ".staging-unrelated").mkdir()
            with mock.patch(
                "src.pipeline.pipeline.load_source_manifest", return_value={}
            ), mock.patch(
                "src.pipeline.pipeline.load_population_inventory", return_value={}
            ), mock.patch(
                "src.pipeline.pipeline.load_eligible_population",
                return_value={"records": [candidate]},
            ), mock.patch(
                "src.pipeline.pipeline.verify_source_archive",
                return_value={"bytes": 1, "sha256": "a" * 64},
            ), mock.patch(
                "src.pipeline.pipeline.verify_vima_bench_checkout"
            ), mock.patch(
                "src.pipeline.pipeline.load_vima_runtime", return_value={}
            ), mock.patch(
                "src.pipeline.pipeline.eligible_candidates", return_value=[candidate]
            ), mock.patch(
                "src.pipeline.pipeline._render_trajectory"
            ) as render:
                with self.assertRaisesRegex(ValueError, "unexpected or partial"):
                    generate(
                        data_root=root / "data",
                        source_archive=root / "source.zip",
                        source_manifest_path=root / "manifest.json",
                        population_inventory_path=root / "population.json.gz",
                        eligible_population_path=root / "eligible.json.gz",
                        vima_bench_root=root / "runtime",
                        vima_bench_archive=root / "runtime.tar.gz",
                        output_root=output,
                        commit="1" * 40,
                        allow_trusted_vima_pickle=True,
                        formal=False,
                        num_samples=1,
                    )
            render.assert_not_called()


if __name__ == "__main__":
    unittest.main()
    load_eligible_population,
