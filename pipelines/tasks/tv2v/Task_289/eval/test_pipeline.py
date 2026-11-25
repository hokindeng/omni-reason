"""Task_289 exact-boundary, rendering, selection, and resume tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import (  # noqa: E402
    EXPECTED_FILES,
    compute_sample_fingerprint,
    validate_metadata,
    video_metadata,
)
from scripts.intake_source import decoded_frame_count  # noqa: E402
from src.pipeline.annotations import (  # noqa: E402
    assembly_crop_bounds,
    build_state_runs,
    clip_fine_segments,
    load_coarse_assembly_labels,
    map_mistake_segments,
    minimum_ego_view,
    normalize_error_type,
)
from src.pipeline.config import (  # noqa: E402
    BAR_MISTAKE_RGB,
    EXPECTED_SEMANTIC_CANDIDATES,
    OUTPUT_NUM_FRAMES,
    OUTPUT_VIDEO_FPS,
    PIPELINE_VERSION,
    PROMPT,
    SEMANTIC_BOUNDARY_CONTEXT_FRAMES,
    SEMANTIC_CORE_MAX_FRAMES,
    SEMANTIC_CORE_MIN_FRAMES,
    SEMANTIC_CORE_TARGET_FRAMES,
    SEMANTIC_NEUTRAL_MIN_FRAMES,
    SOURCE_FRAME_STEP,
    SOURCE_WINDOW_FRAMES,
    TARGET_CRF,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.manifest import (  # noqa: E402
    load_gate_b_selection,
    load_manifest,
    select_candidates,
    semantic_window_config,
)
from src.pipeline.render import (  # noqa: E402
    bar_geometry,
    extract_sampled_window,
    render_frame,
)
from src.pipeline.s3io import require_owner_tag, upload_sample  # noqa: E402
from src.pipeline.semantic import (  # noqa: E402
    FixedSemanticWindowConfig,
    SemanticWindowConfig,
    build_semantic_state_runs,
    plan_fixed_semantic_windows,
    plan_semantic_windows,
    sample_state_runs,
    sampled_annotation_segments,
    slice_state_runs,
    summarize_window_plan,
)


class AnnotationSemanticsTest(unittest.TestCase):
    def test_complete_assembly_crop_uses_coarse_and_mistake_union(self) -> None:
        coarse = [
            {"start_frame_30": 10, "end_frame_30_exclusive": 20},
            {"start_frame_30": 20, "end_frame_30_exclusive": 35},
        ]
        mistake = [
            {"start_frame_30": 8, "end_frame_30_exclusive": 15},
            {"start_frame_30": 12, "end_frame_30_exclusive": 30},
        ]
        self.assertEqual(assembly_crop_bounds(coarse, mistake), (8, 35))

    def test_coarse_assembly_parser_retains_demonstration_interval(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task289-coarse-") as temporary_name:
            path = Path(temporary_name) / "assembly_sequence.txt"
            path.write_text(
                "000000010\t000000020\tattach wheel\t\n"
                "000000020\t000000035\tdemonstrate functionality\t\n",
                encoding="utf-8",
            )
            rows = load_coarse_assembly_labels(path)
        self.assertEqual(
            [
                (row["start_frame_30"], row["end_frame_30_exclusive"], row["action_label"])
                for row in rows
            ],
            [(10, 20, "attach wheel"), (20, 35, "demonstrate functionality")],
        )

    def test_fine_inclusive_and_mistake_exclusive_map_differently(self) -> None:
        fine = clip_fine_segments(
            [
                {
                    "annotation_id": 1,
                    "start_frame_30": 10,
                    "end_frame_30_inclusive": 11,
                    "action_id": 2,
                    "verb_id": 3,
                    "noun_id": 4,
                    "action_label": "pick up wheel",
                    "verb_label": "pick up",
                    "noun_label": "wheel",
                    "toy_id": "toy",
                    "toy_name": "toy",
                    "is_shared": False,
                    "is_rgb": True,
                }
            ],
            10,
            14,
        )
        mistake = map_mistake_segments(
            [
                {
                    "source_row": 1,
                    "start_frame_30": 10,
                    "end_frame_30_exclusive": 11,
                    "verb": "attach",
                    "this_object": "wheel",
                    "that_object": "chassis",
                    "label": "mistake",
                    "remark_raw": "wrong position",
                    "error_type": "wrong position",
                }
            ],
            10,
            14,
        )
        self.assertEqual(
            (fine[0]["output_start_frame_60"], fine[0]["output_end_frame_60_exclusive"]),
            (0, 4),
        )
        self.assertEqual(
            (
                mistake[0]["output_start_frame_60"],
                mistake[0]["output_end_frame_60_exclusive"],
            ),
            (0, 2),
        )
        runs = build_state_runs(fine, mistake, total_frames=8)
        self.assertEqual(
            [(run["start_frame"], run["end_frame_exclusive"], run["status"]) for run in runs],
            [(0, 2, "mistake"), (2, 4, "ok"), (4, 8, "none")],
        )

    def test_overlapping_fine_labels_are_all_retained(self) -> None:
        fine = [
            {
                "annotation_id": 2,
                "action_label": "pick up screwdriver",
                "output_start_frame_60": 0,
                "output_end_frame_60_exclusive": 6,
            },
            {
                "annotation_id": 3,
                "action_label": "hold chassis",
                "output_start_frame_60": 2,
                "output_end_frame_60_exclusive": 8,
            },
        ]
        mistake = [
            {
                "source_row": 4,
                "label": "mistake",
                "error_type": "wrong order",
                "output_start_frame_60": 4,
                "output_end_frame_60_exclusive": 5,
            }
        ]
        runs = build_state_runs(fine, mistake, total_frames=8)
        overlap = next(run for run in runs if run["start_frame"] == 2)
        self.assertEqual(
            overlap["action_labels"], ["pick up screwdriver", "hold chassis"]
        )
        mistake_run = next(run for run in runs if run["status"] == "mistake")
        self.assertEqual(mistake_run["error_types"], ["wrong order"])

    def test_source_spelling_variants_normalize(self) -> None:
        self.assertEqual(normalize_error_type("worng order"), "wrong order")
        self.assertEqual(
            normalize_error_type("shouln't have happened"), "shouldn't have happened"
        )
        self.assertEqual(
            normalize_error_type("previous one was mistake"), "previous one is mistake"
        )
        with self.assertRaises(ValueError):
            normalize_error_type("new unseen type")

    def test_minimum_available_ego_view_is_by_official_index(self) -> None:
        selected = minimum_ego_view(
            {"HMC_84355350_mono10bit.mp4", "HMC_84347414_mono10bit.mp4"}
        )
        self.assertEqual(selected, (2, "HMC_84347414_mono10bit.mp4"))


class RenderTest(unittest.TestCase):
    def test_formal_target_encoding_profile_is_frozen(self) -> None:
        self.assertEqual(PIPELINE_VERSION, "2.0.0")
        self.assertEqual(TARGET_CRF, 4)
        self.assertEqual(OUTPUT_NUM_FRAMES, 81)
        self.assertEqual(OUTPUT_VIDEO_FPS, 10)
        self.assertEqual(SOURCE_FRAME_STEP, 6)
        self.assertEqual(SOURCE_WINDOW_FRAMES, 486)

    def test_render_changes_only_bar_mask_before_encoding(self) -> None:
        frame = np.random.default_rng(123).integers(0, 256, (480, 636, 3), dtype=np.uint8)
        state = {
            "action_labels": ["pick up screwdriver", "hold chassis"],
            "status": "mistake",
            "error_types": ["previous one is mistake"],
        }
        target, geometry = render_frame(frame, state)
        self.assertEqual(geometry["y"], 0)
        self.assertFalse(
            np.array_equal(target[: geometry["height"]], frame[: geometry["height"]])
        )
        self.assertTrue(
            np.array_equal(target[geometry["height"] :], frame[geometry["height"] :])
        )
        self.assertEqual(
            tuple(target[14, geometry["status_x"] + 14]),
            tuple(reversed(BAR_MISTAKE_RGB)),
        )
        self.assertEqual(geometry, bar_geometry(636, 480))

    def test_standard_font_handles_long_overlap_without_truncation(self) -> None:
        frame = np.zeros((480, 636, 3), dtype=np.uint8)
        ok, _ = render_frame(
            frame,
            {
                "action_labels": [
                    "screw first wheel with screwdriver",
                    "put down partial toy",
                    "pick up second wheel",
                    "position second wheel",
                    "rotate partial toy",
                ],
                "status": "ok",
                "error_types": [],
            },
        )
        none, _ = render_frame(
            frame, {"action_labels": [], "status": "none", "error_types": []}
        )
        self.assertFalse(np.array_equal(ok, none))


class SemanticWindowPlannerTest(unittest.TestCase):
    @staticmethod
    def config() -> SemanticWindowConfig:
        return SemanticWindowConfig(
            target_frames=360,
            min_frames=180,
            max_frames=600,
            neutral_min_frames=30,
            boundary_context_frames=30,
        )

    def test_prefers_stable_neutral_midpoint(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 180,
                "action_labels": ["pick up wheel"],
                "status": "ok",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 180,
                "end_frame_exclusive": 240,
                "action_labels": [],
                "status": "none",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 240,
                "end_frame_exclusive": 720,
                "action_labels": ["attach wheel"],
                "status": "mistake",
                "error_types": ["wrong position"],
                "active_source_labels": ["mistake"],
            },
        ]
        windows = plan_semantic_windows(runs, total_frames=720, config=self.config())
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["base_end_frame_exclusive"], 210)
        self.assertEqual(windows[0]["right_boundary_reason"], "stable-neutral-midpoint")
        self.assertEqual(windows[1]["source_start_frame"], 210)
        self.assertTrue(windows[1]["facts"]["contains_mistake"])

    def test_hidden_source_provenance_does_not_change_canonical_builder(self) -> None:
        fine: list[dict] = []
        mistake = [
            {
                "source_row": 7,
                "label": "correction",
                "error_type": "",
                "output_start_frame_60": 0,
                "output_end_frame_60_exclusive": 60,
            }
        ]
        canonical = build_state_runs(fine, mistake, total_frames=60)
        semantic = build_semantic_state_runs(fine, mistake, total_frames=60)
        self.assertNotIn("active_source_labels", canonical[0])
        self.assertEqual(semantic[0]["active_source_rows"], [7])
        self.assertEqual(semantic[0]["active_source_labels"], ["correction"])

    def test_short_gray_is_not_a_safe_cut_and_fallback_overlaps_context(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 200,
                "action_labels": ["pick up wheel"],
                "status": "ok",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 200,
                "end_frame_exclusive": 220,
                "action_labels": [],
                "status": "none",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 220,
                "end_frame_exclusive": 800,
                "action_labels": ["attach wheel"],
                "status": "mistake",
                "error_types": ["wrong order"],
                "active_source_labels": ["mistake"],
            },
        ]
        windows = plan_semantic_windows(runs, total_frames=800, config=self.config())
        self.assertEqual(windows[0]["base_end_frame_exclusive"], 220)
        self.assertEqual(windows[0]["right_boundary_reason"], "state-boundary-fallback")
        self.assertEqual(windows[0]["source_end_frame_exclusive"], 250)
        self.assertEqual(windows[1]["source_start_frame"], 190)
        self.assertEqual(windows[0]["right_context_overlap_frames"], 30)
        self.assertEqual(windows[1]["left_context_overlap_frames"], 30)

    def test_correction_gray_is_not_a_safe_neutral_cut(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 180,
                "action_labels": ["attach wheel"],
                "status": "ok",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 180,
                "end_frame_exclusive": 300,
                "action_labels": [],
                "status": "none",
                "error_types": [],
                "active_source_labels": ["correction"],
            },
            {
                "start_frame": 300,
                "end_frame_exclusive": 900,
                "action_labels": ["reattach wheel"],
                "status": "ok",
                "error_types": [],
                "active_source_labels": ["correction"],
            },
        ]
        windows = plan_semantic_windows(runs, total_frames=900, config=self.config())
        self.assertEqual(windows[0]["right_boundary_reason"], "state-boundary-fallback")

    def test_slice_rebases_complete_state_coverage(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 50,
                "action_labels": [],
                "status": "none",
                "error_types": [],
            },
            {
                "start_frame": 50,
                "end_frame_exclusive": 100,
                "action_labels": ["attach wheel"],
                "status": "ok",
                "error_types": [],
            },
        ]
        sliced = slice_state_runs(runs, 30, 80)
        self.assertEqual(
            [(run["start_frame"], run["end_frame_exclusive"]) for run in sliced],
            [(0, 20), (20, 50)],
        )
        summary = summarize_window_plan(
            [
                {
                    "num_frames": 50,
                    "right_boundary_reason": "process-end",
                    "facts": {"contains_mistake": False},
                    "requires_confirmation": False,
                }
            ],
            10.0,
        )
        self.assertEqual(summary["duration_seconds"]["median"], 5.0)

    def test_preview_facts_preserve_hidden_correction_gray_evidence(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 240,
                "action_labels": [],
                "status": "none",
                "error_types": [],
                "active_source_rows": [9],
                "active_source_labels": ["correction"],
            },
            {
                "start_frame": 240,
                "end_frame_exclusive": 720,
                "action_labels": ["reattach wheel"],
                "status": "ok",
                "error_types": [],
                "active_source_rows": [9],
                "active_source_labels": ["correction"],
            },
        ]
        windows = plan_semantic_windows(runs, total_frames=720, config=self.config())
        self.assertEqual(windows[0]["right_boundary_reason"], "state-boundary-fallback")
        self.assertEqual(windows[0]["facts"]["correction_gray_frames"], 240)
        self.assertEqual(
            windows[0]["state_runs"][0]["active_source_labels"], ["correction"]
        )


class CanonicalFixedWindowTest(unittest.TestCase):
    @staticmethod
    def config() -> FixedSemanticWindowConfig:
        return FixedSemanticWindowConfig(
            core_target_frames=SEMANTIC_CORE_TARGET_FRAMES,
            core_min_frames=SEMANTIC_CORE_MIN_FRAMES,
            core_max_frames=SEMANTIC_CORE_MAX_FRAMES,
            neutral_min_frames=SEMANTIC_NEUTRAL_MIN_FRAMES,
            boundary_context_frames=SEMANTIC_BOUNDARY_CONTEXT_FRAMES,
            source_window_frames=SOURCE_WINDOW_FRAMES,
            source_frame_step=SOURCE_FRAME_STEP,
            output_frames=OUTPUT_NUM_FRAMES,
        )

    def test_fixed_windows_keep_exact_budget_and_internal_context(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 300,
                "action_labels": ["pick up wheel"],
                "status": "ok",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 300,
                "end_frame_exclusive": 360,
                "action_labels": [],
                "status": "none",
                "error_types": [],
                "active_source_labels": ["correct"],
            },
            {
                "start_frame": 360,
                "end_frame_exclusive": 900,
                "action_labels": ["attach wheel"],
                "status": "mistake",
                "error_types": ["wrong order"],
                "active_source_labels": ["mistake"],
            },
        ]
        windows = plan_fixed_semantic_windows(
            runs, total_frames=900, config=self.config()
        )
        self.assertGreater(len(windows), 1)
        self.assertTrue(
            all(window["source_num_frames"] == 486 for window in windows)
        )
        self.assertTrue(
            all(window["output_num_frames"] == 81 for window in windows)
        )
        for window in windows:
            if window["base_start_frame"] > 0:
                self.assertGreaterEqual(window["left_context_frames"], 30)
            if window["base_end_frame_exclusive"] < 900:
                self.assertGreaterEqual(window["right_context_frames"], 30)
            self.assertEqual(window["state_runs"][0]["start_frame"], 0)
            self.assertEqual(
                window["state_runs"][-1]["end_frame_exclusive"], 81
            )

    def test_sampled_states_use_exact_retained_source_frames(self) -> None:
        runs = [
            {
                "start_frame": 0,
                "end_frame_exclusive": 5,
                "action_labels": ["pick up wheel"],
                "status": "ok",
                "error_types": [],
            },
            {
                "start_frame": 5,
                "end_frame_exclusive": 12,
                "action_labels": ["attach wheel"],
                "status": "mistake",
                "error_types": ["wrong position"],
            },
        ]
        sampled = sample_state_runs(
            runs,
            source_start_frame=0,
            source_frame_step=6,
            output_frames=2,
        )
        self.assertEqual(
            [(run["start_frame"], run["status"]) for run in sampled],
            [(0, "ok"), (1, "mistake")],
        )

    def test_subsampled_annotation_binding_is_explicit(self) -> None:
        segments = [
            {
                "segment_index": 1,
                "output_start_frame_60": 1,
                "output_end_frame_60_exclusive": 5,
            },
            {
                "segment_index": 2,
                "output_start_frame_60": 6,
                "output_end_frame_60_exclusive": 12,
            },
        ]
        sampled = sampled_annotation_segments(
            segments,
            source_start_frame=0,
            source_end_frame_exclusive=12,
            source_frame_step=6,
            output_frames=2,
        )
        self.assertEqual(sampled[0]["sampled_output_frame_count"], 0)
        self.assertIsNone(sampled[0]["sampled_output_start_frame"])
        self.assertEqual(
            (
                sampled[1]["sampled_output_start_frame"],
                sampled[1]["sampled_output_end_frame_exclusive"],
            ),
            (1, 2),
        )


class ManifestSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            {"source_id": source_id, "index": index}
            for index, source_id in enumerate(
                ("sequence-a::v3", "sequence-a::e1", "sequence-b::v3", "sequence-b::e2")
            )
        ]
        self.payload = {"candidates": self.candidates}

    def test_first_n_and_named_selection_preserve_canonical_order(self) -> None:
        self.assertEqual(select_candidates(self.payload, num_samples=2), self.candidates[:2])
        selected = select_candidates(
            self.payload, source_ids=["sequence-b::e2", "sequence-a::v3"]
        )
        self.assertEqual([item["index"] for item in selected], [0, 3])

    def test_selection_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            select_candidates(self.payload, num_samples=1, source_ids=["sequence-a::e1"])
        with self.assertRaises(ValueError):
            select_candidates(self.payload, num_samples=0)
        with self.assertRaises(ValueError):
            select_candidates(self.payload, source_ids=["missing"])


class FrozenManifestTest(unittest.TestCase):
    def test_v3_uses_complete_assembly_v2_raw_namespace(self) -> None:
        payload = load_manifest(ROOT / "manifests" / "selected_manifest_v3.json")
        self.assertTrue(
            all(
                "/assembly_clips_v2/" in candidate["raw_clip_uri"]
                for candidate in payload["candidates"]
            )
        )
        self.assertTrue(
            all(
                process["crop"]["boundary_policy"]
                == "official-coarse-and-mistake-union-v1"
                for process in payload["processes"]
            )
        )
        first = payload["processes"][0]
        self.assertEqual(first["crop"]["source_end_frame_30_exclusive"], 6959)
        self.assertEqual(first["expected_num_frames"], 8252)
        self.assertEqual(len(first["fine_segments"]), 97)
        self.assertEqual(
            first["coarse_segments"][-1]["action_label"], "demonstrate functionality"
        )
        self.assertEqual(len(payload["source_candidates"]), 630)
        self.assertEqual(len(payload["candidates"]), EXPECTED_SEMANTIC_CANDIDATES)
        self.assertEqual(
            payload["semantic_candidate_inventory_sha256"],
            "9eec9e80e1b39ee0f7695ae3194265bb1898ac6b3509d0d9bc1672d68b441156",
        )
        self.assertEqual(
            payload["source_manifest_sha256"],
            "34bcca57b7c8d6ae1111e88fc0d17b7b4c48b0e1b4ea88bc66f2549fcc6491fa",
        )
        self.assertEqual(
            [candidate["view"]["type"] for candidate in payload["candidates"][:4]],
            ["static", "egocentric", "static", "egocentric"],
        )
        self.assertEqual(
            [
                candidate["window"]["window_index"]
                for candidate in payload["candidates"][:4]
            ],
            [0, 0, 1, 1],
        )
        self.assertEqual(
            semantic_window_config().to_dict(),
            {
                "core_target_frames": 360,
                "core_min_frames": 180,
                "core_max_frames": 426,
                "neutral_min_frames": 30,
                "boundary_context_frames": 30,
                "source_window_frames": 486,
                "source_frame_step": 6,
                "output_frames": 81,
            },
        )

    def test_every_mistake_interval_is_retained_by_the_sampled_population(self) -> None:
        payload = load_manifest(ROOT / "manifests" / "selected_manifest_v3.json")
        for process_index, process in enumerate(payload["processes"]):
            sampled_frames = {
                frame
                for window in payload["process_windows"][process_index]
                for frame in range(
                    int(window["source_start_frame"]),
                    int(window["source_end_frame_exclusive"]),
                    int(window["source_frame_step"]),
                )
            }
            for segment in process["mistake_segments"]:
                if segment["label"] != "mistake":
                    continue
                self.assertTrue(
                    any(
                        int(segment["output_start_frame_60"])
                        <= frame
                        < int(segment["output_end_frame_60_exclusive"])
                        for frame in sampled_frames
                    )
                )

    def test_gate_b_v3_selection_binds_exact_semantic_inventory(self) -> None:
        payload = load_manifest(ROOT / "manifests" / "selected_manifest_v3.json")
        selected = load_gate_b_selection(
            ROOT / "manifests" / "gate_b_validation_selection_v3.json",
            payload,
        )
        self.assertEqual(
            [candidate["index"] for candidate in selected],
            [1, 49, 4825, 4841, 5127, 5409, 9494, 9495],
        )
        self.assertEqual(len({candidate["parent_source_id"] for candidate in selected}), 6)


class MetadataTest(unittest.TestCase):
    def test_metadata_12_fingerprint_and_prompt_contract(self) -> None:
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "Assembly101",
                "split": "train",
                "sample_id": "sequence::v3",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/task/clip.mp4",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": 1920,
                    "height": 1080,
                    "fps": 10.0,
                    "num_frames": 81,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": 1920,
                    "height": 1080,
                    "fps": 10.0,
                    "num_frames": 81,
                },
            },
            "pipeline": {"name": "task289", "version": "1.0.0", "commit": "a" * 40},
            "optional": {"fact": "stable"},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit="a" * 40)
        self.assertIn("MISTAKE in red", PROMPT)
        metadata["optional"]["fact"] = "changed"
        with self.assertRaises(ValueError):
            validate_metadata(metadata)


class S3OwnerTagTest(unittest.TestCase):
    class FakeS3:
        def __init__(self) -> None:
            self.objects: dict[str, dict] = {}

        def get_paginator(self, name: str):
            if name != "list_objects_v2":
                raise AssertionError(name)
            client = self

            class Paginator:
                def paginate(self, *, Bucket: str, Prefix: str):
                    del Bucket
                    return [
                        {
                            "Contents": [
                                {"Key": key}
                                for key in sorted(client.objects)
                                if key.startswith(Prefix)
                            ]
                        }
                    ]

            return Paginator()

        def upload_file(
            self, filename: str, bucket: str, key: str, *, ExtraArgs: dict
        ) -> None:
            del bucket
            self.objects[key] = {
                "payload": Path(filename).read_bytes(),
                "metadata": dict(ExtraArgs["Metadata"]),
                "tagging": str(ExtraArgs["Tagging"]),
            }

        def head_object(self, *, Bucket: str, Key: str) -> dict:
            del Bucket
            item = self.objects[Key]
            return {
                "ContentLength": len(item["payload"]),
                "Metadata": item["metadata"],
                "VersionId": "version-1",
                "ETag": '"etag"',
            }

        def get_object_tagging(
            self, *, Bucket: str, Key: str, VersionId: str | None = None
        ) -> dict:
            del Bucket, VersionId
            tagging = self.objects[Key]["tagging"]
            return {
                "TagSet": [
                    {"Key": key, "Value": value}
                    for key, value in (part.split("=", 1) for part in tagging.split("&"))
                ]
            }

    def test_every_uploaded_payload_is_created_with_owner_tag(self) -> None:
        fake = self.FakeS3()
        with tempfile.TemporaryDirectory(prefix="task289-s3-tag-test-") as temporary:
            sample = Path(temporary) / "sample"
            sample.mkdir()
            for name in EXPECTED_FILES:
                (sample / name).write_bytes(name.encode("utf-8"))
            inventory = upload_sample(fake, sample, "s3://bucket/run/")
        self.assertEqual(set(inventory["objects"]), EXPECTED_FILES)
        self.assertTrue(
            all(
                item["owner_tag"] == "task-owner"
                for item in inventory["objects"].values()
            )
        )
        for key in fake.objects:
            require_owner_tag(fake, "bucket", key, version_id="version-1")


class SyntheticMediaTest(unittest.TestCase):
    def test_opencv_can_roundtrip_manifest_frame_count(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task289-test-") as temporary_name:
            path = Path(temporary_name) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (160, 120)
            )
            for index in range(12):
                writer.write(np.full((120, 160, 3), index * 10, dtype=np.uint8))
            writer.release()
            capture = cv2.VideoCapture(str(path))
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 12)
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 60.0, places=2)
            capture.release()
            self.assertEqual(decoded_frame_count(path), 12)

    def test_sampled_window_is_exactly_81_frames_at_10_fps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task289-window-") as temporary_name:
            root = Path(temporary_name)
            source = root / "source.mp4"
            output = root / "input_video.mp4"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (160, 120)
            )
            for index in range(600):
                writer.write(
                    np.full((120, 160, 3), index % 251, dtype=np.uint8)
                )
            writer.release()
            observed = extract_sampled_window(
                source, output, source_start_frame=60
            )
            self.assertEqual(int(observed["num_frames"]), 81)
            self.assertAlmostEqual(float(observed["fps"]), 10.0, places=2)
            self.assertEqual(video_metadata(output)["num_frames"], 81)


if __name__ == "__main__":
    unittest.main()
