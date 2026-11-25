from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))
sys.path.insert(0, str(TASK_ROOT / "scripts"))

from build_gate_b_selection import (  # noqa: E402
    MAX_FRAME_COUNT,
    MIN_FRAME_COUNT,
    REQUIRED_STRATA,
    TARGET_FRAME_COUNT,
    SelectionError,
    select_samples,
    strata_for,
)

from pipeline.config import canonical_sample_id  # noqa: E402
from pipeline.raw_contract import (  # noqa: E402
    STRICT_THRESHOLDS,
    RawContractError,
    validate_quality_record,
)
from pipeline.reference_contract import (  # noqa: E402
    ReferenceContractError,
    load_roster,
    resolve_embodiment,
    validate_reference_bundle,
)
from pipeline.selection import (  # noqa: E402
    SelectionContractError,
    validate_population_manifest,
)
from pipeline.validation import (  # noqa: E402
    ValidationError,
    digest_json,
    load_selection,
)
from pipeline.timeline import (  # noqa: E402
    TimelineError,
    build_media_timeline,
    build_timeline,
    load_test_split_dataset_map,
    partition_media_timeline,
    resolve_dataset,
    select_short_population,
)


def identity(path: Path) -> dict[str, object]:
    return {
        "path": path.name,
        "mime_type": {
            ".urdf": "application/xml",
            ".png": "image/png",
            ".obj": "model/obj",
            ".mtl": "text/plain",
            ".jpg": "image/jpeg",
            ".txt": "text/plain",
        }[path.suffix],
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class ContractTests(unittest.TestCase):
    def test_v2_gate_b_selection_enforces_near_81_frame_contract(self) -> None:
        path = TASK_ROOT / "eval" / "2026-08-29_gate-b-selection-v2.json"
        selection = load_selection(path)
        self.assertEqual(
            [item["frame_count"] for item in selection["samples"]],
            [81, 81, 91, 81, 81, 81, 81, 70],
        )

        invalid = copy.deepcopy(selection)
        invalid["samples"][0]["frame_count"] = MIN_FRAME_COUNT - 1
        invalid["selection_sha256"] = digest_json(
            {key: value for key, value in invalid.items() if key != "selection_sha256"}
        )
        with tempfile.TemporaryDirectory() as temporary:
            invalid_path = Path(temporary) / "selection.json"
            invalid_path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_selection(invalid_path)

    def test_gate_b_selection_covers_declared_strata_and_distinct_references(self) -> None:
        rows = []
        datasets = ("ARCTIC", "EgoDex", "HO-Cap", "HOI4D", "OakInk2")
        for index in range(30):
            dataset = datasets[index % len(datasets)]
            scope = (
                "hand-arm"
                if dataset in {"HO-Cap", "HOI4D"} and index % 2 == 0
                else "hand-only"
            )
            rows.append(
                {
                    "sample_id": f"raw_{index:03d}",
                    "source_dataset": dataset,
                    "source_path": f"{dataset}/{index:03d}.tar",
                    "replacement_scope": scope,
                    "embodiment_id": f"{scope}/reference-{index:03d}",
                    "first_source_tick": index * 10,
                    "last_source_tick": index * 10 + 9,
                    "frame_count": MIN_FRAME_COUNT + index % (
                        MAX_FRAME_COUNT - MIN_FRAME_COUNT + 1
                    ),
                    "shorter_than_one_second": bool(index % 2),
                }
            )
        selected = select_samples({"samples": rows})
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({item["embodiment_id"] for item in selected}), 8)
        self.assertTrue(
            all(
                MIN_FRAME_COUNT <= item["frame_count"] <= MAX_FRAME_COUNT
                for item in selected
            )
        )
        covered = {stratum for item in selected for stratum in strata_for(item)}
        self.assertTrue(set(REQUIRED_STRATA).issubset(covered))

    def test_gate_b_selection_rejects_clips_outside_near_81_frame_band(self) -> None:
        rows = [
            {
                "sample_id": "too-short",
                "source_dataset": "ARCTIC",
                "source_path": "ARCTIC/too-short.tar",
                "replacement_scope": "hand-only",
                "embodiment_id": "hand-only/reference",
                "first_source_tick": 0,
                "last_source_tick": TARGET_FRAME_COUNT - 2,
                "frame_count": MIN_FRAME_COUNT - 1,
                "shorter_than_one_second": False,
            }
        ]
        with self.assertRaises(SelectionError):
            select_samples({"samples": rows})

    def test_terminal_population_envelope_is_exactly_7574_plus_2426(self) -> None:
        references = [f"hand-only/reference-{index:02d}" for index in range(19)]
        samples = []
        for index in range(10_000):
            raw_sample_id = f"raw_{index:05d}"
            pool_prefix = (
                "raw/taxonomy/Task_320_urdf_conditioned_egocentric_"
                "human_to_robot_video_editing_data-pipeline/accepted/v3.1/core/"
                f"hand-only/{raw_sample_id}"
            )
            samples.append(
                {
                    "sample_id": raw_sample_id,
                    "pool_prefix": pool_prefix,
                    "embodiment_id": references[index % len(references)],
                    "shorter_than_one_second": index >= 7_574,
                    "uploads": [
                        {
                            "key": f"{pool_prefix}/{name}",
                            "status": "uploaded-verified",
                            "version_id": f"v-{index}-{name}",
                            "bytes": 1,
                            "sha256": "a" * 64,
                        }
                        for name in (
                            "input_video.mp4",
                            "target_video.mp4",
                            "prompt.txt",
                            "metadata.json",
                        )
                    ],
                }
            )
        manifest = {
            "schema_version": "task320-v32-reference-complete-final-raw-population/1",
            "task": "Task_320",
            "status": "REFERENCE_COMPLETE",
            "source_revision": "7371e5fbaff39a78f74df253af790f737657fedd",
            "quality_contract": "strict-local-quality-segmentation-v3.1",
            "reference_complete_embodiment_ids": references,
            "selected_sample_count": 10_000,
            "selected_long_count": 7_574,
            "selected_short_count": 2_426,
            "payload_object_count": 40_000,
            "samples": samples,
        }
        self.assertIs(validate_population_manifest(manifest), manifest)
        samples[0]["uploads"][0]["status"] = "already-present-verified"
        self.assertIs(validate_population_manifest(manifest), manifest)
        samples[0]["uploads"][0]["status"] = "existing-unverified"
        with self.assertRaises(SelectionContractError):
            validate_population_manifest(manifest)
        samples[0]["uploads"][0]["status"] = "uploaded-verified"
        manifest["selected_short_count"] = 2_425
        with self.assertRaises(SelectionContractError):
            validate_population_manifest(manifest)

    def test_roster_and_aliases(self) -> None:
        self.assertEqual(len(load_roster()["embodiments"]), 26)
        self.assertEqual(resolve_embodiment("hand-only", "ability xarm7")["id"], "hand-only/ability")
        self.assertEqual(resolve_embodiment("hand-arm", "ability xarm7")["id"], "hand-arm/xarm-ability")
        self.assertEqual(resolve_embodiment("hand-only", "revo2 rm65")["id"], "hand-only/revo2")
        self.assertEqual(resolve_embodiment("hand-arm", "revo2 rm65")["id"], "hand-arm/rm65-brainco")
        self.assertEqual(resolve_embodiment("hand-arm", "shadow")["id"], "hand-arm/ur5-shadow-hand")
        self.assertEqual(resolve_embodiment("hand-arm", "svh")["id"], "hand-arm/ur5-schunk-hand")

    def test_generic_test_target_resolves_from_immutable_source_path(self) -> None:
        self.assertEqual(
            resolve_embodiment(
                "hand-only",
                "target robot",
                source_path=(
                    "test/Hand/sequence_shards/dexhand021/"
                    "part4___play_reset_connect_four___483.tar"
                ),
            )["id"],
            "hand-only/dexhand021",
        )
        with self.assertRaises(ReferenceContractError):
            resolve_embodiment("hand-only", "target robot")

    def test_canonical_sample_id(self) -> None:
        self.assertEqual(
            canonical_sample_id(7),
            "Task_320_urdf_conditioned_egocentric_human_to_robot_video_editing_000000007",
        )
        with self.assertRaises(ValueError):
            canonical_sample_id(-1)

    def test_reference_bundle_requires_closed_urdf_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "robot.urdf").write_text(
                '<robot name="demo"><link name="palm"><visual><geometry>'
                '<mesh filename="palm.obj"/></geometry></visual></link></robot>',
                encoding="utf-8",
            )
            (root / "canonical_render.png").write_bytes(b"png")
            assets = sorted(
                [identity(root / "canonical_render.png"), identity(root / "robot.urdf")],
                key=lambda item: str(item["path"]),
            )
            (root / "embodiment.json").write_text(
                json.dumps(
                    {
                        "schema_version": "task320-embodiment-reference/1",
                        "embodiment_id": "hand-only/ability",
                        "replacement_scope": "hand-only",
                        "source": {
                            "repository": "https://example.invalid/robot",
                            "revision": "a" * 40,
                            "license": "Apache-2.0",
                        },
                        "assets": assets,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ReferenceContractError):
                validate_reference_bundle(root, "hand-only/ability")
            (root / "palm.obj").write_text("o palm\n", encoding="utf-8")
            assets = sorted(
                [
                    identity(root / "canonical_render.png"),
                    identity(root / "palm.obj"),
                    identity(root / "robot.urdf"),
                ],
                key=lambda item: str(item["path"]),
            )
            manifest = json.loads((root / "embodiment.json").read_text(encoding="utf-8"))
            manifest["assets"] = assets
            (root / "embodiment.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                validate_reference_bundle(root, "hand-only/ability")["embodiment_id"],
                "hand-only/ability",
            )

    def test_reference_bundle_requires_recursive_assets_and_declared_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "robot.urdf").write_text(
                '<robot name="demo"><link name="palm"><visual><geometry>'
                '<mesh filename="palm.obj"/></geometry></visual></link></robot>',
                encoding="utf-8",
            )
            (root / "palm.obj").write_text("mtllib palm.mtl\no palm\n", encoding="utf-8")
            (root / "palm.mtl").write_text("map_Kd skin.jpg\n", encoding="utf-8")
            (root / "canonical_render.png").write_bytes(b"png")
            (root / "LICENSE.txt").write_text("example license\n", encoding="utf-8")

            def write_manifest() -> None:
                assets = sorted(
                    [
                        identity(path)
                        for path in root.iterdir()
                        if path.is_file() and path.name != "embodiment.json"
                    ],
                    key=lambda item: str(item["path"]),
                )
                (root / "embodiment.json").write_text(
                    json.dumps(
                        {
                            "schema_version": "task320-embodiment-reference/1",
                            "embodiment_id": "hand-only/ability",
                            "replacement_scope": "hand-only",
                            "sources": [
                                {
                                    "role": "geometry-hand",
                                    "repository": "https://example.invalid/robot",
                                    "revision": "a" * 40,
                                    "license": "Apache-2.0",
                                    "license_path": "LICENSE.txt",
                                }
                            ],
                            "assets": assets,
                        }
                    ),
                    encoding="utf-8",
                )

            write_manifest()
            with self.assertRaises(ReferenceContractError):
                validate_reference_bundle(root, "hand-only/ability")
            (root / "skin.jpg").write_bytes(b"jpg")
            write_manifest()
            self.assertEqual(
                validate_reference_bundle(root, "hand-only/ability")["embodiment_id"],
                "hand-only/ability",
            )
            (root / "LICENSE.txt").unlink()
            write_manifest()
            with self.assertRaises(ReferenceContractError):
                validate_reference_bundle(root, "hand-only/ability")

    def test_raw_v3_clip_must_follow_verified_source_clock(self) -> None:
        probe = {
            "width": 640,
            "height": 480,
            "fps": 15.0,
            "frame_count": 45,
            "duration_seconds": 3.0,
            "bytes": 10,
            "sha256": "b" * 64,
        }
        record = {
            "schema_version": "task320-raw-clip-v31-1.0",
            "task": "Task_320",
            "sample_id": "hand_only_demo",
            "source_revision": "7371e5fbaff39a78f74df253af790f737657fedd",
            "source_path": "demo.tar",
            "source_sha256": "a" * 64,
            "source_mirror_key": "raw/demo.tar",
            "source_mirror_version_id": "version",
            "replacement_scope": "hand-only",
            "source_dataset": "HOI4D",
            "target_name": "ability",
            "input_video": probe,
            "target_video": dict(probe),
            "timeline": {
                "sample_id": "hand_only_demo",
                "segment_index": 0,
                "frame_count": 45,
                "fps": 15,
                "duration_seconds": 3.0,
                "shorter_than_one_second": False,
                "first_source_tick": 0,
                "last_source_tick": 44,
                "source_tick_hz": 15,
                "fps_provenance": "HOI4D RGB frames at 15 FPS",
                "source_ticks": list(range(45)),
                "role_frame_ids": [
                    {
                        "originals": f"{value:06d}",
                        "pseudo_gt": f"{value:06d}",
                    }
                    for value in range(45)
                ],
                "gap_compression_used": False,
                "looping_used": False,
                "duplicate_padding_used": False,
                "interpolation_used": False,
            },
            "quality": {
                "frame_count": 45,
                "human_mask_nonempty_count": 45,
                "robot_mask_nonempty_count": 45,
                "worst_removal_pct": 99.0,
                "worst_preserved_skin_boundary_pct": 1.0,
                "worst_human_changed_pct": 98.0,
                "worst_unchanged_uncovered_human_pct": 1.0,
                "border_fail_count": 0,
                **{field: value for field, value in STRICT_THRESHOLDS.items()},
                "thresholds": STRICT_THRESHOLDS,
            },
            "quality_contract": {
                "name": "strict-local-quality-segmentation-v3.1",
                "local_cutting": True,
                "whole_source_rejection": False,
                "strict_residual_human_gate": True,
                "hand_only_and_hand_arm_scopes_distinct": True,
                "strict_velocity_acceleration_jerk_limits": True,
                "strict_robot_mask_center_area_contour_limits": True,
                "worst_transition_rejection": True,
                "pixel_interpolation": False,
                "qpos_smoothing": False,
            },
            "population_status": "always-selected-long",
        }
        self.assertIs(validate_quality_record(record), record)
        record["timeline"]["source_ticks"][10] = 99
        with self.assertRaises(RawContractError):
            validate_quality_record(record)

    def test_v3_media_partition_and_short_quota(self) -> None:
        ids = [f"{value:06d}" for value in range(301)]
        timeline = build_media_timeline(
            "ARCTIC", {"originals": ids, "pseudo_gt": ids}
        )
        segments = partition_media_timeline(timeline)
        self.assertEqual([len(segment) for segment in segments], [151, 150])
        selected = select_short_population(
            [f"long-{value}" for value in range(12)],
            [f"short-{value}" for value in range(20)],
        )
        self.assertEqual(len(selected), 4)

    def test_egodex_role_mapping_preserves_30hz_source_ticks_at_15fps(self) -> None:
        timeline = build_timeline(
            "EgoDex",
            {
                "originals": ["000026", "000028", "000030", "000034"],
                "pseudo_gt": ["000013", "000014", "000015", "000017"],
                "hand_masks": ["000013", "000014", "000015", "000017"],
                "robot_masks": ["000013", "000014", "000015", "000017"],
            },
            qpos_row_count=20,
        )
        self.assertEqual(timeline.policy.source_tick_hz, 30)
        self.assertEqual(timeline.policy.output_fps, 15)
        self.assertEqual([frame.source_tick for frame in timeline.frames], [26, 28, 30, 34])
        self.assertEqual([frame.qpos_row for frame in timeline.frames], [13, 14, 15, 17])
        self.assertEqual(
            [frame.role_frame_ids["originals"] for frame in timeline.frames],
            ["000026", "000028", "000030", "000034"],
        )
        self.assertEqual(timeline.transition_contiguous, (False, True, True, False))

    def test_oakink2_uses_mocap_clock_without_compressing_gaps(self) -> None:
        ids = [f"{value:06d}" for value in (728, 732, 735, 740, 1196, 1280)]
        timeline = build_timeline(
            "OakInk2",
            {role: ids for role in ("originals", "pseudo_gt", "hand_masks", "robot_masks")},
            qpos_row_count=len(ids),
            qpos_frame_ids=[728, 732, 735, 740, 1196, 1280],
        )
        self.assertEqual(timeline.policy.source_tick_hz, 120)
        self.assertEqual(timeline.policy.output_fps, 30)
        self.assertEqual(
            timeline.transition_contiguous,
            (False, True, True, True, False, False),
        )

    def test_hocap_requires_consecutive_exported_frames(self) -> None:
        ids = ["000000", "000001", "000003"]
        timeline = build_timeline(
            "hocap",
            {role: ids for role in ("originals", "pseudo_gt", "hand_masks", "robot_masks")},
            qpos_row_count=3,
            qpos_frame_ids=[0, 1, 3],
        )
        self.assertEqual(timeline.policy.output_fps, 30)
        self.assertEqual(timeline.transition_contiguous, (False, True, False))

    def test_null_inventory_source_resolves_through_fixed_test_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "split_manifest.csv"
            manifest.write_text(
                "source_dataset,embodiment,original_path,test_path\n"
                "egodex,ability,train/a.tar,test/Hand/a.tar\n",
                encoding="utf-8",
            )
            mapping = load_test_split_dataset_map(manifest)
            self.assertEqual(resolve_dataset(None, "test/Hand/a.tar", mapping), "EgoDex")
            with self.assertRaises(TimelineError):
                resolve_dataset(None, "test/Hand/missing.tar", mapping)


if __name__ == "__main__":
    unittest.main()
