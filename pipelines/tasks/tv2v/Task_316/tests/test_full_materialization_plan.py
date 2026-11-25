"""Tests for deterministic planning of the Task 316 full-source materialization."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "plan_full_materialization.py"
SPEC = importlib.util.spec_from_file_location("plan_full_materialization", SCRIPT_PATH)
PLANNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLANNER)


def structural_record(member, object_name="cup"):
    return {
        "common_bimanual_frame_count": 10,
        "common_first_frame": 0,
        "common_hand_object_frame_count": 5,
        "common_last_frame": 9,
        "exclusion_reasons": [],
        "hand_left_frame_count": 10,
        "hand_right_frame_count": 10,
        "logical_rgb_mapping_only": True,
        "member": member,
        "mesh_path": f"scene/{object_name}/{object_name}.obj",
        "metadata_match_mode": "exact",
        "object": object_name,
        "pose_finite": True,
        "pose_first_frame": 0,
        "pose_frame_count": 5,
        "pose_gap_count": 4,
        "pose_last_frame": 8,
        "rgb_camera_count": 2,
        "rgb_camera_names": [
            "brics-odroid-001_cam0",
            "brics-odroid-002_cam0",
        ],
        "rotation_lengths": [4],
        "scene": "scene",
        "session": "session",
        "sequence": 4,
        "structurally_intersecting": True,
    }


def candidate(camera, archive_index, suffix):
    stem = f"{camera}_{suffix}"
    return {
        "camera": camera,
        "member": f"session/{camera}/{stem}.mp4",
        "archive_index": archive_index,
        "size": 100 + archive_index,
        "mtime": 10,
        "sidecar_member": f"session/{camera}/{stem}.txt",
        "sidecar_archive_index": archive_index,
        "sidecar_size": 20 + archive_index,
        "sidecar_mtime": 11,
    }


def rgb_record(structural, candidates):
    return {
        **structural,
        "rgb_members": candidates,
        "rgb_member_count": len(candidates),
        "mapped_rgb_members_without_sidecar": [],
        "mapped_rgb_member_without_sidecar_count": 0,
        "rgb_structurally_intersecting": True,
    }


def summary(records):
    return {
        "schema": PLANNER.RGB_SCHEMA,
        "archive_count": PLANNER.ARCHIVE_COUNT,
        "archives": [
            {"archive_index": index, "url": f"https://example.test/{index}.tar.gz"}
            for index in range(PLANNER.ARCHIVE_COUNT)
        ],
        "archive_identity_digest": "a" * 64,
        "object_track_units_total": len(records),
        "unique_session_sequence_units_rgb_structurally_intersecting": 1,
        "records_digest": PLANNER.digest(records),
    }


class FullMaterializationPlanTest(unittest.TestCase):
    def setUp(self):
        first = candidate("brics-odroid-001_cam0", 3, "100")
        second = candidate("brics-odroid-002_cam0", 7, "101")
        self.structural = [
            structural_record("scene/cup/session_0004/pose/optimized_pose.json"),
            structural_record(
                "scene/spoon/session_0004/pose/optimized_pose.json", "spoon"
            ),
        ]
        self.rgb = [rgb_record(record, [first, second]) for record in self.structural]
        self.summary = summary(self.rgb)
        self.hand_files = set(PLANNER.hand_members_for("session", 4))

    def test_groups_tracks_and_selects_first_official_camera(self):
        plan, lists = PLANNER.build_plan(
            self.rgb, self.summary, self.structural, self.hand_files, {"test": True}
        )
        self.assertEqual(plan["source_unit_count"], 1)
        self.assertEqual(plan["eligible_object_track_units"], 2)
        unit = plan["source_units"][0]
        self.assertEqual(unit["selected_rgb"]["camera"], "brics-odroid-001_cam0")
        self.assertEqual(len(unit["object_tracks"]), 2)
        self.assertEqual(len(lists["rgb_archive_3.members.txt"]), 2)
        self.assertEqual(len(lists["rgb_archive_7.members.txt"]), 0)
        self.assertIn(
            "session/keypoints_3d/004/chosen_frames_left.json",
            lists["hand_poses.members.txt"],
        )
        self.assertEqual(len(lists["hand_poses.members.txt"]), 6)
        self.assertIn("independent-visual-gate", plan["hand_release_policy"])

    def test_rejects_rgb_change_to_structural_field(self):
        self.rgb[0]["mesh_path"] = "different.obj"
        self.summary["records_digest"] = PLANNER.digest(self.rgb)
        with self.assertRaisesRegex(ValueError, "changed structural field"):
            PLANNER.build_plan(
                self.rgb, self.summary, self.structural, self.hand_files, {}
            )

    def test_rejects_different_candidates_within_source_unit(self):
        self.rgb[1]["rgb_members"] = list(reversed(self.rgb[1]["rgb_members"]))
        self.summary["records_digest"] = PLANNER.digest(self.rgb)
        with self.assertRaisesRegex(ValueError, "candidates differ"):
            PLANNER.build_plan(
                self.rgb, self.summary, self.structural, self.hand_files, {}
            )

    def test_excludes_source_unit_missing_released_hand_member(self):
        missing = set(self.hand_files)
        missing.remove("session/params/004.json")
        plan, lists = PLANNER.build_plan(
            self.rgb, self.summary, self.structural, missing, {"test": True}
        )
        self.assertEqual(plan["source_unit_count"], 0)
        self.assertEqual(plan["hand_archive_excluded_source_unit_count"], 1)
        self.assertEqual(lists["hand_poses.members.txt"], [])

    def test_loads_exact_hashed_hand_census(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            members = root / "members.tsv"
            with members.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                writer.writerow(["name", "size", "type", "mtime"])
                for name in sorted(self.hand_files):
                    writer.writerow([name, 1, "file", 2])
            summary_path = root / "summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "schema": PLANNER.HAND_CENSUS_SCHEMA,
                        "label": "hand_poses",
                        "expected_bytes": 10,
                        "observed_bytes": 10,
                        "expected_sha256": "a" * 64,
                        "observed_sha256": "a" * 64,
                        "duplicate_file_count": 0,
                        "member_count": len(self.hand_files),
                        "file_count": len(self.hand_files),
                        "member_payload_bytes": len(self.hand_files),
                        "type_counts": {"file": len(self.hand_files)},
                    }
                ),
                encoding="utf-8",
            )
            loaded, receipts = PLANNER.load_hand_census(members, summary_path)
        self.assertEqual(loaded, self.hand_files)
        self.assertEqual(receipts["hand_census_summary"]["archive_sha256"], "a" * 64)

    def test_write_is_atomic_and_refuses_overwrite(self):
        plan, lists = PLANNER.build_plan(
            self.rgb, self.summary, self.structural, self.hand_files, {"test": True}
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "plan"
            PLANNER.write_plan(output, plan, lists)
            loaded = json.loads((output / "materialization_plan.json").read_text())
            self.assertEqual(loaded["plan_digest"], plan["plan_digest"])
            with self.assertRaises(FileExistsError):
                PLANNER.write_plan(output, plan, lists)


if __name__ == "__main__":
    unittest.main()
