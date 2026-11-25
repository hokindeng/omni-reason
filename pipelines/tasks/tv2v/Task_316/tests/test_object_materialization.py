"""Tests for exact object ZIP planning and selective extraction."""

import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    path = TASK_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLANNER = load_script("plan_object_materialization")
EXTRACTOR = load_script("extract_selected_zip")


def write_zip(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def spec(key, path):
    return {
        "key": key,
        "filename": path.name,
        "url": f"https://example.test/{path.name}",
        "bytes": path.stat().st_size,
        "sha256": PLANNER.file_sha256(path),
    }


def full_plan():
    value = {
        "schema": "task316-gigahands-full-materialization-plan/2",
        "source_unit_count": 1,
        "source_units": [
            {
                "unit_id": "session/000",
                "object_tracks": [
                    {
                        "member": "scene/object/session_0000/pose/optimized_pose.json",
                        "mesh_path": "scene/object/object.obj",
                        "object": "object",
                    }
                ],
            }
        ],
    }
    value["plan_digest"] = PLANNER.digest(value)
    return value


class ObjectMaterializationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.pose = self.root / "pose.zip"
        self.mesh = self.root / "mesh.zip"
        write_zip(
            self.pose,
            {
                "scene/object/session_0000/pose/optimized_pose.json": b"{}",
                "scene/unused/session_0001/pose/optimized_pose.json": b"{}",
            },
        )
        write_zip(
            self.mesh,
            {
                "publish/scene/object/object.obj": b"v 0 0 0\n",
                "publish/scene/unused/unused.obj": b"v 1 1 1\n",
            },
        )
        self.specs = (spec("pose_archive_0", self.pose), spec("mesh_archive", self.mesh))

    def tearDown(self):
        self.temporary.cleanup()

    def test_plans_and_extracts_only_exact_selected_members(self):
        plan, lists = PLANNER.build_plan(
            full_plan(),
            {"pose_archive_0": self.pose, "mesh_archive": self.mesh},
            self.specs,
        )
        self.assertEqual(plan["object_track_binding_count"], 1)
        self.assertEqual(plan["unique_mesh_member_count"], 1)
        for name, members in lists.items():
            (self.root / name).write_text("".join(f"{member}\n" for member in members))
        plan_path = self.root / "object_plan.json"
        plan_path.write_text(json.dumps(plan))
        loaded = EXTRACTOR.load_plan(plan_path)
        loaded["plan_path"] = str(plan_path)
        receipt = EXTRACTOR.extract(loaded, "mesh_archive", self.root / "selected")
        self.assertEqual(receipt["selected_member_count"], 1)
        self.assertTrue(
            (self.root / "selected/publish/scene/object/object.obj").is_file()
        )
        self.assertFalse((self.root / "selected/publish/scene/unused/unused.obj").exists())

    def test_rejects_missing_planned_pose(self):
        plan_value = full_plan()
        plan_value["source_units"][0]["object_tracks"][0]["member"] = "missing.json"
        unsigned = {key: value for key, value in plan_value.items() if key != "plan_digest"}
        plan_value["plan_digest"] = PLANNER.digest(unsigned)
        with self.assertRaisesRegex(ValueError, "absent"):
            PLANNER.build_plan(
                plan_value,
                {"pose_archive_0": self.pose, "mesh_archive": self.mesh},
                self.specs,
            )


if __name__ == "__main__":
    unittest.main()
