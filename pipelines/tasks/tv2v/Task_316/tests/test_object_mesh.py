"""Geometry-only canonical OBJ loader tests for Task 316."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.object_mesh import load_geometry_only_obj  # noqa: E402

OBJ = """mtllib deliberately-absent.mtl
o second
v 0 0 1
v 1 0 1
v 0 1 1
f 1 2 3
o first
v 0 0 0
v 1 0 0
v 0 1 0
f 4 5 6
"""


class GeometryOnlyObjectMeshTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tempdir.name) / "object.obj"
        self.path.write_text(OBJ)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_loads_geometry_without_material_or_pillow(self):
        expected = hashlib.sha256(OBJ.encode()).hexdigest()
        mesh = load_geometry_only_obj(self.path, expected_sha256=expected)
        self.assertEqual(mesh.sha256, expected)
        self.assertEqual(mesh.vertices.shape, (6, 3))
        self.assertEqual(mesh.faces.shape, (2, 3))
        self.assertFalse(mesh.vertices.flags.writeable)
        self.assertFalse(mesh.faces.flags.writeable)

    def test_rejects_identity_mismatch(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_geometry_only_obj(self.path, expected_sha256="0" * 64)

    def test_rejects_non_obj_or_invalid_expected_digest(self):
        other = Path(self.tempdir.name) / "object.ply"
        other.write_text(OBJ)
        with self.assertRaisesRegex(ValueError, "not an OBJ"):
            load_geometry_only_obj(other)
        with self.assertRaisesRegex(ValueError, "64 lowercase"):
            load_geometry_only_obj(self.path, expected_sha256="BAD")


if __name__ == "__main__":
    unittest.main()
