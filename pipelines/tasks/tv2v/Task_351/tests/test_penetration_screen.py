from __future__ import annotations

import numpy as np
import unittest

from src.pipeline.physics import (
    MAX_RIGID_CONVEX_PENETRATION_M,
    convex_geometry,
    convex_penetration_depth,
)


VERTICES = np.array([
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
], dtype=np.float64)
FACES = np.array([
    [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
    [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
    [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
], dtype=np.int64)
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def _depth(offset: float) -> float:
    geometry = convex_geometry(VERTICES, FACES, np.ones(3))
    return convex_penetration_depth(
        geometry, geometry,
        position_a=np.zeros(3), rotation_a=IDENTITY,
        position_b=np.array([offset, 0.0, 0.0]), rotation_b=IDENTITY,
    )


class PenetrationScreenTest(unittest.TestCase):
    def test_separated_convex_meshes_have_zero_penetration(self) -> None:
        self.assertEqual(_depth(1.01), 0.0)

    def test_small_contact_solver_overlap_stays_below_limit(self) -> None:
        self.assertGreater(_depth(0.999), 0.0)
        self.assertLess(_depth(0.999), MAX_RIGID_CONVEX_PENETRATION_M)

    def test_visible_penetration_exceeds_fail_closed_limit(self) -> None:
        self.assertGreater(_depth(0.99), MAX_RIGID_CONVEX_PENETRATION_M)


if __name__ == "__main__":
    unittest.main()
