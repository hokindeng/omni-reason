"""Deterministic unit tests for Task 245 geometry, source axes, and curl."""

from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from src.pipeline.config import (
    EXPECTED_CANDIDATES,
    EXPECTED_QUERIES,
    GRID_SPACING,
    SOURCE_REVISION,
    SOURCE_REPOSITORY,
    source_url,
)
from src.pipeline.manifest import build_candidates, build_query_plan, sha256_value
from src.pipeline.renderer import compute_vorticity
from src.pipeline.the_well import normalize_velocity_axes, query_descriptor


class PipelineTests(unittest.TestCase):
    def test_manifest_is_complete_unique_disjoint_and_publisher_split(self) -> None:
        queries = build_query_plan()
        candidates = build_candidates(queries)
        self.assertEqual(len(queries), EXPECTED_QUERIES)
        self.assertEqual(len(candidates), EXPECTED_CANDIDATES)
        self.assertEqual(
            len({candidate["logical_sample_id"] for candidate in candidates}),
            EXPECTED_CANDIDATES,
        )
        self.assertEqual(
            Counter(candidate["split"] for candidate in candidates),
            Counter({"train": 7680, "validation": 1344, "test": 1344}),
        )
        per_simulation = Counter(
            candidate["simulation_id"] for candidate in candidates
        )
        self.assertEqual(set(per_simulation.values()), {192})
        self.assertEqual(len(per_simulation), 54)

    def test_query_ids_bind_complete_descriptor(self) -> None:
        for query in build_query_plan():
            descriptor = query_descriptor(query)
            self.assertEqual(sha256_value(descriptor), query["query_sha256"])
            self.assertEqual(query["query_id"], query["query_sha256"][:24])
            self.assertEqual(query["revision"], SOURCE_REVISION)

    def test_solid_body_rotation_has_unit_z_curl_including_boundaries(self) -> None:
        size = 18
        z, y, x = np.meshgrid(
            np.arange(size) * GRID_SPACING,
            np.arange(size) * GRID_SPACING,
            np.arange(size) * GRID_SPACING,
            indexing="ij",
        )
        del z
        velocity = np.zeros((2, size, size, size, 3), dtype=np.float32)
        velocity[..., 0] = -0.5 * y
        velocity[..., 1] = 0.5 * x
        vorticity = compute_vorticity(velocity)
        np.testing.assert_allclose(vorticity[..., :2], 0.0, atol=2e-5)
        np.testing.assert_allclose(vorticity[..., 2], 1.0, atol=2e-5)

    def test_the_well_axis_normalization(self) -> None:
        source = np.zeros((2, 3, 4, 5, 3), dtype=np.float32)
        for time in range(2):
            for x in range(3):
                for y in range(4):
                    for z in range(5):
                        source[time, x, y, z] = (x, y, z)
        normalized = normalize_velocity_axes(source)
        self.assertEqual(normalized.shape, (2, 5, 4, 3, 3))
        np.testing.assert_array_equal(normalized[1, 4, 2, 1], [1, 2, 4])

    def test_source_url_is_public_and_revision_pinned(self) -> None:
        url = source_url("data/train/example.hdf5")
        self.assertIn(SOURCE_REPOSITORY, url)
        self.assertIn(SOURCE_REVISION, url)
        self.assertNotIn("token", url.lower())


if __name__ == "__main__":
    unittest.main()
