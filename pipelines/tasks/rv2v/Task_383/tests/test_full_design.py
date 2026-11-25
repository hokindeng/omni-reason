from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.full_design import (  # noqa: E402
    FULL_CENSUS_SCHEMA,
    build_full_samples,
    canonical_json_sha256,
    choose_reference_annotation_index,
    scene_split,
    validate_full_census,
    validate_full_source_lock,
)
from src.pipeline.config import FULL_CURRENT_TASK_TO_FAMILY  # noqa: E402


def episode(index: int, family: str, scene: int = 7) -> dict[str, object]:
    return {
        "episode_id": f"lab+user+2023-01-01-00h-00m-{index:02d}s",
        "rlds_episode_index": index,
        "source_file_path": f"/dataset/lab/success/episode-{index}/trajectory.h5",
        "source_shard": "r2d2_faceblur-train.tfrecord-00000-of-02048",
        "source_shard_index": 0,
        "source_shard_local_index": index,
        "episode_length": 180,
        "window_start": 30,
        "annotations": [f"perform task {index}", f"alternative {index}", f"do task {index}"],
        "reference_annotation_index": 0,
        "official_current_task": f"official family {family}",
        "task_family": family,
        "scene_id": scene,
        "split": scene_split(scene),
    }


class FullDesignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.episodes = [episode(index, f"family-{index % 4}") for index in range(12)]

    def census(self) -> dict[str, object]:
        samples = build_full_samples(self.episodes)
        value: dict[str, object] = {
            "schema_version": FULL_CENSUS_SCHEMA,
            "source_lock_digest": "1" * 64,
            "episode_count": len(self.episodes),
            "sample_count": len(samples),
            "episodes": self.episodes,
            "samples": samples,
            "census_digest": "",
        }
        unsigned = dict(value)
        unsigned.pop("census_digest")
        value["census_digest"] = canonical_json_sha256(unsigned)
        return value

    def test_assignment_is_deterministic_and_balanced(self) -> None:
        first = build_full_samples(self.episodes)
        second = build_full_samples(reversed(self.episodes))
        self.assertEqual(first, second)
        self.assertEqual([item["correct_panel"] for item in first], list("ABCDABCDABCD"))
        episode_map = {item["episode_id"]: item for item in self.episodes}
        for sample in first:
            families = {episode_map[key]["task_family"] for key in sample["candidates"]}
            self.assertEqual(len(families), 4)

    def test_full_task_allowlist_is_explicit_and_conservative(self) -> None:
        self.assertEqual(len(FULL_CURRENT_TASK_TO_FAMILY), 14)
        self.assertEqual(len(set(FULL_CURRENT_TASK_TO_FAMILY.values())), 13)
        move_families = {
            family
            for task, family in FULL_CURRENT_TASK_TO_FAMILY.items()
            if task.startswith("Move object into") or task.startswith("Move object to a new position")
        }
        self.assertEqual(move_families, {"object_container_transfer"})
        self.assertFalse(any("anything you like" in task.casefold() for task in FULL_CURRENT_TASK_TO_FAMILY))

    def test_reference_uses_most_specific_displayable_annotation(self) -> None:
        self.assertEqual(choose_reference_annotation_index(["move cup", "move the red cup to the sink", "relocate cup"]), 1)
        self.assertEqual(choose_reference_annotation_index(["move cup", "move bag", "move box"]), 0)
        self.assertIsNone(choose_reference_annotation_index(["move", "x" * 151, "place"]))

    def test_full_census_validates(self) -> None:
        validate_full_census(self.census())

    def test_repeated_task_family_fails_closed(self) -> None:
        value = self.census()
        invalid = copy.deepcopy(value)
        invalid["samples"][0]["candidates"][1] = invalid["samples"][0]["candidates"][0]
        unsigned = dict(invalid)
        unsigned.pop("census_digest")
        invalid["census_digest"] = canonical_json_sha256(unsigned)
        with self.assertRaisesRegex(ValueError, "deterministic"):
            validate_full_census(invalid)

    def test_scene_cannot_cross_splits(self) -> None:
        value = self.census()
        invalid = copy.deepcopy(value)
        invalid["episodes"][0]["split"] = "test" if invalid["episodes"][0]["split"] != "test" else "train"
        unsigned = dict(invalid)
        unsigned.pop("census_digest")
        invalid["census_digest"] = canonical_json_sha256(unsigned)
        with self.assertRaisesRegex(ValueError, "scene split drift"):
            validate_full_census(invalid)

    def test_source_lock_digest_fails_closed(self) -> None:
        value = {
            "schema_version": "rv2v-task383-full-source-lock/1",
            "gcs_object_count": 0,
            "gcs_shard_count": 2048,
            "gcs_total_bytes": 0,
            "gcs_objects": [],
            "source_lock_digest": "0" * 64,
        }
        with self.assertRaisesRegex(ValueError, "digest"):
            validate_full_source_lock(value)


if __name__ == "__main__":
    unittest.main()
