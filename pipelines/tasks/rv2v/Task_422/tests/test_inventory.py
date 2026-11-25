import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import EPISODES, SOURCE_FRAMES
from src.pipeline.inventory import build_inventory, canonical_sha256, select_gate_b, validate_inventory


def source_inventory():
    raw_objects = []
    episodes = []
    for episode in range(EPISODES):
        views = {}
        for view in ("top", "left", "right"):
            relative = f"four_types_merged/videos/observation.images.{view}_rgb/chunk-000/file-000.mp4"
            views[view] = {
                "relative_path": relative,
                "chunk_index": 0,
                "file_index": 0,
                "from_timestamp": episode / 30,
                "to_timestamp": (episode + 1) / 30,
            }
            if not any(row["relative_path"] == relative for row in raw_objects):
                raw_objects.append({
                    "relative_path": relative,
                    "s3_uri": (
                        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                        "Task_421_synchronized_top_to_wrist_garment_manipulation_view_translation_data-pipeline/"
                        "lehome/17e8dee8fac294ffd21d250501d3b31bf8679042/four_types_merged/" + relative
                    ),
                    "version_id": "version",
                    "sha256": "a" * 64,
                    "bytes": 1,
                })
        stratum = ("top_short", "top_long", "pant_short", "pant_long")[episode // 250]
        episodes.append({
            "episode_index": episode,
            "garment_stratum": stratum,
            "length": 1,
            "fps": 30,
            "width": 640,
            "height": 480,
            "views": views,
        })
    value = {
        "schema_version": "task421-lehome-source-inventory/1",
        "dataset": "lehome/dataset_challenge_merged",
        "dataset_revision": "17e8dee8fac294ffd21d250501d3b31bf8679042",
        "dataset_subset": "four_types_merged",
        "source_license": "Apache-2.0",
        "native_fps": 30,
        "episode_count": EPISODES,
        "source_frame_count": SOURCE_FRAMES,
        "candidate_count": 2000,
        "garment_strata": {name: 250 for name in ("top_short", "top_long", "pant_short", "pant_long")},
        "raw_manifest_sha256": "b" * 64,
        "raw_objects": raw_objects,
        "episodes": episodes,
        "candidates": [{}] * 2000,
    }
    value["inventory_sha256"] = canonical_sha256(value)
    return value


class InventoryTest(unittest.TestCase):
    def test_complete_bidirectional_inventory_and_gate_b(self):
        inventory = build_inventory(source_inventory())
        validate_inventory(inventory)
        self.assertEqual(inventory["candidate_count"], 2000)
        self.assertEqual([row["direction"] for row in inventory["candidates"][:4]], [
            "left-to-right", "right-to-left", "left-to-right", "right-to-left"
        ])
        selected = select_gate_b(inventory)
        self.assertEqual([row["episode_index"] for row in selected], [125, 125, 375, 375, 625, 625, 875, 875])

    def test_rejects_tampered_source_inventory(self):
        source = source_inventory()
        source["episodes"][0]["episode_index"] = 9
        with self.assertRaisesRegex(ValueError, "digest"):
            build_inventory(source)

    def test_rejects_tampered_task422_inventory(self):
        inventory = build_inventory(source_inventory())
        changed = copy.deepcopy(inventory)
        changed["candidates"][0]["target_view"] = "left"
        with self.assertRaisesRegex(ValueError, "digest"):
            validate_inventory(changed)


if __name__ == "__main__":
    unittest.main()
