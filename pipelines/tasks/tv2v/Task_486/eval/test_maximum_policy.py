import copy
import unittest

from src.pipeline.config import audit_population, digest
from src.pipeline.policy import validate_generation_scope


class MaximumPolicyTests(unittest.TestCase):
    def row(self, number):
        return {
            "sample_id": str(number),
            "action_type": 4,
            "mode": "tap",
            "yx_touch": [0.5, 0.5],
            "yx_lift": [0.5, 0.5],
            "logical_id": str(number),
            "episode_id": str(number),
            "instruction": "find hotels",
            "instruction_template": "find hotels",
            "split_group": "search",
            "split": "train",
            "step_id": 0,
            "source_shard": "s",
            "source_generation": "1",
            "image_sha256": "h",
            "history_records": [
                {"step_id": 0, "source_shard": "s", "image_sha256": "h"}
            ],
        }

    def test_uncapped_policy_keeps_fourth_episode_and_legacy_cap_rejects_it(self):
        rows = [self.row(i) for i in range(4)]
        audit_population(rows, episode_cap=None)
        with self.assertRaisesRegex(ValueError, "episode cap exceeded"):
            audit_population(rows, episode_cap=3)

    def test_partial_census_cannot_be_used_as_full(self):
        sources = [{"name": "s", "generation": "1"}]
        manifest = {
            "rows": [self.row(1)],
            "candidate_digest": "known",
            "selection_policy": {
                "allowed_target_modes": ["tap"],
                "episode_cap_per_instruction": None,
            },
        }
        policy = {
            "schema": "task486-maximum-coverage-policy/4",
            "allowed_target_modes": ["tap"],
            "episode_cap_per_instruction": None,
            "full_source_inventory_digest": digest(sources),
            "full_source_shard_count": 1,
            "validation_candidate_digest": "known",
            "max_validation_generation_samples": 64,
        }
        validate_generation_scope(manifest, policy, sources, "validation", 1, True)
        with self.assertRaisesRegex(ValueError, "complete approved source census"):
            validate_generation_scope(manifest, policy, sources, "full", 1, True)
        with self.assertRaisesRegex(ValueError, "explicit bounded"):
            validate_generation_scope(manifest, policy, sources, "validation", 1, False)
        with self.assertRaisesRegex(ValueError, "explicit bounded"):
            validate_generation_scope(
                manifest, policy, sources, "validation", 1000, True
            )
        full = copy.deepcopy(manifest)
        full.update(
            source_intake_complete=True,
            source_inventory_digest=digest(sources),
            source_shard_count=1,
        )
        validate_generation_scope(full, policy, sources, "full", 1, False)
        full["rows"][0]["source_generation"] = "other"
        with self.assertRaisesRegex(ValueError, "unapproved source generation"):
            validate_generation_scope(full, policy, sources, "full", 1, False)
