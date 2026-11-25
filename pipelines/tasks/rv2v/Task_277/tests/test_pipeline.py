from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import compute_sample_fingerprint
from src.pipeline.config import (
    DSEC_ADAPTER_VERSION,
    GATE_A_ROOT,
    M3ED_ADAPTER_VERSION,
    PROMPT,
    SOURCE_MANIFEST_SHA256,
)
from src.pipeline.inventory import (
    canonical_json_digest,
    dsec_s3_location,
    load_multisource_bundle,
    select_ordinals,
)
from src.pipeline.selection import build_gate_b_selection


class Task277MultiSourcePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_multisource_bundle()

    def test_multisource_census_is_exact_and_deterministic(self) -> None:
        self.assertEqual(len(self.bundle.candidates), 1673)
        self.assertEqual(
            Counter(candidate.source_id for candidate in self.bundle.candidates),
            {"dsec": 622, "m3ed": 1051},
        )
        self.assertEqual(self.bundle.candidates[0].sample_id[-9:], "000000001")
        self.assertEqual(self.bundle.candidates[-1].sample_id[-9:], "000001673")
        self.assertEqual(
            [candidate.ordinal for candidate in self.bundle.candidates],
            list(range(1673)),
        )

    def test_source_manifest_digest_and_adapter_bindings(self) -> None:
        manifest = self.bundle.source_manifest
        self.assertEqual(
            canonical_json_digest(
                {"kind": "multi-source", "records": manifest["records"]}
            ),
            SOURCE_MANIFEST_SHA256,
        )
        self.assertEqual(
            self.bundle.sources["dsec"].adapter_contract["adapter_id"],
            DSEC_ADAPTER_VERSION,
        )
        self.assertEqual(
            self.bundle.sources["m3ed"].adapter_contract["adapter_id"],
            M3ED_ADAPTER_VERSION,
        )

    def test_source_and_sample_identities_are_collision_free(self) -> None:
        sample_ids = [candidate.sample_id for candidate in self.bundle.candidates]
        source_ids = [
            (candidate.source_id, candidate.source_sample_id)
            for candidate in self.bundle.candidates
        ]
        self.assertEqual(len(sample_ids), len(set(sample_ids)))
        self.assertEqual(len(source_ids), len(set(source_ids)))
        for candidate in self.bundle.candidates:
            self.assertEqual(
                candidate.sample_id,
                "Task_277_event_guided_rgb_video_continuation_"
                f"{candidate.ordinal + 1:09d}",
            )

    def test_reference_target_zero_overlap_for_both_sources(self) -> None:
        for candidate in self.bundle.candidates:
            self.assertEqual(candidate.record["reference_target_overlap_frames"], 0)
            if candidate.source_id == "dsec":
                self.assertEqual(
                    candidate.reference_range[1] + 1, candidate.target_range[0]
                )
            else:
                reference = candidate.record["reference_source_indices"]
                target = candidate.record["target_source_indices"]
                self.assertEqual(len(reference), 20)
                self.assertEqual(len(target), 81)
                self.assertFalse(set(reference).intersection(target))
                self.assertEqual(len(reference + target), len(set(reference + target)))

    def test_split_manifest_is_sequence_family_disjoint(self) -> None:
        split = json.loads(
            (GATE_A_ROOT / "2026-08-24_task277-split-manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(split["status"], "PASS")
        self.assertEqual(
            split["counts"]["combined"], {"train": 1300, "val": 209, "test": 164}
        )
        leakage = json.loads(
            (GATE_A_ROOT / "2026-08-24_task277-leakage-audit.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(leakage["status"], "PASS")
        self.assertEqual(leakage["source_family_cross_split"], 0)
        self.assertEqual(leakage["cross_source_identity_reuse"], 0)
        self.assertEqual(leakage["target_overlap_within_sequence"], 0)

    def test_gate_b_selection_is_frozen_and_source_stratified(self) -> None:
        selection = build_gate_b_selection(self.bundle)
        self.assertEqual(selection["formal_validation_sample_count"], 10)
        self.assertEqual(selection["source_allocation"], {"dsec": 5, "m3ed": 5})
        self.assertTrue(selection["selection_frozen"])
        self.assertFalse(selection["formal_validation_started"])
        self.assertFalse(selection["old_dsec_only_gate_b_carry_forward"])
        self.assertEqual(
            Counter(record["source_namespace"] for record in selection["samples"]),
            {"dsec": 5, "m3ed": 5},
        )
        self.assertTrue(
            all(len(record["event_range_us"]) == 2 for record in selection["samples"])
        )

    def test_prompt_is_reference_conditioned_not_event_only_reconstruction(
        self,
    ) -> None:
        self.assertIn("preceding RGB reference clip", PROMPT)
        self.assertIn("generate the next 81 frames", PROMPT)
        self.assertIn(
            "do not assume that the Event and RGB views are pixel-aligned", PROMPT
        )
        self.assertNotIn("Reconstruct the temporally synchronized", PROMPT)

    def test_reference_identity_changes_fingerprint(self) -> None:
        metadata = {
            "task": {
                "id": "Task_277",
                "name": "event_guided_rgb_video_continuation",
                "modality": "rv2v",
            },
            "source": {
                "dataset": "M3ED",
                "split": "train",
                "sample_id": "M3ED:window",
                "uri": "s3://fixture/window",
            },
            "reference": {
                "directory": "reference",
                "assets": [
                    {
                        "path": "reference/preceding_rgb.mp4",
                        "mime_type": "video/mp4",
                        "bytes": 1,
                        "sha256": "1" * 64,
                        "properties": {
                            "width": 640,
                            "height": 480,
                            "fps": 20,
                            "num_frames": 20,
                        },
                    }
                ],
            },
            "optional": {"source_namespace": "m3ed"},
        }
        first = compute_sample_fingerprint(metadata)
        changed = copy.deepcopy(metadata)
        changed["reference"]["assets"][0]["sha256"] = "2" * 64
        self.assertNotEqual(first, compute_sample_fingerprint(changed))

    def test_dsec_s3_versioned_identity_is_self_consistent(self) -> None:
        records = self.bundle.sources["dsec"].inventory["records"]
        self.assertEqual(len(records), 164)
        for record in records:
            bucket, key = dsec_s3_location(record)
            self.assertEqual(bucket, "__OMNI_TV2V_BUCKET__")
            self.assertEqual(key, record["s3_key"])
        tampered = copy.deepcopy(records[0])
        tampered["s3_key"] += ".collision"
        with self.assertRaisesRegex(ValueError, "URI/key"):
            dsec_s3_location(tampered)

    def test_m3ed_resampling_and_calibration_are_frozen(self) -> None:
        records = self.bundle.sources["m3ed"].inventory["records"]
        self.assertEqual(len(records), 16)
        for record in records:
            self.assertEqual(record["native_fps"], 25.0)
            self.assertLessEqual(record["resampling"]["max_alignment_error_us"], 20_000)
            self.assertEqual(record["resampling"]["duplicate_source_frames"], 0)
            self.assertEqual(record["coverage"]["status"], "PASS")
            self.assertGreater(record["measured_baseline_m"], 0.08)
            self.assertLess(record["measured_baseline_m"], 0.084)

    def test_selection_and_artifact_loading_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            select_ordinals(len(self.bundle.candidates), [0, 0], None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "missing Gate A artifact"):
                load_multisource_bundle(root)


if __name__ == "__main__":
    unittest.main()
