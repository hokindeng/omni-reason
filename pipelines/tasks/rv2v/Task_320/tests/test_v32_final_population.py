from __future__ import annotations

import sys
from pathlib import Path
import unittest


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "scripts"))

from build_v32_final_population import (  # noqa: E402
    PopulationError,
    V31_PREFIX,
    normalize_extra,
    validate_sample,
)
from verify_v32_final_population import (  # noqa: E402
    QUALITY_CONTRACT,
    STRICT_THRESHOLDS,
    validate_metadata,
)


def uploads(pool_prefix: str) -> list[dict[str, object]]:
    return [
        {
            "key": f"{pool_prefix}/{name}",
            "version_id": f"version-{index}",
            "bytes": 100 + index,
            "sha256": f"{index + 1:064x}",
            "status": "already-present-verified",
        }
        for index, name in enumerate(
            ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
        )
    ]


def extra_record() -> dict[str, object]:
    sample_id = "hand_arm_03d74fcec0fcb225b1617b67"
    pool_prefix = f"{V31_PREFIX}hand-arm/{sample_id}"
    return {
        "sample_id": sample_id,
        "source_dataset": "HOI4D",
        "source_path": "train/Hand-Arm/sequence_shards/ability_xarm7/sample.tar",
        "replacement_scope": "hand-arm",
        "target_name": "ability xarm7",
        "pool_prefix": pool_prefix,
        "embodiment_id": "hand-arm/xarm-ability",
        "timeline": {
            "first_position": 284,
            "last_position": 299,
            "first_source_tick": 284,
            "last_source_tick": 299,
            "frame_count": 16,
            "fps": 15,
            "duration_seconds": 1.06666667,
            "shorter_than_one_second": False,
        },
        "uploads": uploads(pool_prefix),
    }


def metadata(sample: dict[str, object]) -> dict[str, object]:
    frame_count = int(sample["frame_count"])
    return {
        "schema_version": "task320-raw-clip-v31-1.0",
        "task": "Task_320",
        "sample_id": sample["sample_id"],
        "source_revision": "7371e5fbaff39a78f74df253af790f737657fedd",
        "source_path": sample["source_path"],
        "source_dataset": sample["source_dataset"],
        "replacement_scope": sample["replacement_scope"],
        "target_name": sample["target_name"],
        "timeline": {
            **{field: sample[field] for field in (
                "first_position",
                "last_position",
                "first_source_tick",
                "last_source_tick",
                "frame_count",
                "fps",
                "duration_seconds",
                "shorter_than_one_second",
            )},
            "source_ticks": list(range(frame_count)),
            "role_frame_ids": [
                {"originals": str(index), "pseudo_gt": str(index)}
                for index in range(frame_count)
            ],
            "gap_compression_used": False,
            "looping_used": False,
            "duplicate_padding_used": False,
            "interpolation_used": False,
        },
        "input_video": {"width": 640, "height": 480, "fps": 15, "frame_count": frame_count},
        "target_video": {"width": 640, "height": 480, "fps": 15, "frame_count": frame_count},
        "quality_contract": {
            "name": QUALITY_CONTRACT,
            "strict_residual_human_gate": True,
            "hand_only_and_hand_arm_scopes_distinct": True,
            "strict_velocity_acceleration_jerk_limits": True,
            "strict_robot_mask_center_area_contour_limits": True,
            "worst_transition_rejection": True,
            "pixel_interpolation": False,
            "qpos_smoothing": False,
        },
        "quality": {
            "thresholds": STRICT_THRESHOLDS,
            "human_mask_nonempty_count": frame_count,
            "robot_mask_nonempty_count": frame_count,
            "border_fail_count": 0,
            "worst_removal_pct": 99.0,
            "worst_human_changed_pct": 98.0,
            "worst_unchanged_uncovered_human_pct": 1.0,
            "worst_preserved_skin_boundary_pct": 0.0,
        },
    }


class V32FinalPopulationTests(unittest.TestCase):
    def test_materialized_extra_is_normalized_and_verified(self) -> None:
        sample = normalize_extra(extra_record())
        self.assertEqual(sample["duration_seconds"], 1.06666667)
        self.assertIs(sample["shorter_than_one_second"], False)
        verified = validate_sample(sample, {"hand-arm/xarm-ability"})
        validate_metadata(metadata(verified), verified)

    def test_rh5dg2_is_rejected_even_if_listed(self) -> None:
        sample = normalize_extra(extra_record())
        sample["embodiment_id"] = "hand-arm/ur5-rh5dg2"
        with self.assertRaisesRegex(PopulationError, "not Reference-complete"):
            validate_sample(sample, {"hand-arm/ur5-rh5dg2"})


if __name__ == "__main__":
    unittest.main()
