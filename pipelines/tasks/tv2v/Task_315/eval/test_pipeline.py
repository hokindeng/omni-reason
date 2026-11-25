"""Fast deterministic tests for Task 315 source and identity contracts."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "scripts"))

from audit_samples import _change_masks
from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline import render
from src.pipeline.config import (
    DATASET_REVISION,
    GEOMETRY_CHANGE_THRESHOLD,
    OUTPUT_FRAME_COUNT,
    OUTPUT_FRAME_WINDOWS,
    OUTSIDE_CHANGE_THRESHOLD,
    PROMPT,
    SOURCE_FRAME_COUNT,
)
from src.pipeline.hot3d import Candidate, decode_sparse_rle
from src.pipeline.pipeline import _load_eligibility_inventory
from src.pipeline.render import project_fisheye624, stable_identity_colors

COMMIT = "a" * 40
FROZEN_PROMPT = (
    "Preserve the input video's original RGB scene, viewpoint, timing, and geometry. For every "
    "modeled object, overlay its projected 3D mesh in a stable object-specific color: show the "
    "complete amodal mesh as a thin, lower-opacity dashed wireframe and the currently visible "
    "modal portion as a thicker, higher-opacity solid wireframe. Attach fixed-scale metric 6-DoF "
    "pose axes to each object, with X in red, Y in green, and Z in blue. Keep each object's identity, "
    "color, mesh, and axes temporally consistent through occlusion, disappearance, and reappearance. "
    "Apply overlays only to modeled objects; do not annotate hands or other scene content. Output "
    "only the overlaid video without labels, legends, captions, identifiers, or any other added text."
)


def _metadata(source_id: str = "clip-000001", version: str = "0.1.0") -> dict:
    metadata = {
        "schema_version": "1.2",
        "sample_id": "sample-000",
        "task": {"id": "Task_315", "name": "task", "modality": "v2v"},
        "source": {
            "dataset": "HOT3D-Clips",
            "split": "train/Aria",
            "sample_id": source_id,
            "uri": f"s3://example/{source_id}.tar",
        },
        "media": {
            role: {
                "file": f"{role}_video.mp4",
                "width": 1408,
                "height": 1408,
                "fps": 30.0,
                "num_frames": OUTPUT_FRAME_COUNT,
            }
            for role in ("input", "target")
        },
        "pipeline": {"name": "test", "version": version, "commit": COMMIT},
        "optional": {"clip_id": 1},
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _candidate(index: int) -> Candidate:
    return Candidate(
        ordinal=index,
        clip_id=index + 1,
        participant_id=f"P{index:04d}",
        sequence_id=f"P{index:04d}_sequence",
        first_timestamp_ns=1000 + index,
        last_timestamp_ns=1149 + index,
        rgb_timestamps_ns=tuple(range(1000 + index, 1150 + index)),
    )


def _inventory(candidates: list[Candidate]) -> dict:
    entries = []
    for candidate in candidates:
        eligible = candidate.ordinal == 0
        entries.append(
            {
                "ordinal": candidate.ordinal,
                "clip_id": candidate.clip_id,
                "participant_id": candidate.participant_id,
                "sequence_id": candidate.sequence_id,
                "first_timestamp_ns": candidate.first_timestamp_ns,
                "last_timestamp_ns": candidate.last_timestamp_ns,
                "archive_path": candidate.archive_name,
                "archive_size": 100 + candidate.ordinal,
                "archive_sha256": format(candidate.ordinal + 1, "064x"),
                "eligible": eligible,
                "exclusion_reason": None if eligible else "missing_rgb_mask",
                "exclusion_detail": None if eligible else "frame=0 object=test",
                "object_instance_ids": ["1:uid"] if eligible else [],
                "selection_metrics": (
                    {
                        "object_instance_count": 1,
                        "min_modal_area_pixels": 10,
                        "mean_modal_to_amodal_ratio": 0.8,
                        "min_modal_to_amodal_ratio": 0.5,
                        "max_occlusion_fraction": 0.5,
                        "reappearing_identity_count": 0,
                        "max_internal_modal_gap_frames": 0,
                        "boundary_observation_count": 0,
                        "max_object_translation_m": 0.01,
                        "max_object_rotation_degrees": 2.0,
                    }
                    if eligible
                    else None
                ),
            }
        )
    document = {
        "schema_version": "task315-source-inventory/1",
        "dataset_revision": DATASET_REVISION,
        "candidate_count": len(entries),
        "eligible_count": 1,
        "excluded_count": len(entries) - 1,
        "exclusion_reason_counts": {"missing_rgb_mask": len(entries) - 1},
        "models_info": {
            "path": "object_models_eval/models_info.json",
            "size": 50,
            "sha256": "f" * 64,
        },
        "object_models": [
            {
                "bop_id": bop_id,
                "path": f"object_models_eval/obj_{bop_id:06d}.glb",
                "size": 1000 + bop_id,
                "sha256": format(bop_id, "064x"),
            }
            for bop_id in range(1, 34)
        ],
        "entries": entries,
    }
    rendered = json.dumps(document, sort_keys=True, separators=(",", ":"))
    document["inventory_digest"] = hashlib.sha256(rendered.encode()).hexdigest()
    return document


class CoreContractTests(unittest.TestCase):
    def test_exact_prompt_describes_the_visible_transformation(self) -> None:
        self.assertEqual(PROMPT, FROZEN_PROMPT)
        readme = (TASK_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"> {FROZEN_PROMPT}\n", readme)

    def test_output_windows_are_two_aligned_81_frame_excerpts(self) -> None:
        self.assertEqual(SOURCE_FRAME_COUNT, 150)
        self.assertEqual(OUTPUT_FRAME_COUNT, 81)
        self.assertEqual(
            OUTPUT_FRAME_WINDOWS,
            (("front", 0, 81), ("back", 69, 150)),
        )

    def test_renderer_adds_no_text(self) -> None:
        source = inspect.getsource(render)
        self.assertNotIn("putText", source)
        self.assertNotIn("FONT_HERSHEY", source)

    def test_outside_edit_guard_separates_geometry_from_codec_noise(self) -> None:
        self.assertEqual(GEOMETRY_CHANGE_THRESHOLD, 12)
        self.assertEqual(OUTSIDE_CHANGE_THRESHOLD, 20)
        input_frame = np.zeros((1, 2, 3), dtype=np.uint8)
        target_frame = np.asarray([[[13, 0, 0], [21, 0, 0]]], dtype=np.uint8)
        geometry_change, outside_change = _change_masks(input_frame, target_frame)
        self.assertEqual(geometry_change.tolist(), [[True, True]])
        self.assertEqual(outside_change.tolist(), [[False, True]])

    def test_sparse_rle_is_row_major_and_bounds_checked(self) -> None:
        mask = decode_sparse_rle({"width": 4, "height": 3, "rle": [1, 2, 7, 3]})
        self.assertEqual(
            mask.tolist(), [[0, 1, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0]]
        )
        with self.assertRaisesRegex(Exception, "invalid_mask_rle"):
            decode_sparse_rle({"width": 2, "height": 2, "rle": [3, 2]})
        with self.assertRaisesRegex(Exception, "invalid_mask_rle"):
            decode_sparse_rle({"width": 2, "height": 2, "rle": [0, 2, 1, 1]})
        with self.assertRaisesRegex(Exception, "invalid_mask_rle"):
            decode_sparse_rle({"width": 2, "height": 2, "rle": [0.5, 1]})

    def test_fisheye_center_and_invalid_depth(self) -> None:
        parameters = [300.0, 256.0, 256.0] + [0.0] * 12
        projected = project_fisheye624(np.array([[0.0, 0.0, 1.0]]), parameters)
        np.testing.assert_allclose(projected, [[256.0, 256.0]])
        with self.assertRaisesRegex(Exception, "mesh_behind_camera"):
            project_fisheye624(np.array([[0.0, 0.0, 0.0]]), parameters)

    def test_identity_color_and_fingerprint_are_order_stable(self) -> None:
        identities = ("9:z", "7:a", "9:b")
        self.assertEqual(
            stable_identity_colors(identities), stable_identity_colors(tuple(reversed(identities)))
        )
        first = _metadata()
        second = _metadata(version="9.9.9")
        self.assertEqual(
            first["identity"]["sample_fingerprint"],
            second["identity"]["sample_fingerprint"],
        )
        changed = _metadata(source_id="clip-000002")
        self.assertNotEqual(
            first["identity"]["sample_fingerprint"],
            changed["identity"]["sample_fingerprint"],
        )
        validate_metadata(first, expected_commit=COMMIT)

    def test_inventory_requires_complete_canonical_census(self) -> None:
        candidates = [_candidate(0), _candidate(1)]
        document = _inventory(candidates)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inventory.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            inventory = _load_eligibility_inventory(path, candidates)
            self.assertEqual([plan.candidate.clip_id for plan in inventory.plans], [1])
            self.assertEqual(inventory.plans[0].object_ids, ("1:uid",))
            self.assertEqual(len(inventory.object_models), 33)

            document["entries"][1]["archive_sha256"] = None
            unsigned = dict(document)
            unsigned.pop("inventory_digest")
            rendered = json.dumps(unsigned, sort_keys=True, separators=(",", ":"))
            document["inventory_digest"] = hashlib.sha256(rendered.encode()).hexdigest()
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "complete archive identity"):
                _load_eligibility_inventory(path, candidates)


if __name__ == "__main__":
    unittest.main()
