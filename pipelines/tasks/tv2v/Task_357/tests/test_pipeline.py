from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import canonical_fingerprint  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    inventory,
    select_candidate_ordinals,
    source_inventory,
)


def make_branch(
    root: Path,
    relative_root: str,
    counts: dict[str, int],
    *,
    masks: str | None,
    motion_vectors: bool,
    index_file: bool,
) -> dict[str, object]:
    branch_root = root / relative_root
    roles = [("BSC_JPEGImages", ".jpg"), ("GT_JPEGImages", ".jpg")]
    if masks:
        roles.append((masks, ".png"))
    if motion_vectors:
        roles.append(("BSC_mvs", ".npz"))
    for role, suffix in roles:
        for sequence, count in counts.items():
            directory = branch_root / role / sequence
            directory.mkdir(parents=True)
            for frame in range(count):
                (directory / f"{frame:05d}{suffix}").write_bytes(b"fixture")
    branch: dict[str, object] = {
        "root": relative_root,
        "input_dir": "BSC_JPEGImages",
        "target_dir": "GT_JPEGImages",
    }
    if masks:
        branch["mask_dir"] = masks
    if motion_vectors:
        branch["motion_vector_dir"] = "BSC_mvs"
        (branch_root / "frame_type.npy").write_bytes(b"frame-types")
        branch["frame_type_file"] = "frame_type.npy"
    if index_file:
        (branch_root / "index.json").write_text(json.dumps(counts), encoding="utf-8")
        branch["index_file"] = "index.json"
    return branch


def make_manifest(
    root: Path,
    branches: list[dict[str, object]],
    scope: str = "complete-upstream-release",
) -> Path:
    archive = root / "raw" / "bscv.tar.gz"
    archive.parent.mkdir()
    archive.write_bytes(b"sealed-raw")
    for branch in branches:
        branch["archive"] = "bscv.tar.gz"
    manifest = {
        "schema_version": "task357-raw-source-manifest/1",
        "inventory_scope": scope,
        "archives": [
            {
                "path": "bscv.tar.gz",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/task357/bscv.tar.gz",
                "bytes": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
        ],
        "branches": branches,
    }
    path = root / "source-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class PipelineTests(unittest.TestCase):
    def test_inventory_covers_multiple_upstream_branches_without_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            first = make_branch(
                root / "extracted",
                "YouTube-VOS&DAVIS/train_144096",
                {f"video-{index:03d}": 2 for index in range(60)},
                masks="masks",
                motion_vectors=False,
                index_file=False,
            )
            first.update(
                {"id": "youtube-vos-davis/train_144096", "split": "train_144096"}
            )
            second = make_branch(
                root / "extracted",
                "DAVIS",
                {"zebra": 3, "bear": 2},
                masks="GT_masks",
                motion_vectors=True,
                index_file=True,
            )
            second.update({"id": "m-gdm-davis", "split": "davis-evaluation"})
            manifest_path = make_manifest(root, [first, second])
            manifest, candidates = inventory(
                root / "extracted", root / "raw", manifest_path
            )
        self.assertEqual(manifest["inventory_scope"], "complete-upstream-release")
        self.assertEqual(len(candidates), 62)
        self.assertEqual([item.ordinal for item in candidates], list(range(62)))
        self.assertEqual(candidates[0].branch_id, "m-gdm-davis")
        self.assertEqual(candidates[0].sequence, "bear")
        self.assertEqual(candidates[-1].branch_id, "youtube-vos-davis/train_144096")

    def test_inventory_rejects_pair_count_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            branch = make_branch(
                root / "extracted",
                "DAVIS",
                {"bear": 3},
                masks="GT_masks",
                motion_vectors=True,
                index_file=True,
            )
            branch.update({"id": "m-gdm-davis", "split": "davis-evaluation"})
            manifest_path = make_manifest(root, [branch])
            (root / "extracted" / "DAVIS" / "GT_masks" / "bear" / "00002.png").unlink()
            with self.assertRaisesRegex(ValueError, "paired source count mismatch"):
                inventory(root / "extracted", root / "raw", manifest_path)

    def test_full_selection_is_uncapped_and_cannot_be_narrowed(self) -> None:
        self.assertEqual(
            select_candidate_ordinals(10_001, "full", None, None), list(range(10_001))
        )
        shards = [
            select_candidate_ordinals(10_001, "full", None, None, 8, index)
            for index in range(8)
        ]
        flattened = [value for shard in shards for value in shard]
        self.assertEqual(sorted(flattened), list(range(10_001)))
        self.assertEqual(len(flattened), 10_001)
        self.assertEqual(len(set(flattened)), 10_001)
        with self.assertRaisesRegex(ValueError, "forbids sample caps"):
            select_candidate_ordinals(10_001, "full", None, 50)
        with self.assertRaisesRegex(ValueError, "forbids sample caps"):
            select_candidate_ordinals(10_001, "full", [0, 8], None)

    def test_validation_sparse_ordinals_are_unique_and_bounded(self) -> None:
        self.assertEqual(
            select_candidate_ordinals(10, "validation", [0, 9], None), [0, 9]
        )
        self.assertEqual(select_candidate_ordinals(10, "validation", None, 2), [0, 1])
        with self.assertRaises(ValueError):
            select_candidate_ordinals(10, "validation", [1, 1], None)
        with self.assertRaises(ValueError):
            select_candidate_ordinals(10, "validation", [10], None)
        with self.assertRaises(ValueError):
            select_candidate_ordinals(10, "full", None, None, 0, 0)
        with self.assertRaises(ValueError):
            select_candidate_ordinals(10, "full", None, None, 8, 8)
        with self.assertRaises(ValueError):
            select_candidate_ordinals(10, "validation", None, None, 2, 0)

    def test_source_inventory_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            branch = make_branch(
                root / "extracted",
                "DAVIS",
                {"bear": 2},
                masks="GT_masks",
                motion_vectors=True,
                index_file=True,
            )
            branch.update({"id": "m-gdm-davis", "split": "davis-evaluation"})
            manifest_path = make_manifest(root, [branch], scope="gate-b-public-subset")
            manifest, candidates = inventory(
                root / "extracted", root / "raw", manifest_path
            )
            first = source_inventory(candidates, manifest, manifest_path)
            second = source_inventory(candidates, manifest, manifest_path)
        self.assertEqual(first, second)
        self.assertEqual(first["candidate_count"], 1)
        self.assertEqual(first["frame_count"], 2)
        self.assertEqual(first["branch_count"], 1)

    def test_fingerprint_binds_branch_and_sequence_not_commit(self) -> None:
        task = {
            "id": "Task_357",
            "name": "blind_bitstream_corrupted_video_recovery",
            "modality": "v2v",
        }
        source = {
            "dataset": "BSCV",
            "split": "train_144096",
            "sample_id": "youtube-vos-davis/train_144096/bear",
            "uri": "s3://raw",
        }
        optional = {
            "source_branch": "youtube-vos-davis/train_144096",
            "source_sequence": "bear",
        }
        self.assertEqual(
            canonical_fingerprint(task, source, optional),
            canonical_fingerprint(task, source, optional),
        )


if __name__ == "__main__":
    unittest.main()
