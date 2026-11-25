#!/usr/bin/env python3
"""Consolidate the complete BSCV archive census into a Full runtime manifest.

This is a preparation tool only.  It never extracts Raw objects and never writes
Validation or Final media.  The emitted source manifest is accepted by the
merged Task 357 inventory code after the runtime materializer has created the
declared extraction roots and GT symlinks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SCHEMA = "task357-raw-source-manifest/1"
SCOPE = "complete-upstream-release"
SHARD_SCHEMA = "task357-bscv-archive-inventory-shard/1"
SOURCE_MANIFEST_SHA256 = (
    "648961ecf959110d742cf4830351e83e5c47842a7b644325ffc5ca4502a6abf2"
)
SOURCE_RECEIPT_SHA256 = (
    "af94863c6193df26853b28ebd38ccce10474d541f2dee983f9fe87016f9e6007"
)
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_357_blind_bitstream_corrupted_video_recovery_data-pipeline/"
    "BSCV_Dataset/"
)


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _role(group: dict[str, Any], role: str) -> dict[str, Any]:
    roots = group.get("role_roots")
    if not isinstance(roots, dict) or len(roots) != 1:
        raise ValueError(f"{group.get('group_id')}: expected exactly one role root")
    roles = next(iter(roots.values())).get("roles", {})
    value = roles.get(role)
    if not isinstance(value, dict):
        raise ValueError(f"{group.get('group_id')}: missing {role}")
    return value


def _assert_same_sequences(
    left: dict[str, Any], right: dict[str, Any], label: str
) -> None:
    left_sequences = left.get("sequences")
    right_sequences = right.get("sequences")
    def frame_census(sequences: Any) -> dict[str, tuple[int, int, int]]:
        if not isinstance(sequences, dict):
            raise ValueError(f"missing sequence census: {label}")
        return {
            sequence: (
                int(record["numbered_frame_count"]),
                int(record["numbered_min"]),
                int(record["numbered_max"]),
            )
            for sequence, record in sequences.items()
        }

    if frame_census(left_sequences) != frame_census(right_sequences):
        raise ValueError(f"sequence/frame census mismatch: {label}")


def _branch_id(group_id: str) -> tuple[str, str]:
    name = Path(group_id).name
    if name == "FHD_244096.tar.gz":
        return "fhd-244096", "fhd"
    if name == "QHD_H265.zip":
        return "qhd-h265", "qhd"
    stem = name.removesuffix(".tar.gz")
    if stem.startswith("train_"):
        return stem.replace("_", "-"), "train"
    if stem.startswith("test_"):
        return stem.replace("_", "-"), "test"
    raise ValueError(f"unrecognized archive group: {group_id}")


def build(shard_dir: Path, receipt_path: Path) -> dict[str, Any]:
    receipt = _load(receipt_path)
    if receipt.get("receipt_sha256") != SOURCE_RECEIPT_SHA256:
        raise ValueError("transfer receipt digest is not the sealed Task 357 receipt")
    if receipt.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256:
        raise ValueError("transfer receipt points at an unexpected source manifest")
    objects = receipt.get("objects")
    if not isinstance(objects, list) or len(objects) != 18:
        raise ValueError("sealed transfer receipt must contain exactly 18 objects")

    groups: list[dict[str, Any]] = []
    shard_digests: list[dict[str, str]] = []
    for path in sorted(shard_dir.glob("group-*.json"), key=lambda p: int(p.stem[6:])):
        raw = path.read_bytes()
        shard = json.loads(raw)
        if shard.get("schema_version") != SHARD_SCHEMA:
            raise ValueError(f"unexpected shard schema: {path}")
        if shard.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256:
            raise ValueError(f"source manifest mismatch: {path}")
        if shard.get("source_receipt_sha256") != SOURCE_RECEIPT_SHA256:
            raise ValueError(f"source receipt mismatch: {path}")
        values = shard.get("groups")
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError(f"each shard must contain exactly one group: {path}")
        group = values[0]
        if group.get("invalid_path_count") != 0:
            raise ValueError(f"unsafe archive member path found: {path}")
        groups.append(group)
        shard_digests.append({"file": path.name, "sha256": hashlib.sha256(raw).hexdigest()})
    if len(groups) != 16 or len({group.get("group_id") for group in groups}) != 16:
        raise ValueError("complete inventory requires 16 unique archive groups")

    by_split: dict[str, dict[str, Any]] = {}
    for group in groups:
        branch_id, split = _branch_id(group["group_id"])
        if branch_id in {"train-144096", "test-144096"}:
            by_split[split] = group
    if set(by_split) != {"train", "test"}:
        raise ValueError("canonical train/test 144096 GT branches are missing")

    branches: list[dict[str, Any]] = []
    candidate_count = 0
    frame_count = 0
    materialization: list[dict[str, Any]] = []
    for group in sorted(groups, key=lambda value: value["group_id"].encode("utf-8")):
        group_id = group["group_id"]
        branch_id, split = _branch_id(group_id)
        roots = group["role_roots"]
        root = next(iter(roots))
        bsc = _role(group, "BSC_JPEGImages")
        try:
            annotations = _role(group, "Annotations")
            mask_dir = "Annotations"
        except ValueError:
            annotations = _role(group, "masks")
            mask_dir = "masks"
        _assert_same_sequences(bsc, annotations, f"{branch_id}: BSC/Annotations")
        if branch_id in {"fhd-244096", "qhd-h265", "train-144096", "test-144096"}:
            gt = _role(group, "JPEGImages")
            _assert_same_sequences(bsc, gt, f"{branch_id}: BSC/GT")
            target_dir = "JPEGImages"
        else:
            gt = _role(by_split[split], "JPEGImages")
            _assert_same_sequences(bsc, gt, f"{branch_id}: BSC/canonical GT")
            target_dir = "GT_JPEGImages"
            canonical_root = next(iter(by_split[split]["role_roots"]))
            materialization.append(
                {
                    "branch_id": branch_id,
                    "link": f"{root}/GT_JPEGImages",
                    "target": f"{canonical_root}/JPEGImages",
                    "operation": "relative-directory-symlink-after-extraction",
                }
            )
        sequence_count = int(bsc["sequence_count"])
        branch_frame_count = int(bsc["file_count"])
        candidate_count += sequence_count
        frame_count += branch_frame_count
        physical = [
            obj["relative_path"]
            for obj in objects
            if obj["relative_path"] == group_id
            or obj["relative_path"].startswith(group_id + ".part")
        ]
        if not physical:
            raise ValueError(f"archive group absent from transfer receipt: {group_id}")
        branches.append(
            {
                "id": branch_id,
                "split": split,
                "archive": physical[0],
                "archive_parts": physical,
                "root": root,
                "input_dir": "BSC_JPEGImages",
                "target_dir": target_dir,
                "mask_dir": mask_dir,
                "expected_sequence_count": sequence_count,
                "expected_frame_count": branch_frame_count,
            }
        )

    if candidate_count != 29192 or frame_count != 4031524:
        raise ValueError(
            f"unexpected Full census: {candidate_count} candidates / {frame_count} frames"
        )
    archives = []
    for obj in objects:
        relative = obj["relative_path"]
        archives.append(
            {
                "path": relative,
                "uri": f"{RAW_PREFIX}{relative}?versionId={obj['version_id']}",
                "bytes": obj["size_bytes"],
                "sha256": obj["sha256"],
            }
        )
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA,
        "inventory_scope": SCOPE,
        "archives": archives,
        "branches": branches,
        "complete_census": {
            "archive_object_count": 18,
            "archive_group_count": 16,
            "candidate_count": candidate_count,
            "frame_count": frame_count,
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "source_receipt_sha256": SOURCE_RECEIPT_SHA256,
            "inventory_shards": shard_digests,
            "inventory_shards_sha256": _sha256(shard_digests),
        },
        "runtime_materialization": {
            "split_archives": [
                {
                    "archive": group["group_id"],
                    "parts": [
                        obj["relative_path"]
                        for obj in objects
                        if obj["relative_path"].startswith(group["group_id"] + ".part")
                    ],
                    "operation": "ordered-byte-concatenation-streamed-to-extractor",
                }
                for group in groups
                if any(
                    obj["relative_path"].startswith(group["group_id"] + ".part")
                    for obj in objects
                )
            ],
            "gt_links": materialization,
        },
    }
    manifest["complete_census"]["manifest_content_sha256"] = _sha256(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--transfer-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.shard_dir, args.transfer_receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(_canonical_json(manifest))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                **manifest["complete_census"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
