#!/usr/bin/env python3
"""Repackage accepted Task 255 Gate B bytes with canonical sample IDs.

This entry point never renders or re-encodes media. It verifies the immutable,
versioned v0.4.0 Validation inventory, copies Input/Prompt/Target bytes exactly,
and writes canonical Metadata 1.2 bound to the clean current producing commit.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from src.pipeline.config import (
    MODALITY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
)
from src.pipeline.sample import FILES, probe_video, sha256_file, validate_sample

SOURCE_COMMIT = "c10b4197e6130b63a7e7213e1a268bba68ae7aac"
SOURCE_TASK_TREE_SHA256 = "4ce2e1d99390550da61dc6c8fea010e16beb00c640277c4e9452be1acbc5169c"
SOURCE_PIPELINE_VERSION = "0.4.0"
SOURCE_RUN_ID = "63548099926cc71c191f232025186d741866dfcceaa808d2724e1378d2751ac8"
SOURCE_EVIDENCE_DIGEST = "a3ceda1503417f52d249223501132ea236857361d36afa5b278a9604fb4de910"
SOURCE_PUBLICATION_DIGEST = (
    "3dc50f105f70741aa875b553b2a88f076f0e3719e8a050e2a44788cd62b418b7"
)
SOURCE_INVENTORY_SHA256 = (
    "2aef214d65a00e7f853d1b1b0504c8abf05c6c96d4b7586d07e81f871f208201"
)
SOURCE_INVENTORY_URI = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_255_vehicle_motion_state_annotation/runs/"
    f"{SOURCE_RUN_ID}/gate-b/_evidence/output-inventory.json"
    "?versionId=7evTGUC9U1UAIl3PYQPBqFL9lxTKdB4k"
)
SOURCE_PREFIX = (
    "validation/Task_255_vehicle_motion_state_annotation/runs/"
    f"{SOURCE_RUN_ID}/gate-b/"
)
VALIDATION_ORDINALS = [0, 50, 79, 371, 413, 700, 762, 805]
SOURCE_SAMPLE_IDS = {
    0: "task255_scene-0001",
    50: "task255_scene-0053",
    79: "task255_scene-0097",
    371: "task255_scene-0457",
    413: "task255_scene-0523",
    700: "task255_scene-0914",
    762: "task255_scene-1004",
    805: "task255_scene-1065",
}


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def canonical_metadata(
    source_metadata: dict[str, Any], sample_id: str, commit: str
) -> dict[str, Any]:
    metadata = json.loads(json.dumps(source_metadata))
    source_fingerprint = metadata["identity"]["sample_fingerprint"]
    if compute_sample_fingerprint(metadata) != source_fingerprint:
        raise ValueError("accepted source fingerprint is invalid")
    metadata["sample_id"] = sample_id
    metadata["pipeline"] = {
        "name": PIPELINE_NAME,
        "version": PIPELINE_VERSION,
        "commit": commit,
    }
    if compute_sample_fingerprint(metadata) != source_fingerprint:
        raise ValueError("identifier repackage changed the sample fingerprint")
    return metadata


def load_inventory(path: Path) -> dict[str, dict[str, Any]]:
    if sha256_file(path) != SOURCE_INVENTORY_SHA256:
        raise ValueError("accepted Validation inventory identity drift")
    inventory = json.loads(path.read_text(encoding="utf-8"))
    expected_header = {
        "schema_version": "task255-output-inventory/1",
        "generation_run_id": SOURCE_RUN_ID,
        "generation_commit": SOURCE_COMMIT,
        "s3_prefix": f"s3://__OMNI_TV2V_BUCKET__/{SOURCE_PREFIX}",
        "sample_count": 8,
        "payload_object_count": 32,
        "payload_bytes": 1_813_370_293,
    }
    if any(inventory.get(key) != value for key, value in expected_header.items()):
        raise ValueError("accepted Validation inventory header drift")
    expected_relative = {
        f"{sample_id}/{name}"
        for sample_id in SOURCE_SAMPLE_IDS.values()
        for name in FILES
    }
    indexed: dict[str, dict[str, Any]] = {}
    for record in inventory.get("objects", []):
        key = record.get("key")
        if not isinstance(key, str) or not key.startswith(SOURCE_PREFIX):
            raise ValueError("accepted Validation object key drift")
        relative = key.removeprefix(SOURCE_PREFIX)
        if (
            relative in indexed
            or not isinstance(record.get("version_id"), str)
            or not record["version_id"]
            or not isinstance(record.get("size_bytes"), int)
            or record["size_bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError("accepted Validation inventory object drift")
        indexed[relative] = record
    if set(indexed) != expected_relative:
        raise ValueError("accepted Validation inventory payload set drift")
    return indexed


def file_records(
    directory: Path, sample_id: str, inventory: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != FILES:
        raise ValueError(f"accepted sample violates the four-file contract: {directory}")
    records = {}
    for name in sorted(FILES):
        path = directory / name
        expected = inventory[f"{sample_id}/{name}"]
        observed = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        if observed != {
            "size_bytes": expected["size_bytes"],
            "sha256": expected["sha256"],
        }:
            raise ValueError(f"accepted Validation byte drift: {path}")
        records[name] = {
            **observed,
            "source_key": expected["key"],
            "source_version_id": expected["version_id"],
        }
    return records


def validate_source_sample(
    directory: Path, sample_id: str, inventory: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    records = file_records(directory, sample_id, inventory)
    if (directory / "prompt.txt").read_bytes() != (PROMPT + "\n").encode("utf-8"):
        raise ValueError("accepted Validation Prompt drift")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=SOURCE_COMMIT,
        require_1_2=True,
    )
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": MODALITY,
    }:
        raise ValueError("accepted Validation task identity drift")
    if metadata["source"]["uri"] != RAW_PREFIX:
        raise ValueError("accepted Validation Raw identity drift")
    if metadata["pipeline"] != {
        "name": PIPELINE_NAME,
        "version": SOURCE_PIPELINE_VERSION,
        "commit": SOURCE_COMMIT,
    }:
        raise ValueError("accepted Validation pipeline identity drift")
    for role in ("input", "target"):
        if probe_video(directory / f"{role}_video.mp4") != metadata["media"][role]:
            raise ValueError(f"accepted Validation {role} media/Metadata drift")
    return metadata, records


def repackage_one(
    ordinal: int,
    *,
    source_root: Path,
    output_root: Path,
    inventory: dict[str, dict[str, Any]],
    commit: str,
) -> dict[str, Any]:
    source_id = SOURCE_SAMPLE_IDS[ordinal]
    sample_id = canonical_sample_id(ordinal)
    source = source_root / source_id
    source_metadata, source_files = validate_source_sample(source, source_id, inventory)
    destination = output_root / sample_id
    status = "written"
    if destination.exists():
        output_metadata = validate_sample(destination, commit, sample_id)
        status = "skipped"
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root))
        try:
            for name in ("input_video.mp4", "prompt.txt", "target_video.mp4"):
                shutil.copy2(source / name, temporary / name)
            output_metadata = canonical_metadata(source_metadata, sample_id, commit)
            (temporary / "metadata.json").write_bytes(canonical_bytes(output_metadata))
            validate_sample(temporary, commit, sample_id)
            os.rename(temporary, destination)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    output_files = {
        name: {
            "size_bytes": (destination / name).stat().st_size,
            "sha256": sha256_file(destination / name),
        }
        for name in sorted(FILES)
    }
    for name in ("input_video.mp4", "prompt.txt", "target_video.mp4"):
        if output_files[name] != {
            key: source_files[name][key] for key in ("size_bytes", "sha256")
        }:
            raise ValueError(f"identifier repackage changed accepted bytes: {destination}")
    if output_files["metadata.json"]["sha256"] == source_files["metadata.json"]["sha256"]:
        raise ValueError("identifier repackage did not change Metadata")
    if output_metadata["identity"] != source_metadata["identity"]:
        raise ValueError("identifier repackage changed the sample fingerprint")
    return {
        "ordinal": ordinal,
        "source_sample_id": source_id,
        "sample_id": sample_id,
        "status": status,
        "lineage_class": "canonical-identifier-metadata-repackage",
        "source_files": source_files,
        "output_files": output_files,
        "sample_fingerprint": output_metadata["identity"]["sample_fingerprint"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    inventory = load_inventory(args.source_inventory.resolve())
    records = [
        repackage_one(
            ordinal,
            source_root=args.source_root.resolve(),
            output_root=args.output_dir.resolve(),
            inventory=inventory,
            commit=commit,
        )
        for ordinal in VALIDATION_ORDINALS
    ]
    report = {
        "schema_version": "task255-accepted-validation-repackage/1",
        "pipeline_commit": commit,
        "pipeline_version": PIPELINE_VERSION,
        "source": {
            "producing_commit": SOURCE_COMMIT,
            "task_tree_sha256": SOURCE_TASK_TREE_SHA256,
            "generation_run_id": SOURCE_RUN_ID,
            "evidence_digest": SOURCE_EVIDENCE_DIGEST,
            "publication_digest": SOURCE_PUBLICATION_DIGEST,
            "inventory_uri": SOURCE_INVENTORY_URI,
            "inventory_sha256": SOURCE_INVENTORY_SHA256,
        },
        "selected_count": len(records),
        "records": records,
        "visual_or_prompt_bytes_changed": False,
        "metadata_repackaged": True,
        "new_render_count": 0,
    }
    payload = canonical_bytes(report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists() and args.report.read_bytes() != payload:
        raise FileExistsError(f"refusing to overwrite different report: {args.report}")
    args.report.write_bytes(payload)
    print(args.report)


if __name__ == "__main__":
    main()
