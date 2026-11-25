#!/usr/bin/env python3
"""Prepare the corrective Task 255 Gate B sample set.

The eight previously accepted positive media pairs are copied without
re-encoding from their immutable Validation inventory. Only the two diagnosed
no-visible-overlay scenes are rendered by the current exact commit.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from scripts.repackage_accepted_validation import (
    SOURCE_COMMIT,
    SOURCE_EVIDENCE_DIGEST,
    SOURCE_INVENTORY_SHA256,
    SOURCE_INVENTORY_URI,
    SOURCE_PUBLICATION_DIGEST,
    SOURCE_RUN_ID,
    SOURCE_TASK_TREE_SHA256,
    VALIDATION_ORDINALS as POSITIVE_ORDINALS,
    canonical_bytes,
    load_inventory,
    repackage_one,
)
from src.pipeline.config import PIPELINE_VERSION, canonical_sample_id
from src.pipeline.pipeline import generate
from src.pipeline.sample import FILES, sha256_file, validate_sample

NEGATIVE_ORDINALS = [136, 800]
VALIDATION_ORDINALS = [*POSITIVE_ORDINALS, *NEGATIVE_ORDINALS]


def output_files(directory: Path) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "size_bytes": (directory / name).stat().st_size,
            "sha256": sha256_file(directory / name),
        }
        for name in sorted(FILES)
    }


def validate_negative_record(record: dict[str, Any], commit: str) -> dict[str, Any]:
    ordinal = int(record["ordinal"])
    sample_id = canonical_sample_id(ordinal)
    destination = Path(record["destination"])
    metadata = validate_sample(destination, commit, sample_id)
    if metadata["optional"].get("no_visible_overlay") is not True:
        raise ValueError(f"negative sample sentinel is missing: {sample_id}")
    files = output_files(destination)
    if files["input_video.mp4"] != files["target_video.mp4"]:
        raise ValueError(f"negative Input/Target bytes differ: {sample_id}")
    audit = record["audit"]
    if record["status"] == "written":
        decoded = audit.get("decoded_overlay_audit", {})
        if (
            audit.get("frames_with_overlay") != 0
            or audit.get("overlay_mask_pixels") != 0
            or decoded.get("changed_pixels") != 0
            or decoded.get("overlay_mask_pixels") != 0
            or decoded.get("no_visible_overlay") is not True
            or decoded.get("outside_overlay_violations") != 0
        ):
            raise ValueError(f"negative render audit differs: {sample_id}")
    elif record["status"] != "skipped" or audit.get("resume_validation") is not True:
        raise ValueError(f"negative resume audit differs: {sample_id}")
    return {
        "ordinal": ordinal,
        "sample_id": sample_id,
        "status": record["status"],
        "lineage_class": "deterministic-no-visible-overlay-render",
        "output_files": files,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--dataroot", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    source_root = args.source_root.resolve()
    output_root = args.output_dir.resolve()
    inventory = load_inventory(args.source_inventory.resolve())
    positive_records = [
        repackage_one(
            ordinal,
            source_root=source_root,
            output_root=output_root,
            inventory=inventory,
            commit=commit,
        )
        for ordinal in POSITIVE_ORDINALS
    ]
    generated = generate(
        dataroot=args.dataroot.resolve(),
        output_root=output_root,
        commit=commit,
        ordinals=NEGATIVE_ORDINALS,
    )
    negative_records = [
        validate_negative_record(record, commit) for record in generated["records"]
    ]
    records = [*positive_records, *negative_records]
    if [record["ordinal"] for record in records] != VALIDATION_ORDINALS:
        raise ValueError("corrective Validation order drift")
    report = {
        "schema_version": "task255-corrected-validation-preparation/1",
        "pipeline_commit": commit,
        "pipeline_version": PIPELINE_VERSION,
        "positive_source": {
            "producing_commit": SOURCE_COMMIT,
            "task_tree_sha256": SOURCE_TASK_TREE_SHA256,
            "generation_run_id": SOURCE_RUN_ID,
            "evidence_digest": SOURCE_EVIDENCE_DIGEST,
            "publication_digest": SOURCE_PUBLICATION_DIGEST,
            "inventory_uri": SOURCE_INVENTORY_URI,
            "inventory_sha256": SOURCE_INVENTORY_SHA256,
        },
        "selected_count": len(records),
        "positive_media_reused_count": len(positive_records),
        "negative_no_visible_overlay_count": len(negative_records),
        "new_render_count": sum(
            record["status"] == "written" for record in negative_records
        ),
        "positive_visual_or_prompt_bytes_changed": False,
        "records": records,
    }
    payload = canonical_bytes(report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists() and args.report.read_bytes() != payload:
        raise FileExistsError(f"refusing to overwrite different report: {args.report}")
    args.report.write_bytes(payload)
    print(args.report)


if __name__ == "__main__":
    main()
