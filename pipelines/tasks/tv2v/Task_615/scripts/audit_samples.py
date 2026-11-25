#!/usr/bin/env python3
"""Deep-audit Task 615 samples against the frozen census and gamma equations."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import sha256_file, validate_sample
from src.pipeline.config import DEFAULT_CONFIG, TASK_ID, TASK_NAME, prompt_for_variant
from src.pipeline.pipeline import (
    PipelineError,
    bind_census_to_source_inventory,
    load_census,
)
from src.pipeline.source import SourceError, validate_source_inventory
from src.pipeline.transform import TransformError, audit_gamma_pair


def write_json_create_only(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except Exception:
        path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", required=True, type=Path)
    parser.add_argument("--sample-root", required=True, type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--require-complete-primary", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        census = load_census(args.census, formal=args.formal, config=DEFAULT_CONFIG)
        census_sha256 = sha256_file(args.census)
        source_inventory_sha256 = None
        if args.source_inventory is not None:
            source_inventory = json.loads(
                args.source_inventory.read_text(encoding="utf-8")
            )
            validate_source_inventory(
                source_inventory, require_immutable_s3=args.formal
            )
            bind_census_to_source_inventory(census, source_inventory)
            source_inventory_sha256 = source_inventory["source_inventory_sha256"]
        elif args.formal:
            raise PipelineError("formal audit requires --source-inventory")
        rows = {
            row["sample_id"]: row
            for row in census["candidates"][: DEFAULT_CONFIG.primary_count]
        }
        directories = sorted(
            path for path in args.sample_root.iterdir() if path.is_dir()
        )
        if args.expected_count is not None and len(directories) != args.expected_count:
            raise PipelineError(
                f"sample count mismatch: {len(directories)} != {args.expected_count}"
            )
        if (
            args.require_complete_primary
            and len(directories) != DEFAULT_CONFIG.primary_count
        ):
            raise PipelineError("complete-primary audit requires exactly 6,000 samples")
        variants: Counter[str] = Counter()
        splits: Counter[str] = Counter()
        collections: Counter[str] = Counter()
        direct_mae_min = float("inf")
        direct_mae_max = 0.0
        formula_mae_max = 0.0
        audited_ids: list[str] = []
        for directory in directories:
            row = rows.get(directory.name)
            if row is None:
                raise PipelineError(f"unexpected sample directory: {directory.name}")
            metadata = validate_sample(
                directory,
                expected_commit=args.expected_commit,
                expected_sample_id=directory.name,
                ffprobe=args.ffprobe,
            )
            if metadata["task"] != {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": "v2v",
            }:
                raise PipelineError(f"task mismatch: {directory.name}")
            if (directory / "prompt.txt").read_text(
                encoding="utf-8"
            ) != prompt_for_variant(row["variant"]):
                raise PipelineError(f"Prompt mismatch: {directory.name}")
            optional = metadata["optional"]
            if (
                optional.get("selection", {}).get("key") != row["selection_key"]
                or optional.get("selection", {}).get("ordinal") != row["ordinal"]
                or optional.get("selection", {}).get("source_rank")
                != row["source_rank"]
                or optional.get("selection", {}).get("census_sha256") != census_sha256
                or optional.get("selection", {}).get("source_inventory_sha256")
                != source_inventory_sha256
                or optional.get("corruption", {}).get("variant") != row["variant"]
                or optional.get("source_archive") != row["archive"]
                or optional.get("source_member") != row["member"]
            ):
                raise PipelineError(f"Metadata/census mismatch: {directory.name}")
            observed = audit_gamma_pair(
                directory / "input_video.mp4",
                directory / "target_video.mp4",
                variant=row["variant"],
                ffmpeg=args.ffmpeg,
            )
            if observed != optional.get("gamma_audit"):
                raise PipelineError(f"stored gamma audit mismatch: {directory.name}")
            variants[row["variant"]] += 1
            splits[row["split"]] += 1
            collections[row["source_collection"]] += 1
            direct_mae_min = min(
                direct_mae_min, observed["input_target_rgb_mae"]
            )
            direct_mae_max = max(
                direct_mae_max, observed["input_target_rgb_mae"]
            )
            formula_mae_max = max(formula_mae_max, observed["transform_formula_mae"])
            audited_ids.append(directory.name)
        if args.require_complete_primary and audited_ids != list(rows):
            raise PipelineError(
                "complete-primary sample IDs are not continuous and ordered"
            )
        report = {
            "schema": "task-615-sample-audit/1",
            "task": f"{TASK_ID}_{TASK_NAME}",
            "expected_commit": args.expected_commit,
            "census_sha256": census_sha256,
            "source_inventory_sha256": source_inventory_sha256,
            "sample_count": len(audited_ids),
            "audited_ordinals": [int(rows[sample_id]["ordinal"]) for sample_id in audited_ids],
            "first_sample_id": audited_ids[0] if audited_ids else None,
            "last_sample_id": audited_ids[-1] if audited_ids else None,
            "variants": dict(sorted(variants.items())),
            "splits": dict(sorted(splits.items())),
            "source_collections": dict(sorted(collections.items())),
            "minimum_input_target_rgb_mae": (
                round(direct_mae_min, 6) if audited_ids else None
            ),
            "maximum_input_target_rgb_mae": (
                round(direct_mae_max, 6) if audited_ids else None
            ),
            "maximum_transform_formula_mae": (
                round(formula_mae_max, 6) if audited_ids else None
            ),
            "valid": True,
        }
        if args.output is not None:
            write_json_create_only(args.output, report)
    except (
        OSError,
        ValueError,
        PipelineError,
        SourceError,
        TransformError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
