#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import GraspPipeline, PipelineConfig  # noqa: E402
from src.pipeline.config import FINAL_PREFIX, VALIDATION_PREFIX  # noqa: E402
from scripts.select_gate_b import validate_selection  # noqa: E402
from scripts.run_identity import load_registration  # noqa: E402


def parse_ordinals(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "ordinals must be comma-separated integers"
        ) from error
    if not result or min(result) <= 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("ordinals must be unique positive integers")
    return result


def validate_formal_selection_result(
    result: dict[str, object], selection: dict[str, object]
) -> None:
    samples = result.get("samples")
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValueError("formal Validation did not produce all eight selected samples")
    if result.get("excluded_count") != 0:
        raise ValueError("formal Validation excluded a frozen Gate B candidate")
    observed = {int(item["candidate_ordinal"]): item for item in samples}
    expected_records = selection["selected"]
    if set(observed) != {int(item["candidate_ordinal"]) for item in expected_records}:
        raise ValueError("formal Validation ordinal inventory differs from selection")
    fields = (
        "sequence",
        "primary_camera_index",
        "reference_camera_index",
        "reference_complementarity_score",
        "shared_visible_distractor_ycb_ids",
        "target_ycb_id",
        "target_visual_description",
        "prompt",
    )
    for expected in expected_records:
        actual = observed[int(expected["candidate_ordinal"])]
        for field in fields:
            if actual.get(field) != expected.get(field):
                raise ValueError(
                    f"formal Validation differs from selection: "
                    f"{expected['candidate_ordinal']} {field}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task_391 DexYCB grasp continuations"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--ordinals", type=parse_ordinals)
    selection.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--census", type=Path)
    parser.add_argument("--run-registration", type=Path)
    parser.add_argument(
        "--stage", choices=("local", "validation", "full"), default="local"
    )
    parser.add_argument("--generation-run-id")
    parser.add_argument("--intended-s3-prefix")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.allow_dirty:
        if args.stage != "local" or not args.pipeline_commit:
            parser.error("--allow-dirty is local-only and requires --pipeline-commit")
        commit = args.pipeline_commit
    else:
        commit = resolve_clean_commit(REPOSITORY)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        parser.error("pipeline commit must be one full lowercase SHA")

    if args.stage == "local":
        if (
            args.generation_run_id
            or args.intended_s3_prefix
            or args.census
            or args.run_registration
        ):
            parser.error("local stage does not accept formal run/S3 identity")
    elif args.stage == "validation":
        if args.allow_dirty:
            parser.error("formal generation never allows a dirty worktree")
        if args.selection_manifest is None or args.census is None:
            parser.error(
                "formal Validation requires the frozen selection and exact census"
            )
        if args.run_registration is None:
            parser.error(
                "formal Validation requires --run-registration"
            )
        if args.generation_run_id or args.intended_s3_prefix:
            parser.error(
                "Validation run ID and S3 prefix are derived from --run-registration"
            )
    else:
        if args.allow_dirty:
            parser.error("formal generation never allows a dirty worktree")
        if not args.generation_run_id or not re.fullmatch(
            r"[0-9a-f]{64}", args.generation_run_id
        ):
            parser.error("Full requires one lowercase SHA-256 generation run ID")
        if args.intended_s3_prefix != FINAL_PREFIX:
            parser.error(f"full intended S3 prefix must equal {FINAL_PREFIX}")
        if (
            args.num_samples is not None
            or args.ordinals is not None
            or args.selection_manifest is not None
            or args.census is not None
            or args.run_registration is not None
        ):
            parser.error(
                "Full requires the complete available deterministic candidate inventory"
            )

    selection_value = None
    selection_sha256 = None
    selection_file_sha256 = None
    registration_sha256 = None
    ordinals = args.ordinals
    if args.selection_manifest is not None:
        selection_bytes = args.selection_manifest.read_bytes()
        selection_value = json.loads(selection_bytes.decode("utf-8"))
        validate_selection(selection_value)
        ordinals = tuple(int(item) for item in selection_value["ordinals"])
        selection_sha256 = selection_value["selection_sha256"]
        selection_file_sha256 = hashlib.sha256(selection_bytes).hexdigest()

    generation_run_id = args.generation_run_id
    intended_s3_prefix = args.intended_s3_prefix
    if args.stage == "validation":
        if selection_value is None or args.census is None or args.run_registration is None:
            raise AssertionError("formal Validation identity inputs were not loaded")
        registration = load_registration(
            args.run_registration,
            census_path=args.census,
            selection_path=args.selection_manifest,
            expected_commit=commit,
            repository=REPOSITORY,
        )
        generation_run_id = registration["generation_run_id"]
        intended_s3_prefix = registration["validation_prefix"]
        registration_sha256 = registration["registration_sha256"]

    result = GraspPipeline(
        PipelineConfig(
            dataset_root=args.dataset_root,
            output_root=args.output_root,
            commit=commit,
            num_samples=args.num_samples,
            ordinals=ordinals,
            selection_sha256=selection_sha256,
            generation_run_id=generation_run_id,
            run_registration_sha256=registration_sha256,
        )
    ).generate()
    result.update(
        {
            "stage": args.stage,
            "generation_run_id": generation_run_id,
            "intended_s3_prefix": intended_s3_prefix,
            "gate_b_selection_sha256": selection_sha256,
            "gate_b_selection_file_sha256": selection_file_sha256,
            "gate_b_run_registration_sha256": registration_sha256,
        }
    )
    if args.stage == "validation":
        if selection_value is None:
            raise AssertionError("formal Validation selection was not loaded")
        validate_formal_selection_result(result, selection_value)
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.exists():
            if args.report.read_text(encoding="utf-8") != payload:
                raise FileExistsError("refusing to overwrite a different generation report")
        else:
            with args.report.open("x", encoding="utf-8") as handle:
                handle.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
