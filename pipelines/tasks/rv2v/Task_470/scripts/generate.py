#!/usr/bin/env python3
"""Generate deterministic RV2V Metadata 1.0 five-part samples for Task 470."""

# ruff: noqa: E402 -- the standalone script adds its pipeline root before imports.

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import GenerationConfig, GoalConditionedTwoRoomsPipeline
from src.pipeline.config import (
    CANONICAL_ROUTE_SPEED,
    DATASET,
    DOOR_CENTER_Y,
    FPS,
    GATE_B_SELECTION_POLICY,
    GATE_B_SELECTION_SCHEMA,
    HISTORY_FRAMES,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MAX_TARGET_FRAMES,
    OWNER_TAG_VALUE,
    PIPELINE_VERSION,
    REFERENCE_PATH,
    RENDERER_POLICY,
    ROUTE_POLICY,
    SOURCE_REVISION,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    TASK_ID,
    TASK_NAME,
    WALL_CENTER_X,
)
from src.pipeline.inventory import load_candidate_inventory
from src.pipeline.git import resolve_clean_commit


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def sample_indices(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(result))


def digest(value: str, length: int) -> str:
    if re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is None:
        raise argparse.ArgumentTypeError(f"must be {length} lowercase hex characters")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hdf5", type=Path, required=True)
    parser.add_argument(
        "--source-inventory",
        type=Path,
        default=PIPELINE_ROOT / "verification" / "source_inventory.json",
    )
    parser.add_argument(
        "--candidate-inventory",
        type=Path,
        default=PIPELINE_ROOT / "verification" / "candidate_inventory.json.gz",
    )
    parser.add_argument("--source-provenance", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=sample_indices)
    parser.add_argument(
        "--stage", choices=("local", "validation", "full"), default="local"
    )
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--generation-run-id", type=lambda value: digest(value, 64))
    parser.add_argument("--s3-prefix")
    parser.add_argument("--defer-s3-publication", action="store_true")
    parser.add_argument("--gate-b-evidence", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--expected-commit", type=lambda value: digest(value, 40))
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def resolve_commit(stage: str, expected: str | None) -> str:
    if stage != "local":
        commit = resolve_clean_commit(REPOSITORY_ROOT)
    else:
        commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
    if expected is not None and expected != commit:
        raise ValueError(f"generation commit {commit} differs from {expected}")
    return commit


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def task_tree_sha256(commit: str) -> str:
    task_root = PIPELINE_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
    output = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "ls-tree",
            "-r",
            "--full-tree",
            "-z",
            commit,
            "--",
            task_root,
        ],
        check=True,
        capture_output=True,
    ).stdout
    records = []
    for raw in output.split(b"\0"):
        if not raw:
            continue
        header, path_bytes = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path_bytes.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("Task 470 producing tree is empty")
    return hashlib.sha256(canonical_json(records)).hexdigest()


def generation_identity(
    *, args: argparse.Namespace, commit: str, inventory, indices: tuple[int, ...]
) -> dict:
    task_root = PIPELINE_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
    arguments = [
        "--source-hdf5",
        "${SOURCE_HDF5}",
        "--source-inventory",
        f"{task_root}/verification/source_inventory.json",
        "--candidate-inventory",
        f"{task_root}/verification/candidate_inventory.json.gz",
        "--source-provenance",
        "${SOURCE_PROVENANCE}",
        "--output-root",
        "${OUTPUT_ROOT}",
    ]
    if args.stage == "validation":
        arguments.extend(
            ["--sample-indices", ",".join(str(index) for index in indices)]
        )
        selection = {
            "policy": GATE_B_SELECTION_POLICY,
            "candidate_indices": list(indices),
        }
    else:
        arguments.extend(["--gate-b-evidence", "${GATE_B_EVIDENCE}"])
        selection = {
            "policy": "complete-frozen-census",
            "candidate_count": len(indices),
        }
    arguments.extend(
        [
            "--stage",
            args.stage,
            "--generation-run-id",
            "${GENERATION_RUN_ID}",
            "--s3-prefix",
            "${S3_PREFIX}",
            "--region",
            args.region,
            "--workers",
            str(args.workers),
            "--expected-commit",
            commit,
            "--audit-output",
            "${AUDIT_OUTPUT}",
        ]
    )
    configuration = {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "dataset": DATASET,
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": inventory.source_inventory_sha256,
        "candidate_inventory_sha256": inventory.digest,
        "source_hdf5_sha256": inventory.source_hdf5_sha256,
        "stage": args.stage,
        "selection": selection,
        "media": {
            "fps": FPS,
            "input": {
                "width": INPUT_WIDTH,
                "height": INPUT_HEIGHT,
                "frames": HISTORY_FRAMES,
                "layout": "history-only",
            },
            "reference": {
                "path": REFERENCE_PATH,
                "mime_type": "image/png",
                "width": TARGET_WIDTH,
                "height": TARGET_HEIGHT,
                "semantics": "lossless-achieved-terminal-goal-state",
            },
            "target": {
                "width": TARGET_WIDTH,
                "height": TARGET_HEIGHT,
                "maximum_frames": MAX_TARGET_FRAMES,
                "length_policy": (
                    "ceil-distance-over-speed-per-leg-with-exact-waypoint-and-goal"
                ),
                "route_policy": ROUTE_POLICY,
                "renderer_policy": RENDERER_POLICY,
                "doorway_center": [WALL_CENTER_X, DOOR_CENTER_Y],
                "speed_pixels_per_frame": CANONICAL_ROUTE_SPEED,
            },
            "codec": "libx264",
            "pixel_format": "yuv420p",
            "crf": 18,
            "preset": "medium",
            "threads": 1,
        },
        "execution": {
            "workers": args.workers,
            "publication": "create-only",
            "server_side_encryption": "AES256",
            "owner_tag": OWNER_TAG_VALUE,
            "exact_version_readback": True,
            "resume": "validate-existing-then-skip",
        },
    }
    return {
        "code_commit": commit,
        "task_tree_sha256": task_tree_sha256(commit),
        "dependency_lock_sha256": file_sha256(PIPELINE_ROOT / "requirements.lock.txt"),
        "container_image_digest": None,
        "source_inventory_sha256": inventory.source_inventory_sha256,
        "entrypoint": f"{task_root}/scripts/generate.py",
        "arguments": arguments,
        "config_sha256": hashlib.sha256(canonical_json(configuration)).hexdigest(),
        "seed": None,
        "order": (
            "ascending frozen candidate index from verification/gate_b_selection.json"
            if args.stage == "validation"
            else "ascending complete frozen candidate index"
        ),
    }


def _outside_repository(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPOSITORY_ROOT.resolve())
        return False
    except ValueError:
        return True


def validate_gate_b_evidence(path: Path, *, generation_commit: str) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version": "task470-rv2v-gate-b-approval/1",
        "task_id": TASK_ID,
        "modality": "rv2v",
        "repository": "example-org/rv2v-reasoning",
        "decision": "approved",
        "merged_to_dev": True,
    }
    if any(record.get(key) != value for key, value in required.items()):
        raise ValueError("Gate B evidence is not an approved merged Task 470 review")
    reviewer = record.get("reviewer_login")
    reviewed_commit = record.get("reviewed_pipeline_commit")
    if (
        not isinstance(reviewer, str)
        or not reviewer
        or reviewer == "task-owner"
        or not isinstance(record.get("review_pr_url"), str)
        or not record["review_pr_url"].startswith(
            "https://github.com/example-org/rv2v-reasoning/pull/"
        )
        or not isinstance(reviewed_commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", reviewed_commit) is None
    ):
        raise ValueError("Gate B evidence reviewer, PR, or commit is invalid")
    ancestor = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "merge-base",
            "--is-ancestor",
            reviewed_commit,
            generation_commit,
        ]
    )
    if ancestor.returncode != 0:
        raise ValueError("Gate B reviewed commit is not an ancestor of generation HEAD")
    return record


def validate_stage(
    args: argparse.Namespace, *, commit: str, inventory
) -> tuple[str | None, str | None, dict | None]:
    if args.workers > 8:
        raise ValueError("--workers must be at most 8")
    if args.stage == "local":
        if (
            any(
                value is not None
                for value in (
                    args.generation_run_id,
                    args.s3_prefix,
                    args.gate_b_evidence,
                )
            )
            or args.defer_s3_publication
        ):
            raise ValueError("local stage does not accept formal-run arguments")
        return None, None, None
    if args.fixture_mode:
        raise ValueError("formal generation cannot use --fixture-mode")
    if args.source_provenance is None:
        raise ValueError("formal generation requires --source-provenance")
    if (
        args.generation_run_id is None
        or args.s3_prefix is None
        or args.audit_output is None
    ):
        raise ValueError(
            "formal generation requires run ID, S3 prefix, and audit output"
        )
    if not _outside_repository(args.output_root):
        raise ValueError("formal sample output must be outside the repository")
    if not _outside_repository(args.audit_output):
        raise ValueError("formal audit output must be outside the repository")

    if args.stage == "validation":
        if args.sample_indices is None or not 6 <= len(args.sample_indices) <= 8:
            raise ValueError(
                "Gate B Validation requires 6-8 explicit risk-selected indices"
            )
        if args.num_samples is not None:
            raise ValueError("Gate B Validation does not accept --num-samples")
        if not inventory.complete or not inventory.full_generation_eligible:
            raise ValueError("Gate B Validation requires the complete frozen census")
        selection_path = PIPELINE_ROOT / "verification" / "gate_b_selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        expected_indices = tuple(
            sorted(int(item["candidate_index"]) for item in selection["selected"])
        )
        if (
            selection.get("schema_version") != GATE_B_SELECTION_SCHEMA
            or selection.get("candidate_inventory_sha256") != inventory.digest
            or selection.get("selection_policy") != GATE_B_SELECTION_POLICY
            or selection.get("selected_count") != len(expected_indices)
            or args.sample_indices != expected_indices
        ):
            raise ValueError("Gate B indices differ from the frozen risk selection")
        expected_prefix = (
            f"s3://__OMNI_RV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/runs/"
            f"{args.generation_run_id}/gate-b/"
        )
        indices = args.sample_indices
        if args.gate_b_evidence is not None:
            raise ValueError("Validation must not claim Gate B approval evidence")
    else:
        if args.sample_indices is not None or args.num_samples is not None:
            raise ValueError("Full must process the complete frozen census")
        if not inventory.full_generation_eligible or not inventory.complete:
            raise ValueError("Full requires a complete eligible candidate inventory")
        expected_prefix = f"s3://__OMNI_RV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}/"
        indices = tuple(candidate.index for candidate in inventory.candidates)
        if args.gate_b_evidence is None:
            raise ValueError("Full requires --gate-b-evidence")
        validate_gate_b_evidence(
            args.gate_b_evidence.resolve(), generation_commit=commit
        )
    if args.s3_prefix != expected_prefix:
        raise ValueError(f"{args.stage} prefix must equal {expected_prefix}")
    identity = generation_identity(
        args=args,
        commit=commit,
        inventory=inventory,
        indices=indices,
    )
    computed_run_id = hashlib.sha256(canonical_json(identity)).hexdigest()
    if args.generation_run_id != computed_run_id:
        raise ValueError(f"generation run ID must equal {computed_run_id}")
    return (
        None if args.defer_s3_publication else args.s3_prefix,
        computed_run_id,
        identity,
    )


def main() -> None:
    args = parse_args()
    commit = resolve_commit(args.stage, args.expected_commit)
    inventory = load_candidate_inventory(
        args.candidate_inventory.resolve(), purpose=args.stage
    )
    publication_prefix, run_id, identity = validate_stage(
        args, commit=commit, inventory=inventory
    )
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    audit = GoalConditionedTwoRoomsPipeline(
        GenerationConfig(
            source_hdf5=args.source_hdf5.resolve(),
            source_inventory_path=args.source_inventory.resolve(),
            candidate_inventory_path=args.candidate_inventory.resolve(),
            output_root=args.output_root.resolve(),
            expected_commit=commit,
            stage=args.stage,
            num_samples=args.num_samples,
            sample_indices=args.sample_indices,
            source_provenance_path=(
                args.source_provenance.resolve() if args.source_provenance else None
            ),
            fixture_mode=args.fixture_mode,
            verify_hdf5_sha256=args.stage != "local",
            s3_prefix=publication_prefix,
            profile=args.profile,
            region=args.region,
            workers=args.workers,
        )
    ).generate()
    audit.update(
        {
            "generation_run_id": run_id,
            "generation_identity": identity,
            "declared_s3_prefix": args.s3_prefix,
            "s3_publication": "deferred"
            if args.defer_s3_publication
            else ("inline" if args.s3_prefix else "not-applicable"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("x", encoding="utf-8") as output:
            json.dump(audit, output, ensure_ascii=False, indent=2)
            output.write("\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
