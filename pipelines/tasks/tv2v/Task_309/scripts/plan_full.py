#!/usr/bin/env python3
"""Seal the deterministic nine-archive Task 309 Full execution plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_ROOT_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline import PipelineConfig, Task309Pipeline, VidORSource  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_CANDIDATES,
    FINAL_S3_PREFIX,
    OFFICIAL_VIDEO_ARCHIVES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.storage import canonical_bytes  # noqa: E402


FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
ENTRYPOINT = f"{TASK_ROOT_RELATIVE}/scripts/run_full_archive.py"
WORKFLOW = "engineering-workflow/3.5.0"


def git_bytes(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
    ).stdout


def task_tree_sha256(commit: str) -> str:
    records: list[dict[str, str]] = []
    for raw in git_bytes(
        "ls-tree",
        "-r",
        "--full-tree",
        "-z",
        commit,
        "--",
        TASK_ROOT_RELATIVE,
    ).split(b"\0"):
        if not raw:
            continue
        header, path = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("Task 309 tree is empty at the generation commit")
    return hashlib.sha256(canonical_bytes(records)).hexdigest()


def build_generation_identity(
    *,
    commit: str,
    task_tree_digest: str,
    dependency_lock_sha256: str,
    raw_source_receipt_sha256: str,
    candidate_inventory_sha256: str,
    candidate_count: int,
    archive_plans: list[dict[str, Any]],
    final_output_plan_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the standard Workflow 3.5 Full identity and invocation config."""
    generation_config = {
        "formal": True,
        "raw_source_receipt_sha256": raw_source_receipt_sha256,
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "candidate_count": candidate_count,
        "archive_assignment": (
            "exact official ZIP membership; archives sorted by basename"
        ),
        "archives": archive_plans,
        "trusted_final_output_plan_sha256": final_output_plan_sha256,
        "output": {
            "s3_prefix": FINAL_S3_PREFIX + "/",
            "sample_count": candidate_count,
            "payload_object_count": candidate_count * 4,
            "source_geometry": True,
            "source_fps": True,
            "source_frame_mapping": "output fid equals source and GT fid",
            "codec": "lossless H.264 yuv444p BT.709",
            "audio": False,
        },
        "resume_validation": True,
        "no_overwrite": True,
        "bounded_disk": {
            "archive_serial": True,
            "source_member_serial": True,
            "evict_published": True,
            "evict_archive": True,
        },
    }
    arguments = [
        "--execution-plan=${FULL_EXECUTION_PLAN}",
        "--raw-source-receipt=${RAW_SOURCE_RECEIPT}",
        "--dataset-root=${VIDOR_ROOT}",
        "--archive-name=${ARCHIVE_NAME}",
        "--cache-root=${CACHE_ROOT}",
        "--output-root=${OUTPUT_ROOT}",
        "--journal-root=${JOURNAL_ROOT}",
        f"--expected-commit={commit}",
        "--apply",
        "--evict-published",
        "--evict-archive",
    ]
    identity = {
        "code_commit": commit,
        "task_tree_sha256": task_tree_digest,
        "dependency_lock_sha256": dependency_lock_sha256,
        "container_image_digest": None,
        "source_inventory_sha256": raw_source_receipt_sha256,
        "entrypoint": ENTRYPOINT,
        "arguments": arguments,
        "config_sha256": hashlib.sha256(
            canonical_bytes(generation_config)
        ).hexdigest(),
        "seed": None,
        "order": (
            "official video archives sorted by basename; admitted samples in "
            "strictly ascending continuous candidate ordinal order"
        ),
    }
    return identity, generation_config


def load_raw_receipt(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.get("receipt_sha256")
    payload = dict(document)
    payload.pop("receipt_sha256", None)
    if (
        document.get("schema") != "task309-raw-source-receipt/1"
        or document.get("status") != "PASS"
        or document.get("scope_complete") is not True
        or document.get("object_count") != 11
        or not isinstance(claimed, str)
        or hashlib.sha256(canonical_bytes(payload)).hexdigest() != claimed
    ):
        raise ValueError("Raw source receipt is incomplete or has an invalid digest")
    return document


def load_final_plan(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        document.get("task_id") != TASK_ID
        or document.get("task_name") != TASK_NAME
        or document.get("canonical_s3_prefix") != FINAL_S3_PREFIX + "/"
        or document.get("existing_object_count") != 0
        or document.get("validated_resume") is not False
        or document.get("disposition") != "EMPTY_CANONICAL_PREFIX"
        or document.get("standard_write_allowed") is not True
        or document.get("alternate_final_prefix_allowed") is not False
        or document.get("generation_run_id_in_final_prefix_allowed") is not False
    ):
        raise ValueError("Trusted Final planner did not admit an empty canonical prefix")
    return document


def write_exact(path: Path, document: dict[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite a different Full plan: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--raw-source-receipt", type=Path, required=True)
    parser.add_argument("--final-output-plan", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not FULL_SHA.fullmatch(args.expected_commit):
        raise ValueError("expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("Clean checkout HEAD differs from expected-commit")
    ancestor = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "merge-base",
            "--is-ancestor",
            commit,
            "origin/dev",
        ]
    )
    if ancestor.returncode != 0:
        raise ValueError("Pipeline Full generation commit is not contained in origin/dev")
    raw = load_raw_receipt(args.raw_source_receipt.resolve())
    final_plan = load_final_plan(args.final_output_plan.resolve())
    archive_names = tuple(sorted(OFFICIAL_VIDEO_ARCHIVES))
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.dataset_root.resolve() / ".plan-output-unused",
        repository_root=REPOSITORY_ROOT,
        video_archive_names=archive_names,
        raw_source_receipt=args.raw_source_receipt.resolve(),
        formal=True,
    )
    source = VidORSource(config.dataset_root)
    pipeline = Task309Pipeline(config, source)
    candidates = pipeline.candidates()
    inventory = source.inventory_report()
    by_archive: dict[str, list[Any]] = {name: [] for name in archive_names}
    for candidate in candidates:
        archive_name = pipeline.archive_by_member.get(candidate.video_archive_member)
        if archive_name is None:
            raise ValueError(f"No official video archive contains {candidate.source_sample_id}")
        by_archive[archive_name].append(candidate)
    if sum(len(items) for items in by_archive.values()) != EXPECTED_CANDIDATES:
        raise ValueError("Full archive assignment does not cover every candidate")
    archive_plans = []
    for archive_name in archive_names:
        selected = sorted(by_archive[archive_name], key=lambda item: item.ordinal)
        if not selected:
            raise ValueError(f"Official video archive has no Task 309 candidates: {archive_name}")
        ordinals = [item.ordinal for item in selected]
        sample_ids = [item.sample_id for item in selected]
        manifest_path = config.dataset_root / "manifests" / f"{archive_name}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        archive_plans.append(
            {
                "archive_name": archive_name,
                "archive_sha256": manifest["archive_sha256"],
                "archive_manifest_sha256": manifest["manifest_sha256"],
                "archive_member_count": manifest["member_count"],
                "sample_count": len(selected),
                "first_ordinal": ordinals[0],
                "last_ordinal": ordinals[-1],
                "candidate_ordinals_sha256": hashlib.sha256(
                    canonical_bytes(ordinals)
                ).hexdigest(),
                "sample_ids_sha256": hashlib.sha256(
                    canonical_bytes(sample_ids)
                ).hexdigest(),
            }
        )
    requirements_path = f"{TASK_ROOT_RELATIVE}/requirements.txt"
    requirements_sha256 = hashlib.sha256(
        git_bytes("show", f"{commit}:{requirements_path}")
    ).hexdigest()
    observed_task_tree_sha256 = task_tree_sha256(commit)
    generation_identity, generation_config = build_generation_identity(
        commit=commit,
        task_tree_digest=observed_task_tree_sha256,
        dependency_lock_sha256=requirements_sha256,
        raw_source_receipt_sha256=raw["receipt_sha256"],
        candidate_inventory_sha256=inventory["inventory_sha256"],
        candidate_count=len(candidates),
        archive_plans=archive_plans,
        final_output_plan_sha256=hashlib.sha256(
            canonical_bytes(final_plan)
        ).hexdigest(),
    )
    plan: dict[str, Any] = {
        "schema": "task309-full-execution-plan/1",
        "workflow": WORKFLOW,
        "status": "PLANNED",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "generation_commit": commit,
        "task_tree_sha256": observed_task_tree_sha256,
        "dependency_lock_path": requirements_path,
        "dependency_lock_sha256": requirements_sha256,
        "raw_source_receipt_sha256": raw["receipt_sha256"],
        "candidate_inventory_sha256": inventory["inventory_sha256"],
        "candidate_count": len(candidates),
        "sample_count": len(candidates),
        "payload_object_count": len(candidates) * 4,
        "canonical_final_prefix": FINAL_S3_PREFIX + "/",
        "trusted_final_output_plan": final_plan,
        "entrypoint": ENTRYPOINT,
        "archive_assignment": "exact official ZIP membership; archives sorted by basename",
        "archive_count": len(archive_plans),
        "archives": archive_plans,
        "generation_identity": generation_identity,
        "generation_config": generation_config,
    }
    plan["generation_run_id"] = hashlib.sha256(
        canonical_bytes(generation_identity)
    ).hexdigest()
    plan["plan_sha256"] = hashlib.sha256(canonical_bytes(plan)).hexdigest()
    write_exact(args.output.resolve(), plan)
    print(
        json.dumps(
            {
                "status": "PLANNED",
                "generation_run_id": plan["generation_run_id"],
                "plan_sha256": plan["plan_sha256"],
                "sample_count": plan["sample_count"],
                "payload_object_count": plan["payload_object_count"],
                "archive_count": plan["archive_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
