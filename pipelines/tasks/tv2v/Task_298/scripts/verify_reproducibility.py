#!/usr/bin/env python3
"""Verify complete resume/no-overwrite and fresh byte-identical reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

TASK = "Task_298_droid_language_conditioned_robot_task_completion"
SAMPLE_PATTERN = re.compile(rf"{TASK}_[0-9]{{9}}")
REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

from core import resolve_clean_commit  # noqa: E402


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def load_inventory(path: Path, commit: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    objects = value.get("objects")
    if (
        value.get("schema") != "tv2v-output-inventory/1"
        or value.get("task_id") != "Task_298"
        or value.get("pipeline_commit") != commit
        or not isinstance(objects, list)
        or value.get("payload_object_count") != len(objects)
        or value.get("payload_object_count") != 4 * value.get("sample_count", -1)
        or value.get("payload_bytes")
        != sum(int(item["bytes"]) for item in objects)
    ):
        raise ValueError(f"output_inventory_invalid:{path}")
    paths = [item.get("path") for item in objects]
    if len(paths) != len(set(paths)) or paths != sorted(paths):
        raise ValueError(f"output_inventory_path_order_invalid:{path}")
    grouped: dict[str, set[str]] = {}
    for item in objects:
        if (
            set(item) != {"path", "bytes", "sha256"}
            or not isinstance(item["bytes"], int)
            or item["bytes"] < 1
            or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
        ):
            raise ValueError(f"output_inventory_object_invalid:{path}")
        parts = item["path"].split("/")
        if len(parts) != 2 or not SAMPLE_PATTERN.fullmatch(parts[0]):
            raise ValueError(f"output_inventory_sample_path_invalid:{path}")
        grouped.setdefault(parts[0], set()).add(parts[1])
    if len(grouped) != value["sample_count"] or any(
        files != REQUIRED_FILES for files in grouped.values()
    ):
        raise ValueError(f"output_inventory_four_file_contract_invalid:{path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--primary-inventory", required=True, type=Path)
    parser.add_argument("--post-resume-inventory", required=True, type=Path)
    parser.add_argument("--resume-report", required=True, type=Path)
    parser.add_argument("--reproduction-inventory", required=True, type=Path)
    parser.add_argument("--verified-at-utc")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite reproducibility audit: {args.output}")
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("pipeline_commit_invalid")
    if not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id):
        raise ValueError("generation_run_id_invalid")
    if resolve_clean_commit(REPOSITORY_ROOT) != args.pipeline_commit:
        raise RuntimeError("live clean checkout differs from pipeline_commit")

    primary = load_inventory(args.primary_inventory, args.pipeline_commit)
    post_resume = load_inventory(args.post_resume_inventory, args.pipeline_commit)
    reproduction = load_inventory(args.reproduction_inventory, args.pipeline_commit)
    if primary != post_resume:
        raise RuntimeError("resume_changed_complete_payload_inventory")
    if primary != reproduction:
        raise RuntimeError("fresh_reproduction_not_byte_identical")

    resume = json.loads(args.resume_report.read_text(encoding="utf-8"))
    results = resume.get("results")
    expected_sample_ids = {
        item["path"].split("/", 1)[0] for item in primary["objects"]
    }
    if (
        resume.get("schema") != "task298-generation-report/1"
        or resume.get("pipeline_commit") != args.pipeline_commit
        or resume.get("failure_count") != 0
        or resume.get("generated_or_resumed") != primary["sample_count"]
        or not isinstance(results, list)
        or len(results) != primary["sample_count"]
        or any(result.get("status") != "resume-skip" for result in results)
        or {result.get("sample_id") for result in results} != expected_sample_ids
    ):
        raise RuntimeError("resume_report_not_complete_zero_write")

    hash_list = [
        {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
        for item in primary["objects"]
    ]
    value = {
        "schema": "task298-reproducibility-audit/4",
        "pipeline_commit": args.pipeline_commit,
        "generation_run_id": args.generation_run_id,
        "sample_count": primary["sample_count"],
        "payload_object_count": primary["payload_object_count"],
        "payload_bytes": primary["payload_bytes"],
        "resume_skipped": primary["sample_count"],
        "no_overwrite_verified": True,
        "clean_checkout_verified": True,
        "fresh_reproduction_generated": primary["sample_count"],
        "fresh_reproduction_failure_count": 0,
        "equivalence": "byte-identical",
        "complete_payload_hash_list_sha256": hashlib.sha256(
            canonical_json(hash_list)
        ).hexdigest(),
        "verified_at_utc": args.verified_at_utc
        or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
