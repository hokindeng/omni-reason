#!/usr/bin/env python3
"""Generate pure TV2V heatmaps on EC2; no S3 writes in this entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.pipeline import make_sample
from src.pipeline.source import CONFIG, NativeSource, select_records, select_validation
from src.pipeline.storage import (
    atomic_create,
    clean_identity,
    json_bytes,
    publish_directory,
    sha256,
    verify_resume,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.environ.get("TASK574_RAW_DIR", "/opt/task574/raw")),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            os.environ.get(
                "TASK574_OUTPUT_DIR", "/opt/task574/runs/monocular-world-heatmap"
            )
        ),
    )
    parser.add_argument("--selection", choices=["validation", "all"], default="all")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--census-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        parser.error("--num-samples must be positive")
    if args.selection == "validation" and args.num_samples is not None:
        parser.error("validation has a fixed ten-sample selection")
    manifest_path = TASK_ROOT / "source_inventory.json"
    manifest = json.loads(manifest_path.read_text())
    identity = clean_identity(TASK_ROOT)
    source = NativeSource(args.raw_dir, manifest)
    try:
        if args.census_only:
            print(
                json.dumps(
                    {
                        "source_candidate_count": len(source.candidate_records),
                        "eligible_candidate_count": len(source.records),
                        "candidates": source.records,
                        "formal_selection": select_validation(source.records),
                    },
                    indent=2,
                )
            )
            return
        if args.output.is_symlink():
            raise ValueError("output must not be a symlink")
        output = args.output.resolve()
        selected = select_records(source.records, args.selection, args.num_samples)
        run_identity = {
            "schema": "task574-tv2v-execution/1",
            "code": identity,
            "source_inventory_sha256": sha256(manifest_path),
            "dependency_lock_sha256": sha256(TASK_ROOT / "requirements.txt"),
            "config": CONFIG,
            "output_directory": str(output),
            "selection": args.selection,
        }
        if args.plan_only:
            print(
                json.dumps(
                    {
                        "run_identity": run_identity,
                        "sample_ids": [r["sample_id"] for r in selected],
                    },
                    indent=2,
                )
            )
            return
        output.mkdir(parents=True, exist_ok=True)
        registration = output / "execution-registration.json"
        if registration.exists():
            if json.loads(registration.read_text()) != run_identity:
                raise ValueError("existing run identity differs")
        else:
            atomic_create(registration, json_bytes(run_identity))
        samples = output / "samples"
        receipts = output / "receipts"
        samples.mkdir(exist_ok=True)
        receipts.mkdir(exist_ok=True)
        results = []
        for candidate in selected:
            name = candidate["sample_id"]
            destination = samples / name
            receipt = receipts / (name + ".json")
            if destination.exists():
                result = verify_resume(
                    destination, receipt, run_identity, identity["commit"]
                )
                action = "verified-resume-zero-write"
            else:
                if receipt.exists():
                    raise ValueError("orphaned immutable receipt")
                staging_parent = Path(tempfile.mkdtemp(prefix=".staging-", dir=output))
                staging = staging_parent / name
                result = make_sample(source, candidate, staging, identity)
                result["run_identity"] = run_identity
                publish_directory(staging, destination)
                atomic_create(receipt, json_bytes(result))
                action = "created-and-fully-audited"
            results.append(result)
            print(
                json.dumps(
                    {
                        "sample_id": name,
                        "action": action,
                        "completed": len(results),
                        "selected": len(selected),
                    }
                ),
                flush=True,
            )
        report = {
            "schema": "task574-tv2v-generation-audit/1",
            "run_identity": run_identity,
            "source_candidate_count": len(source.candidate_records),
            "eligible_candidate_count": len(source.records),
            "excluded_candidate_count": len(source.candidate_records)
            - len(source.records),
            "sample_count": len(results),
            "payload_object_count": sum(len(x["objects"]) for x in results),
            "samples": results,
            "human_decision": None,
        }
        data = json_bytes(report)
        audit = output / (
            "audit.json"
            if args.selection == "validation"
            else f"audit-first-{len(results)}.json"
        )
        if audit.exists():
            if audit.read_bytes() != data:
                raise ValueError("existing audit differs")
        else:
            atomic_create(audit, data)
    finally:
        source.close()


if __name__ == "__main__":
    import fcntl
    import os
    import tempfile

    lock_path = Path(os.environ.get(
        "TASK574_GENERATION_LOCK",
        str(Path(tempfile.gettempdir()) / "task574-generation.lock"),
    ))
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
