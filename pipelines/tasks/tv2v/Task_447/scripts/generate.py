#!/usr/bin/env python3
"""Generate the first N frozen Task447 candidates; explicit formal stages only."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
from core import resolve_clean_commit
from src.pipeline.config import BUCKET, GATE_B_INDICES, INVENTORY_SHA256, REGION, SLUG
from src.pipeline.inventory import load_inventory, select_indices
from src.pipeline.pipeline import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, default=Path("output"))
    p.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "source_manifests/vfx-inventory.json.gz",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--num-samples", type=int)
    g.add_argument("--sample-indices", type=lambda s: [int(i) for i in s.split(",")])
    p.add_argument("--list", action="store_true")
    p.add_argument("--profile")
    p.add_argument(
        "--native-cache", type=Path, help="local-only CRC-bound source inspection cache"
    )
    p.add_argument("--stage", choices=["local", "validation", "full"], default="local")
    p.add_argument("--expected-commit")
    p.add_argument("--generation-run-id")
    p.add_argument("--s3-prefix")
    p.add_argument("--audit-output", type=Path)
    args = p.parse_args()
    inventory = load_inventory(args.inventory)
    indices = select_indices(
        len(inventory["candidates"]), args.num_samples, args.sample_indices
    )
    if args.list:
        print(
            json.dumps(
                {
                    "count": len(indices),
                    "estimated_full_samples": 605,
                    "indices": indices,
                    "inventory_sha256": INVENTORY_SHA256,
                }
            )
        )
        return
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True
    ).strip()
    if args.expected_commit and args.expected_commit != commit:
        raise ValueError("producing commit differs")
    if args.audit_output and args.audit_output.exists():
        raise FileExistsError(args.audit_output)
    if args.stage == "local":
        if args.s3_prefix or args.generation_run_id:
            raise ValueError("local stage cannot publish or claim a formal run")
    else:
        if resolve_clean_commit(REPOSITORY) != commit:
            raise ValueError("formal producing tree is not clean")
        if args.native_cache:
            raise ValueError(
                "formal generation requires fresh version-bound source reads"
            )
        if not args.generation_run_id or not re.fullmatch(
            "[0-9a-f]{64}", args.generation_run_id
        ):
            raise ValueError("sealed run ID required")
        if not args.audit_output:
            raise ValueError("formal audit output required")
        if args.stage == "validation":
            wanted = (
                f"s3://{BUCKET}/validation/{SLUG}/runs/{args.generation_run_id}/gate-b/"
            )
            if tuple(indices) != GATE_B_INDICES:
                raise ValueError(
                    "Validation must use the frozen risk-stratified selection"
                )
        else:
            wanted = f"s3://{BUCKET}/final/taxonomy/{SLUG}/"
            if args.num_samples is not None or args.sample_indices is not None:
                raise ValueError("Full requires the complete census")
            # The trusted Owner workflow separately proves merged Gate B PASS,
            # canonical Final collision disposition and current execution authority.
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPOSITORY),
                    "merge-base",
                    "--is-ancestor",
                    commit,
                    "origin/dev",
                ],
                check=True,
            )
        if args.s3_prefix != wanted:
            raise ValueError(f"canonical destination required: {wanted}")
    client = boto3.Session(profile_name=args.profile, region_name=REGION).client("s3")
    rows = generate(
        inventory, indices, args.output_root, commit, client, args.native_cache
    )
    audit = {
        "schema_version": "task447-generation-audit/1",
        "stage": args.stage,
        "producing_commit": commit,
        "generation_run_id": args.generation_run_id,
        "inventory_sha256": INVENTORY_SHA256,
        "samples": rows,
        "sample_count": len(rows),
        "estimated_full_samples": 605,
        "full_admission": "runtime fail-closed; no unreported dropping",
        "payload_object_count": 4 * len(rows),
        "payload_bytes": sum(
            p.stat().st_size
            for row in rows
            for p in (args.output_root / row["sample_id"]).iterdir()
        ),
    }
    if args.s3_prefix:
        from src.pipeline.publish import publish_sample_s3

        prefix = args.s3_prefix.removeprefix(f"s3://{BUCKET}/")
        audit["objects"] = [
            record
            for row in rows
            for record in publish_sample_s3(
                client,
                args.output_root / row["sample_id"],
                bucket=BUCKET,
                prefix=prefix,
            )
        ]
    text = json.dumps(audit, indent=2) + "\n"
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("x") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
