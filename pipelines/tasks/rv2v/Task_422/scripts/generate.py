#!/usr/bin/env python3
"""Generate or byte-verify deterministic Task 422 Validation/Full samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.sample import build_sample, sha256_file, verify_existing_sample
from src.pipeline.config import TASK_ID, TASK_NAME
from src.pipeline.inventory import select_gate_b, validate_inventory

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def _assert_clean_formal(stage: str, expected: str) -> None:
    if not FULL_SHA.fullmatch(expected):
        raise ValueError("--producing-commit must be a full lowercase SHA")
    if stage == "local":
        return
    head = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True,
    )
    if head != expected or status:
        raise ValueError("formal generation requires the exact clean producing commit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--stage", choices=("local", "validation", "full"), required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--audit-output", required=True, type=Path)
    args = parser.parse_args()
    _assert_clean_formal(args.stage, args.producing_commit)
    if args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite {args.audit_output}")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    validate_inventory(inventory)
    candidates = select_gate_b(inventory) if args.stage == "validation" else inventory["candidates"]
    if args.stage == "validation" and len(candidates) != 8:
        raise ValueError("Gate B must contain exactly eight samples")
    if args.stage == "full" and len(candidates) != 2000:
        raise ValueError("Full must cover all 2,000 candidates")
    rows = []
    for candidate in candidates:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{int(candidate['candidate_index']) + 1:09d}"
        kwargs = {
            "candidate": candidate,
            "inventory": inventory,
            "output_root": args.output_root,
            "producing_commit": args.producing_commit,
        }
        if (args.output_root / sample_id).exists():
            sample = verify_existing_sample(**kwargs)
            disposition = "verified_existing"
        else:
            sample = build_sample(source_root=args.source_root, **kwargs)
            disposition = "written"
        files = {}
        for path in sorted(row for row in sample.rglob("*") if row.is_file()):
            relative = path.relative_to(sample).as_posix()
            files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        rows.append({
            "sample_id": sample_id,
            "candidate_index": candidate["candidate_index"],
            "episode_index": candidate["episode_index"],
            "garment_stratum": candidate["garment_stratum"],
            "direction": candidate["direction"],
            "disposition": disposition,
            "files": files,
        })
    audit = {
        "schema_version": "task422-generation-audit/1",
        "stage": args.stage,
        "producing_commit": args.producing_commit,
        "source_inventory_sha256": inventory["inventory_sha256"],
        "sample_count": len(rows),
        "written": sum(row["disposition"] == "written" for row in rows),
        "verified_existing": sum(row["disposition"] == "verified_existing" for row in rows),
        "samples": rows,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    with args.audit_output.open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({key: audit[key] for key in ("stage", "sample_count", "written", "verified_existing")}))


if __name__ == "__main__":
    main()
