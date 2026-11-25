#!/usr/bin/env python3
"""Bind a Gate B run ID to clean exact source, selection, and source identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from dulwich.repo import Repo

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from scripts.eventkitchen import _verify_clean_exact_commit  # noqa: E402
from src.pipeline.contract import TASK_ID, TASK_NAME, frozen_contract, prompt_digest  # noqa: E402
from src.pipeline.identity import canonical_digest, write_json_create_only  # noqa: E402


def task_tree_sha256(repo_root: Path) -> str:
    repository = Repo.discover(str(repo_root))
    prefix = TASK_ROOT.relative_to(repo_root).as_posix().encode("utf-8") + b"/"
    records = []
    for path_bytes, entry in sorted(repository.open_index().items()):
        if not path_bytes.startswith(prefix):
            continue
        relative = path_bytes[len(prefix):].decode("utf-8")
        path = TASK_ROOT / relative
        records.append(
            {
                "path": relative,
                "mode": entry.mode,
                "git_blob": entry.sha.decode("ascii"),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    if not records:
        raise ValueError("Task tree has no tracked files")
    return canonical_digest(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--roster-preflight", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _verify_clean_exact_commit(args.repo_root, args.expected_commit)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    preflight = json.loads(args.roster_preflight.read_text(encoding="utf-8"))
    sources = [json.loads(path.read_text(encoding="utf-8")) for path in args.source_receipt]
    if len(sources) != 8 or len({row["sequence_key"] for row in sources}) != 8:
        raise ValueError("run preparation requires eight distinct source receipts")
    identity = {
        "schema": "eventkitchen-gate-b-run-identity/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "producing_commit": args.expected_commit,
        "task_tree_sha256": task_tree_sha256(args.repo_root),
        "selection_sha256": selection["selection_sha256"],
        "roster_inventory_digest": preflight["inventory_digest"],
        "source_identity_sha256": sorted(row["source_identity_sha256"] for row in sources),
        "prompt_sha256": prompt_digest(),
        "contract_sha256": canonical_digest(frozen_contract()),
    }
    run_id = canonical_digest(identity)
    report = {
        **identity,
        "generation_run_id": run_id,
        "validation_prefix": f"validation/{TASK_ID}_{TASK_NAME}/runs/{run_id}/gate-b",
        "status": "PREPARED",
    }
    report["receipt_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(run_id)


if __name__ == "__main__":
    main()
