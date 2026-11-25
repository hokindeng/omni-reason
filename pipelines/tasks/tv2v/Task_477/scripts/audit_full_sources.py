#!/usr/bin/env python3
"""Hash and target-blind content-QC every object in a Task_477 Full plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import ABI_PRODUCT, GLM_PRODUCT
from src.pipeline.selection import sha256_file
from src.pipeline.source_plan import validate_source_plan
from src.pipeline.source_qc import audit_abi_source, audit_glm_source

SOURCE_QC_ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError)


def hashes(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def audit_object(
    job: tuple[int, dict[str, object], str, tuple[int, ...]],
) -> tuple[int, dict[str, object]]:
    index, row, root_text, tile_indices = job
    root = Path(root_text)
    key = str(row["key"])
    path = (root / Path(key)).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"missing or unsafe Raw object: {key}")
    if path.stat().st_size != int(row["size"]):
        raise ValueError(f"Raw size mismatch: {key}")
    digest, etag = hashes(path)
    if etag != row["etag"]:
        raise ValueError(f"Raw ETag/MD5 mismatch: {key}")
    if key.startswith(f"{ABI_PRODUCT}/"):
        qc = audit_abi_source(path, set(tile_indices))
    elif key.startswith(f"{GLM_PRODUCT}/"):
        qc = audit_glm_source(path)
    else:
        raise ValueError(f"unexpected source product: {key}")
    return index, {**row, "sha256": digest, "content_qc": qc}


def audit_object_captured(
    job: tuple[int, dict[str, object], str, tuple[int, ...]],
) -> tuple[int, dict[str, object]]:
    """Return a deterministic FAIL row instead of ending an all-object census."""
    try:
        return audit_object(job)
    except SOURCE_QC_ERRORS as error:
        index, row, root_text, _ = job
        key = str(row["key"])
        path = Path(root_text) / Path(key)
        digest = sha256_file(path) if path.is_file() else None
        return index, {
            **row,
            "sha256": digest,
            "content_qc": {
                "status": "FAIL",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state-db", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite content-QC report: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    state_path = args.state_db or args.output.with_suffix(
        args.output.suffix + ".state.sqlite3"
    )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_source_plan(plan)
    root = args.raw_root.resolve()
    tile_use: dict[str, set[int]] = {}
    for candidate in plan["candidates"]:
        for key in candidate["abi_keys"]:
            tile_use.setdefault(key, set()).add(int(candidate["tile_index"]))
    plan_sha256 = sha256_file(args.plan)
    implementation_sha256 = hashlib.sha256(
        (TASK_ROOT / "src/pipeline/source_qc.py").read_bytes()
        + Path(__file__).read_bytes()
    ).hexdigest()
    connection = sqlite3.connect(state_path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS results (ordinal INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
    )
    expected_metadata = {
        "schema": "task477-source-content-qc-state/1",
        "plan_sha256": plan_sha256,
        "implementation_sha256": implementation_sha256,
    }
    observed_metadata = dict(connection.execute("SELECT name, value FROM metadata"))
    if observed_metadata and observed_metadata != expected_metadata:
        raise ValueError("content-QC resume state does not bind this plan and code")
    if not observed_metadata:
        connection.executemany(
            "INSERT INTO metadata(name, value) VALUES (?, ?)",
            expected_metadata.items(),
        )
        connection.commit()
    completed = set()
    for ordinal, payload in connection.execute(
        "SELECT ordinal, payload FROM results ORDER BY ordinal"
    ):
        if not 0 <= ordinal < len(plan["objects"]):
            raise ValueError("content-QC resume ordinal is out of range")
        observed = json.loads(payload)
        expected = plan["objects"][ordinal]
        if any(
            observed.get(field) != expected[field] for field in ("key", "size", "etag")
        ):
            raise ValueError("content-QC resume object identity mismatch")
        if observed.get("content_qc", {}).get("status") not in {"PASS", "FAIL"}:
            raise ValueError("content-QC resume row has invalid status")
        completed.add(ordinal)
    jobs = (
        (index, row, str(root), tuple(sorted(tile_use.get(str(row["key"]), set()))))
        for index, row in enumerate(plan["objects"])
        if index not in completed
    )
    processed = len(completed)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, row in executor.map(audit_object_captured, jobs, chunksize=8):
                connection.execute(
                    "INSERT INTO results(ordinal, payload) VALUES (?, ?)",
                    (index, json.dumps(row, sort_keys=True, separators=(",", ":"))),
                )
                processed += 1
                if processed % 100 == 0:
                    connection.commit()
                if processed % 1000 == 0:
                    print(json.dumps({"objects_audited": processed}), flush=True)
    finally:
        connection.commit()
    audited = [
        json.loads(row[0])
        for row in connection.execute("SELECT payload FROM results ORDER BY ordinal")
    ]
    connection.close()
    if len(audited) != len(plan["objects"]):
        raise ValueError("content-QC state is incomplete")
    qc_by_key = {str(row["key"]): row["content_qc"] for row in audited}

    def candidate_passes(candidate: dict[str, object]) -> bool:
        tile = str(candidate["tile_index"])
        return all(
            qc_by_key[key]["status"] == "PASS"
            for key in candidate["abi_keys"] + candidate["glm_keys"]
        ) and all(
            qc_by_key[key].get("tile_quality", {}).get(tile) == "PASS"
            for key in candidate["abi_keys"]
        )

    passed_by_split = {
        split: sum(
            candidate_passes(candidate)
            for candidate in plan["candidates"]
            if candidate["split"] == split
        )
        for split in ("train", "val", "test")
    }
    required_by_split = {"train": 8_200, "val": 1_200, "test": 1_200}
    rejected_candidates = [
        {
            "candidate_id": candidate["candidate_id"],
            "candidate_ordinal": candidate["candidate_ordinal"],
            "split": candidate["split"],
            "source_day": candidate["source_day"],
            "start_slot": candidate["start_slot"],
            "tile_index": candidate["tile_index"],
        }
        for candidate in plan["candidates"]
        if not candidate_passes(candidate)
    ]
    failed_objects = sum(row["content_qc"]["status"] == "FAIL" for row in audited)
    capacity_pass = all(
        passed_by_split[split] >= required
        for split, required in required_by_split.items()
    )
    report = {
        "schema": "task477-source-content-qc/3",
        "result": "PASS" if capacity_pass else "FAIL",
        "target_activity_inspected": False,
        "selection_policy_predeclared": True,
        "selection_policy_changed_after_qc": False,
        "selection_membership_is_input_quality_derived": True,
        "candidate_windows": len(plan["candidates"]),
        "candidate_windows_pass_by_split": passed_by_split,
        "required_primary_plus_reserve_by_split": required_by_split,
        "input_quality_excluded_windows": len(rejected_candidates),
        "rejected_candidates": rejected_candidates,
        "object_count": len(audited),
        "structural_failed_object_count": failed_objects,
        "objects": audited,
    }
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"refusing to reuse temporary report: {temporary}")
    temporary.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    temporary.rename(args.output)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "result",
                    "object_count",
                    "candidate_windows",
                    "candidate_windows_pass_by_split",
                    "input_quality_excluded_windows",
                    "structural_failed_object_count",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
