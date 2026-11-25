#!/usr/bin/env python3
"""Rebind an exact prior RGB extraction to a newer equivalent Task 316 plan."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stream_extract_selected import (  # noqa: E402
    RECEIPT_SCHEMA,
    digest,
    safe_member,
    validate_plan,
)


SCHEMA = "task316-gigahands-materialization-reuse-receipt/1"


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def planned_members(plan, archive_index):
    expected = {}
    for unit in plan["source_units"]:
        selected = unit["selected_rgb"]
        fields = (
            ("archive_index", "member", "size", "mtime"),
            (
                "sidecar_archive_index",
                "sidecar_member",
                "sidecar_size",
                "sidecar_mtime",
            ),
        )
        for index_key, name_key, size_key, mtime_key in fields:
            if selected[index_key] != archive_index:
                continue
            name = selected[name_key]
            safe_member(name)
            if name in expected:
                raise ValueError(f"duplicate planned archive member: {name}")
            expected[name] = {
                "name": name,
                "size": selected[size_key],
                "mtime": selected[mtime_key],
            }
    list_name = f"rgb_archive_{archive_index}.members.txt"
    member_receipt = plan["member_list_receipts"][list_name]
    if (
        member_receipt["count"] != len(expected)
        or member_receipt["digest"] != digest(sorted(expected))
    ):
        raise ValueError("planned RGB member-list receipt mismatch")
    return expected, member_receipt


def verify_reuse(plan, archive_index, materialized_root):
    validate_plan(plan)
    started = time.time()
    expected, member_receipt = planned_members(plan, archive_index)
    archive_root = Path(materialized_root) / f"rgb_archive_{archive_index}"
    extraction_receipt_path = archive_root / "extraction_receipt.json"
    try:
        extraction = json.loads(extraction_receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot parse prior extraction receipt") from exc
    if extraction.get("schema") != RECEIPT_SCHEMA:
        raise ValueError("prior extraction receipt schema mismatch")
    extraction_unsigned = {
        key: value for key, value in extraction.items() if key != "receipt_digest"
    }
    if extraction.get("receipt_digest") != digest(extraction_unsigned):
        raise ValueError("prior extraction receipt digest mismatch")

    selected_members = extraction.get("selected_members")
    if not isinstance(selected_members, list):
        raise ValueError("prior extraction receipt lacks selected-member records")
    prior_by_name = {}
    for record in selected_members:
        name = record.get("name")
        safe_member(name)
        if name in prior_by_name:
            raise ValueError(f"duplicate prior extracted member: {name}")
        prior_by_name[name] = record
    if set(prior_by_name) != set(expected):
        raise ValueError("prior extraction member set differs from current plan")
    if extraction.get("selected_member_count") != len(expected):
        raise ValueError("prior extraction member count mismatch")

    observed = []
    payload_bytes = 0
    for name in sorted(expected):
        planned = expected[name]
        prior = prior_by_name[name]
        if prior.get("size") != planned["size"] or prior.get("mtime") != planned["mtime"]:
            raise ValueError(f"prior extraction metadata differs from plan: {name}")
        prior_sha256 = prior.get("sha256")
        if not isinstance(prior_sha256, str) or len(prior_sha256) != 64:
            raise ValueError(f"prior extraction member hash is invalid: {name}")
        path = archive_root.joinpath(*safe_member(name).parts)
        try:
            stat = path.stat()
        except OSError as exc:
            raise ValueError(f"cannot stat materialized member: {name}") from exc
        if not path.is_file() or stat.st_size != planned["size"]:
            raise ValueError(f"materialized member size mismatch: {name}")
        observed_sha256 = file_sha256(path)
        if observed_sha256 != prior_sha256:
            raise ValueError(f"materialized member hash mismatch: {name}")
        record = {**planned, "sha256": observed_sha256}
        observed.append(record)
        payload_bytes += stat.st_size

    if extraction.get("selected_payload_bytes") != payload_bytes:
        raise ValueError("prior extraction payload byte count mismatch")
    receipt = {
        "schema": SCHEMA,
        "plan_digest": plan["plan_digest"],
        "archive_index": archive_index,
        "member_list_count": member_receipt["count"],
        "member_list_digest": member_receipt["digest"],
        "verified_member_count": len(observed),
        "verified_payload_bytes": payload_bytes,
        "verified_member_records_digest": digest(observed),
        "prior_extraction_receipt": {
            "path": str(extraction_receipt_path.resolve()),
            "sha256": file_sha256(extraction_receipt_path),
            "receipt_digest": extraction["receipt_digest"],
            "selection": extraction["selection"],
        },
        "official_archive": {
            "url": extraction["url"],
            "compressed_bytes": extraction["compressed_observed_bytes"],
            "compressed_sha256": extraction["compressed_observed_sha256"],
            "archive_member_count": extraction["archive_member_count"],
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    receipt["receipt_digest"] = digest(receipt)
    return receipt


def run(args):
    try:
        plan = json.loads(args.materialization_plan.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot parse materialization plan") from exc
    receipt = verify_reuse(plan, args.archive_index, args.materialized_root)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite reuse receipt: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(json.dumps(receipt))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-plan", type=Path, required=True)
    parser.add_argument("--archive-index", type=int, required=True)
    parser.add_argument("--materialized-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.archive_index < 0:
        parser.error("--archive-index must be non-negative")
    return args


if __name__ == "__main__":
    run(parse_args())
