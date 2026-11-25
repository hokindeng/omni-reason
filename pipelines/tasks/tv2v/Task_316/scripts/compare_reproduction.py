#!/usr/bin/env python3
"""Prove byte-identical Task 316 generation from two fresh output roots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


SCHEMA = "task316-formal-reproduction-audit/1"
FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def file_identity(path: Path):
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            size += len(chunk)
            hasher.update(chunk)
    return {"bytes": size, "sha256": hasher.hexdigest()}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args):
    selection = load_json(args.selection)
    sample_order = [item["sample_id"] for item in selection["samples"]]
    if not sample_order or len(sample_order) != len(set(sample_order)):
        raise ValueError("selection has no unique sample order")
    records = []
    for sample_id in sample_order:
        files = {}
        for name in FILES:
            first = file_identity(args.first_sample_root / sample_id / name)
            second = file_identity(args.second_sample_root / sample_id / name)
            if first != second:
                raise ValueError(f"reproduced sample file differs: {sample_id}/{name}")
            files[name] = first
        first_audit = file_identity(args.first_audit_root / f"{sample_id}.json")
        second_audit = file_identity(args.second_audit_root / f"{sample_id}.json")
        if first_audit != second_audit:
            raise ValueError(f"reproduced sample audit differs: {sample_id}")
        records.append(
            {
                "sample_id": sample_id,
                "files": files,
                "sample_audit": first_audit,
                "equivalence": "byte-identical",
            }
        )
    report = {
        "schema": SCHEMA,
        "selection_digest": selection["selection_digest"],
        "sample_order": sample_order,
        "sample_count": len(records),
        "payload_object_count": len(records) * len(FILES),
        "equivalence": "byte-identical",
        "records": records,
        "result": "PASS",
    }
    report["report_digest"] = canonical_digest(report)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite reproduction audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--first-sample-root", type=Path, required=True)
    parser.add_argument("--first-audit-root", type=Path, required=True)
    parser.add_argument("--second-sample-root", type=Path, required=True)
    parser.add_argument("--second-audit-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
