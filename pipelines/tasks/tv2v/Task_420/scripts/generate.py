#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import DSECPipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--num-samples",
        type=int,
        help="generate this deterministic prefix of the selection; default is all selected windows",
    )
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--audit-output", required=True, type=Path)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise SystemExit(f"expected commit {args.expected_commit}, clean HEAD is {commit}")
    if args.audit_output.exists():
        raise SystemExit(f"create-only refusal: audit exists: {args.audit_output}")
    pipeline = DSECPipeline(
        selection_path=args.selection,
        raw_root=args.raw_root,
        cache_root=args.cache_root,
        output_root=args.output_root,
        expected_commit=commit,
    )
    records = pipeline.generate(args.num_samples)
    payload = {
        "schema": "task420-dsec-generation/2",
        "commit": commit,
        "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "selected_window_count": pipeline.selection["selected_count"],
        "num_samples": len(records),
        "records": records,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    with args.audit_output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({"commit": commit, "num_samples": len(records)}, indent=2))


if __name__ == "__main__":
    main()
