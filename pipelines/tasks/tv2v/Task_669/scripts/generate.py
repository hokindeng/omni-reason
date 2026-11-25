#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline.annotations import build_candidate_inventory, candidates_from_inventory
from src.pipeline.pipeline import generate_sample

parser = argparse.ArgumentParser(); parser.add_argument("--raw-root", required=True, type=Path)
parser.add_argument("--output-root", required=True, type=Path); parser.add_argument("--annotation", required=True, type=Path)
parser.add_argument("--expected-commit", required=True); parser.add_argument("--sample-index", action="append", type=int, default=[])
parser.add_argument("--audit-output", type=Path); parser.add_argument("--no-count-check", action="store_true")
args = parser.parse_args(); inventory = build_candidate_inventory(args.annotation, enforce_counts=not args.no_count_check)
candidates = candidates_from_inventory(inventory); indexes = args.sample_index or list(range(len(candidates)))
if len(set(indexes)) != len(indexes) or any(i < 0 or i >= len(candidates) for i in indexes): raise ValueError("invalid indexes")
results = [generate_sample(candidates[i], raw_root=args.raw_root, output_root=args.output_root,
    expected_commit=args.expected_commit, annotation_sha256=inventory["annotation_sha256"]) for i in indexes]
audit = {"schema_version": "task-669-generation-audit/1", "expected_commit": args.expected_commit,
    "candidate_inventory_sha256": inventory["inventory_sha256"], "selected_indexes": indexes,
    "result_count": len(results), "results": results}
if args.audit_output:
    if args.audit_output.exists(): raise FileExistsError(args.audit_output)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
print(json.dumps(audit, indent=2))
