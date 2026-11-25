#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline.pipeline import audit_sample
parser = argparse.ArgumentParser(); parser.add_argument("--output-root", required=True, type=Path)
parser.add_argument("--expected-commit", required=True); args = parser.parse_args()
roots = sorted(p for p in args.output_root.iterdir() if p.is_dir())
results = [audit_sample(p, expected_commit=args.expected_commit) for p in roots]
print(json.dumps({"schema_version": "task-669-output-audit/1", "sample_count": len(results),
                  "expected_commit": args.expected_commit, "results": results}, indent=2))
