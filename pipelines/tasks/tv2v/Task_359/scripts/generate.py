#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.pipeline import JavEditPipeline

def indices(value: str) -> tuple[int, ...]:
    result = tuple(sorted({int(x.strip()) for x in value.split(",") if x.strip()}))
    if not result or min(result) < 1: raise argparse.ArgumentTypeError("indices must be positive")
    return result

parser = argparse.ArgumentParser()
parser.add_argument("--metadata", type=Path, required=True)
parser.add_argument("--source-root", type=Path, required=True)
parser.add_argument("--output-root", type=Path, required=True)
group = parser.add_mutually_exclusive_group()
group.add_argument("--num-samples", type=int)
group.add_argument("--sample-indices", type=indices)
parser.add_argument("--expected-commit", required=True)
parser.add_argument("--audit-output", type=Path)
args = parser.parse_args()
if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None: raise SystemExit("expected full lowercase commit SHA")
if args.num_samples is not None and args.num_samples <= 0: raise SystemExit("--num-samples must be positive")
pipe = JavEditPipeline(args.metadata.resolve(), args.source_root.resolve(), args.output_root.resolve(), args.expected_commit)
audit = pipe.generate(pipe.select(args.sample_indices, args.num_samples))
print(json.dumps(audit, ensure_ascii=False, indent=2))
if args.audit_output:
    if args.audit_output.exists(): raise SystemExit("refusing to overwrite audit")
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
