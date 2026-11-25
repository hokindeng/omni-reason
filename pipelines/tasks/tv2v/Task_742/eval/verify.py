#!/usr/bin/env python3
from pathlib import Path
import argparse
import json
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.pipeline import audit, sample_id
from src.pipeline.source import load_manifest

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--commit", required=True)
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()
manifest = load_manifest(args.manifest, "validation")
rows = []
for source in manifest["sources"]:
    directory = args.output / sample_id(source)
    rows.append({"sample_id": sample_id(source), "hashes": audit(directory, source, args.commit)})
report = {"schema": "task742-independent-audit/1", "commit": args.commit, "sample_count": len(rows), "samples": rows, "valid": True}
args.report.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
