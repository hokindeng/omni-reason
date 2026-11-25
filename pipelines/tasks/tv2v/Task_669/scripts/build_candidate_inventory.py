#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline.annotations import build_candidate_inventory

parser = argparse.ArgumentParser(); parser.add_argument("--annotation", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path); parser.add_argument("--no-count-check", action="store_true")
args = parser.parse_args(); value = build_candidate_inventory(args.annotation, enforce_counts=not args.no_count_check)
if args.output.exists(): raise FileExistsError(args.output)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"candidate_count": value["candidate_count"], "inventory_sha256": value["inventory_sha256"]}, indent=2))
