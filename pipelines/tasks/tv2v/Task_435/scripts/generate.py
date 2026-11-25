#!/usr/bin/env python3
"""Standard Task 435 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import build_candidates, generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-index", type=int, action="append")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.candidate_index and args.num_samples is not None:
        parser.error("--candidate-index and --num-samples are mutually exclusive")
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = payload["windows"] if isinstance(payload, dict) else payload
    candidates = build_candidates(records)
    if args.candidate_index:
        if len(set(args.candidate_index)) != len(args.candidate_index):
            parser.error("--candidate-index values must be unique")
        if min(args.candidate_index) < 0 or max(args.candidate_index) >= len(candidates):
            parser.error("--candidate-index is outside the candidate census")
        selected = [candidates[index] for index in args.candidate_index]
    else:
        selected = candidates if args.num_samples is None else candidates[: args.num_samples]
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {"selected": len(selected), "created": 0, "verified_existing": 0}
    commit = resolve_clean_commit(ROOT)
    for candidate in selected:
        _, state = generate(candidate, args.output_root, commit)
        summary["created" if state == "created" else "verified_existing"] += 1
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
