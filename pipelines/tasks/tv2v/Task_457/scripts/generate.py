#!/usr/bin/env python3
"""Generate deterministic real-data Task 457 samples from a frozen inventory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.candidates import load_candidate_inventory, select_candidates
from src.pipeline.config import GATE_B_REPRESENTATIVE_INDICES
from src.pipeline.pipeline import generate_candidate, generation_audit


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different audit: {path}")
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument(
        "--sample-index", type=non_negative, action="append", default=[]
    )
    selection.add_argument(
        "--gate-b-representative",
        action="store_true",
        help="use and enforce the frozen Task 457 Gate B representative set",
    )
    parser.add_argument("--expected-commit")
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if not args.formal:
        parser.error("real-data generation requires --formal")

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise ValueError("--expected-commit differs from clean repository HEAD")
    inventory, candidates = load_candidate_inventory(args.candidate_inventory.resolve())
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        selected_indices=(
            GATE_B_REPRESENTATIVE_INDICES
            if args.gate_b_representative
            else args.sample_index
        ),
    )
    results = [
        generate_candidate(
            candidate,
            raw_root=args.raw_root,
            output_root=args.output_root,
            commit=commit,
            task_root=TASK_ROOT,
        )
        for candidate in selected
    ]
    audit = generation_audit(
        inventory=inventory,
        candidates=candidates,
        selected=selected,
        results=results,
        commit=commit,
        gate_b_representative=args.gate_b_representative,
    )
    write_new(args.audit_output.resolve(), audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
