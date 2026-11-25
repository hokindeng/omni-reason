#!/usr/bin/env python3
"""Generate deterministic Task 249 four-file samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--candidate-index",
        dest="candidate_indices",
        action="append",
        type=int,
        help="zero-based canonical candidate index; repeat for a risk-stratified subset",
    )
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    audit = generate_dataset(
        ego4d_root=args.ego4d_root,
        frame_cache=args.frame_cache,
        output_root=args.output,
        commit=commit,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
    )
    encoded = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        if args.audit_output.exists():
            raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
        args.audit_output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
