#!/usr/bin/env python3
"""Audit a continuous local Task 249 sample set against official annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit, validate_metadata_set  # noqa: E402
from src.pipeline.pipeline import validate_sample  # noqa: E402
from src.pipeline.source import load_candidates, select_candidates  # noqa: E402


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
    candidates, _ = load_candidates(args.ego4d_root)
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
    )
    expected_names = [candidate.sample_id for candidate in selected]
    observed_names = sorted(
        item.name for item in args.output.iterdir() if item.is_dir()
    )
    if observed_names != expected_names:
        raise ValueError(
            "output directories are not the expected canonical candidate set"
        )
    samples = [
        validate_sample(
            args.output / candidate.sample_id,
            candidate=candidate,
            commit=commit,
            frame_cache=args.frame_cache,
        )
        for candidate in selected
    ]
    metadata_audit = validate_metadata_set(
        [args.output / candidate.sample_id / "metadata.json" for candidate in selected],
        expected_commit=commit,
        require_1_2=True,
    )
    result = {
        "schema": "task249-complete-local-audit/1",
        "pipeline_commit": commit,
        "sample_count": len(samples),
        "object_count": len(samples) * 4,
        "metadata_audit": metadata_audit,
        "samples": samples,
        "valid": True,
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.audit_output:
        if args.audit_output.exists():
            raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
