#!/usr/bin/env python3
"""Build deterministic lossless height-320 observation PNGs from Ego4D clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.frame_cache import build_frame_cache  # noqa: E402
from src.pipeline.source import load_candidates, select_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--candidate-index",
        dest="candidate_indices",
        action="append",
        type=int,
        help="zero-based canonical candidate index; repeat for a risk-stratified subset",
    )
    args = parser.parse_args()
    candidates, _ = load_candidates(args.ego4d_root)
    candidates = select_candidates(
        candidates,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
    )
    result = build_frame_cache(
        candidates,
        clip_root=args.ego4d_root / "clips",
        frame_cache=args.frame_cache,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
