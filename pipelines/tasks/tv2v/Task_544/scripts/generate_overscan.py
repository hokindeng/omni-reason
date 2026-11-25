#!/usr/bin/env python3
"""Create one deterministic FullFrame-Overscan-Synthetic auxiliary bundle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.synthetic import generate_overscan, write_overscan_bundle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a Task 544 full-frame overscan auxiliary bundle"
    )
    parser.add_argument("--input-npy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--parent-source-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--source-uri")
    parser.add_argument("--temporal-radius", type=int, default=2)
    args = parser.parse_args()
    stable_frames = np.load(args.input_npy, allow_pickle=False)
    result = generate_overscan(
        stable_frames,
        candidate_id=args.candidate_id,
        parent_source_id=args.parent_source_id,
        seed=args.seed,
        source_uri=args.source_uri,
        temporal_radius=args.temporal_radius,
    )
    destination = write_overscan_bundle(result, args.output_dir)
    print(f"Wrote FullFrame-Overscan-Synthetic bundle: {destination}")
    print(
        "Boundary pixels: "
        f"valid={int(np.count_nonzero(result.valid_mask))}, "
        f"temporal_reused={int(np.count_nonzero(result.temporal_reused_mask))}, "
        f"generated={int(np.count_nonzero(result.generated_mask))}"
    )


if __name__ == "__main__":
    main()
