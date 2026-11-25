#!/usr/bin/env python3
"""Render one isolated Task_450 frame-sequence consensus attempt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.render import render_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-path", required=True)
    parser.add_argument("--trajectory-variant", type=int, required=True)
    parser.add_argument("--frame-root", required=True)
    parser.add_argument("--observation-output", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    observed = render_frames(
        args.asset_path,
        trajectory_variant=args.trajectory_variant,
        frame_root=args.frame_root,
    )
    Path(args.observation_output).write_text(
        json.dumps(observed, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
