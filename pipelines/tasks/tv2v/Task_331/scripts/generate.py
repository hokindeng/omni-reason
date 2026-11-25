#!/usr/bin/env python3
"""Standard Task_331 generation entry point."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate  # noqa: E402


def _path_default(environment: str, relative: str) -> Path:
    value = os.environ.get(environment)
    return Path(value) if value else TASK_ROOT / relative


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-inventory",
        type=Path,
        default=_path_default("TASK331_MOTION_CENSUS", "work/motion-census.json"),
    )
    parser.add_argument(
        "--motion-cache",
        type=Path,
        default=_path_default("TASK331_MOTION_CACHE", "work/motions"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_path_default("TASK331_OUTPUT_ROOT", "output"),
    )
    parser.add_argument(
        "--renderer-script",
        type=Path,
        default=TASK_ROOT / "scripts/render_pair_preflight.py",
    )
    parser.add_argument(
        "--renderer-command",
        default=os.environ.get("TASK331_RENDERER_COMMAND", sys.executable),
        help=(
            "Command prefix used to launch the renderer, for example "
            "'/workspace/isaaclab/isaaclab.sh -p'."
        ),
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", type=int, action="append")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--formal", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    renderer_command = shlex.split(args.renderer_command)
    if not renderer_command:
        raise ValueError("renderer command must not be empty")
    report = generate(
        repository_root=REPOSITORY_ROOT,
        candidate_inventory=args.candidate_inventory,
        renderer_command=renderer_command,
        renderer_script=args.renderer_script,
        motion_cache=args.motion_cache,
        output_root=args.output_root,
        formal=args.formal,
        num_samples=args.num_samples,
        sample_indexes=args.sample_index,
    )
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.audit_output.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        except FileExistsError as error:
            raise ValueError(
                f"refusing to overwrite audit output: {args.audit_output}"
            ) from error
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
