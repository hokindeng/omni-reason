#!/usr/bin/env python3
"""Generate create-only canonical Task 314 TV2V samples."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src import config  # noqa: E402
from src.contracts import build_sample, verify_source  # noqa: E402
from src.selection import load_gate_b_selection, load_source_inventory  # noqa: E402


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        default=PIPELINE_ROOT / "gate_b_selection.json",
    )
    parser.add_argument(
        "--source-inventory",
        type=Path,
        default=PIPELINE_ROOT / "eval" / "source-inventory.json",
    )
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="generate the full canonical coverage inventory instead of Gate B",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--first-n", type=int)
    parser.add_argument("--work-root", type=Path)
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("--pipeline-commit must be full lowercase 40-hex")
    source_identity = verify_source(args.hdf5)
    if args.all_candidates:
        if args.first_n is not None:
            raise ValueError("--all-candidates and --first-n cannot be combined")
        windows = load_source_inventory(args.source_inventory)
    else:
        windows = load_gate_b_selection(
            args.selection, args.source_inventory, first_n=args.first_n
        )
    if args.work_root is not None:
        args.work_root.mkdir(parents=True, exist_ok=True)

    results = []
    for window in windows:
        destination = args.output_root / window.sample_id
        if destination.exists():
            results.append(
                build_sample(
                    output_root=args.output_root,
                    window=window,
                    media_root=Path("."),
                    annotation_report={},
                    media_report={},
                    pipeline_commit=args.pipeline_commit,
                )
            )
            continue

        temporary_options = {"dir": args.work_root} if args.work_root is not None else {}
        with tempfile.TemporaryDirectory(
            prefix=f"task314-{window.sample_id}-", **temporary_options
        ) as temporary:
            work = Path(temporary)
            frames_root = work / "frames"
            media_root = work / "media"
            run(
                [
                    sys.executable,
                    str(PIPELINE_ROOT / "scripts" / "render_frames.py"),
                    str(args.hdf5),
                    "--demo",
                    window.demo,
                    "--output-dir",
                    str(frames_root),
                    "--start",
                    str(window.start_step),
                    "--end",
                    str(window.stop_step_exclusive - 1),
                    "--resolution",
                    str(config.WIDTH),
                ]
            )
            run(
                [
                    sys.executable,
                    str(PIPELINE_ROOT / "scripts" / "encode_media_smoke.py"),
                    "--frames-dir",
                    str(frames_root),
                    "--source-start",
                    str(window.start_step),
                    "--frame-count",
                    str(config.WINDOW_FRAMES),
                    "--output-dir",
                    str(media_root),
                ]
            )
            annotation_report = json.loads(
                (frames_root / "report.json").read_text(encoding="utf-8")
            )
            media_report = json.loads(
                (media_root / "report.json").read_text(encoding="utf-8")
            )
            results.append(
                build_sample(
                    output_root=args.output_root,
                    window=window,
                    media_root=media_root,
                    annotation_report=annotation_report,
                    media_report=media_report,
                    pipeline_commit=args.pipeline_commit,
                )
            )

    print(
        json.dumps(
            {
                "schema_version": "tv2v-task314-generation/1",
                "source": source_identity,
                "selection": "full-source-inventory" if args.all_candidates else str(args.selection),
                "first_n": len(windows),
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
