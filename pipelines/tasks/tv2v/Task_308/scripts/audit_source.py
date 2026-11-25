#!/usr/bin/env python3
"""Audit the exact official RepCount-A tree and mapped cycle timing."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import OUTPUT_FPS, OUTPUT_HEIGHT, OUTPUT_WIDTH  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    map_cycles,
    output_frame_count,
    probe_source,
)
from src.pipeline.source import RepCountSource  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_same_or_fail(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = RepCountSource(
        args.dataset_root.resolve(),
        require_official_count=not args.allow_fixture_counts,
    )
    candidates = source.candidates()
    selected = candidates if args.limit is None else candidates[: args.limit]
    if not selected:
        raise ValueError("Source audit selection is empty")
    rows = []
    total_source_frames = 0
    total_output_frames = 0
    total_cycles = 0
    durations = []
    geometries: Counter[str] = Counter()
    fps_values: Counter[str] = Counter()
    invalid_rows = []
    for candidate in selected:
        try:
            media = probe_source(args.ffprobe, candidate.video_path)
            output_frames = output_frame_count(media)
            cycles = map_cycles(
                candidate.cycles,
                source_frames=media.num_frames,
                output_frames=output_frames,
            )
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            invalid_rows.append(
                {
                    "ordinal": candidate.ordinal,
                    "sample_id": candidate.sample_id,
                    "source_sample_id": candidate.source_sample_id,
                    "action_class": candidate.action_class,
                    "reason": str(error),
                }
            )
            continue
        duration = media.num_frames / media.fps
        starts = [cycle.output_start for cycle in cycles]
        ends = [cycle.output_end for cycle in cycles]
        cycle_lengths = [
            cycle.output_end - cycle.output_start + 1 for cycle in cycles
        ]
        internal_idle = sum(
            max(0, right.output_start - left.output_end - 1)
            for left, right in zip(cycles, cycles[1:])
        )
        rows.append(
            {
                "ordinal": candidate.ordinal,
                "sample_id": candidate.sample_id,
                "source_sample_id": candidate.source_sample_id,
                "action_class": candidate.action_class,
                "canonical_action_class": candidate.canonical_action_class,
                "source": {
                    "bytes": candidate.video_path.stat().st_size,
                    "width": media.width,
                    "height": media.height,
                    "fps": media.fps,
                    "fps_fraction": media.fps_fraction,
                    "num_frames": media.num_frames,
                    "duration_seconds": duration,
                },
                "output": {
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": OUTPUT_FPS,
                    "num_frames": output_frames,
                    "cycle_boundaries": [
                        [cycle.output_start, cycle.output_end] for cycle in cycles
                    ],
                    "increment_frames": ends,
                },
                "cycle_count": len(cycles),
                "timing_risks": {
                    "idle_prefix_frames": starts[0] if starts else output_frames,
                    "idle_suffix_frames": (
                        output_frames - 1 - ends[-1] if ends else output_frames
                    ),
                    "internal_idle_frames": internal_idle,
                    "minimum_cycle_frames": min(cycle_lengths) if cycle_lengths else None,
                    "maximum_cycle_frames": max(cycle_lengths) if cycle_lengths else None,
                    "adjacent_cycle_boundaries": sum(
                        right.output_start == left.output_end
                        for left, right in zip(cycles, cycles[1:])
                    ),
                },
            }
        )
        total_source_frames += media.num_frames
        total_output_frames += output_frames
        total_cycles += len(cycles)
        durations.append(duration)
        geometries[f"{media.width}x{media.height}"] += 1
        fps_values[media.fps_fraction] += 1
    inventory = source.inventory_report()
    report = {
        "schema": "task308-repcount-source-audit/1",
        "status": "PASS" if not invalid_rows else "FAIL",
        "dataset_root_name": args.dataset_root.resolve().name,
        "official_inventory_sha256": inventory["inventory_sha256"],
        "audited_candidates": len(rows),
        "invalid_candidates": invalid_rows,
        "full_candidate_count": len(candidates),
        "full_cycle_count_from_csv": inventory["cycle_count"],
        "audited_cycle_count": total_cycles,
        "total_source_frames": total_source_frames,
        "total_output_frames": total_output_frames,
        "duration_seconds": {
            "total": sum(durations),
            "minimum": min(durations),
            "maximum": max(durations),
        },
        "source_geometries": dict(sorted(geometries.items())),
        "source_fps_fractions": dict(sorted(fps_values.items())),
        "archive": None,
        "rows": rows,
    }
    if args.archive is not None:
        archive = args.archive.resolve()
        report["archive"] = {
            "name": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": sha256_file(archive),
        }
    canonical = json.dumps(
        report,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    report["audit_sha256"] = hashlib.sha256(canonical).hexdigest()
    payload = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"
    write_same_or_fail(args.output.resolve(), payload)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "schema",
                    "status",
                    "audited_candidates",
                    "audited_cycle_count",
                    "full_candidate_count",
                    "full_cycle_count_from_csv",
                    "total_source_frames",
                    "total_output_frames",
                    "official_inventory_sha256",
                    "audit_sha256",
                )
            },
            sort_keys=True,
        )
    )
    return 0 if not invalid_rows else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
