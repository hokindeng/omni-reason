#!/usr/bin/env python3
"""Select strict, frame-disjoint 24+24 ChronoMagic candidate windows."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess


WIDTH = 128
HEIGHT = 72
FRAME_BYTES = WIDTH * HEIGHT * 3
BLOCK_FRAMES = 48


def _green_fraction(frame: bytes) -> float:
    hits = 0
    for offset in range(0, len(frame), 3):
        red, green, blue = frame[offset : offset + 3]
        if green > 45 and green > red * 1.10 and green > blue * 1.08:
            hits += 1
    return hits / (len(frame) // 3)


def _mad(first: bytes, second: bytes) -> float:
    return sum(abs(a - b) for a, b in zip(first, second, strict=True)) / len(first)


def _event_frames(ledger: dict, fps: float) -> set[int]:
    events = set()
    for timestamp in ledger.get("cut_timestamps_seconds", []):
        events.add(round(float(timestamp) * fps))
    for event in ledger.get("tile_events", []):
        timestamp = event.get("timestamp_seconds", event.get("pts_time"))
        if timestamp is not None:
            events.add(round(float(timestamp) * fps))
    return events


def _analyze(item: tuple[dict, dict, str, int]) -> list[dict]:
    row, ledger, video_root, max_per_source = item
    source = Path(video_root) / row["filename"]
    stream = next(
        value for value in row["media_probe"]["streams"] if value.get("codec_type") == "video"
    )
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    fps = float(numerator) / float(denominator)
    decoded = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(source), "-an", "-vf", f"scale={WIDTH}:{HEIGHT}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
    )
    frames = [decoded[pos : pos + FRAME_BYTES] for pos in range(0, len(decoded), FRAME_BYTES)]
    events = _event_frames(ledger, fps)
    candidates = []
    for start in range(0, len(frames) - BLOCK_FRAMES + 1, BLOCK_FRAMES):
        endpoints = [frames[start + offset] for offset in (0, 23, 24, 47)]
        green = [_green_fraction(frame) for frame in endpoints]
        mad = [
            _mad(endpoints[0], endpoints[1]),
            _mad(endpoints[2], endpoints[3]),
            _mad(endpoints[0], endpoints[3]),
        ]
        scene_events = sorted(value for value in events if start < value <= start + 47)
        reasons = []
        if green[0] < 0.01:
            reasons.append("input_first_visible_green_below_floor")
        if mad[0] < 0.25:
            reasons.append("input_window_change_below_floor")
        if mad[1] < 0.25:
            reasons.append("target_window_change_below_floor")
        if mad[2] < 0.75:
            reasons.append("full_window_change_below_floor")
        if scene_events:
            reasons.append("scene_event_inside_window")
        candidates.append({
            "video_id": row["video_id"], "filename": row["filename"], "start_frame": start,
            "input_ordinals": [start, start + 23], "target_ordinals": [start + 24, start + 47],
            "green_fraction": [round(value, 6) for value in green],
            "endpoint_mad": [round(value, 6) for value in mad],
            "scene_event_frames": scene_events, "reasons": reasons,
            "automatic_pass": not reasons, "caption": row["caption"],
        })
    passes = [item for item in candidates if item["automatic_pass"]]
    if len(passes) > max_per_source:
        retained = {item["start_frame"] for item in passes[:max_per_source]}
        for candidate in candidates:
            if candidate["automatic_pass"] and candidate["start_frame"] not in retained:
                candidate["automatic_pass"] = False
                candidate["reasons"].append("per_source_diversity_cap")
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--continuity-ledger", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-source", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    ledger = {row["video_id"]: row for row in map(json.loads, args.continuity_ledger.open())}
    sources = [row for row in audit["rows"] if row["automatic_gate_a_condition_candidate"]]
    work = [(row, ledger[row["video_id"]], str(args.video_root), args.max_per_source) for row in sources]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        nested = list(executor.map(_analyze, work, chunksize=1))
    windows = [row for group in nested for row in group]
    selected = [row for row in windows if row["automatic_pass"]]
    payload = {
        "schema_version": "task37-chronomagic-window-audit/1.0.0",
        "source_candidate_count": len(sources), "audited_window_count": len(windows),
        "selected_window_count": len(selected), "max_per_source": args.max_per_source,
        "selected_source_count": len({row["video_id"] for row in selected}),
        "windows": windows,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "windows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
