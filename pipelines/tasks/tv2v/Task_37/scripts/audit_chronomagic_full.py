#!/usr/bin/env python3
"""Build a complete, resumable ChronoMagic media/crop-growth audit ledger."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import subprocess
from typing import Any


PLANT_TERMS = re.compile(
    r"\b(?:seed|seedling|sprout|germinat|plant|crop|bean|lentil|tomato|pea|corn|maize|"
    r"wheat|rice|barley|millet|rapeseed|canola|soy|sunflower|lettuce|cabbage|radish|"
    r"carrot|potato|onion|garlic|basil|mint|herb|grass|vine)\w*\b",
    re.IGNORECASE,
)
GROWTH_TERMS = re.compile(
    r"\b(?:grow|growth|germinat|sprout|emerg|develop|seedling|root|shoot|leaf|leaves|"
    r"stem|unfold|elongat)\w*\b",
    re.IGNORECASE,
)
EXCLUDED_TERMS = re.compile(
    r"\b(?:mushroom|fung|mold|mould|flower|bloom|blossom|fruit ripen|decay|rot|wilt|"
    r"reviv|construction|minecraft|cake|bread|dough|cook|paint|draw|ice|cloud|moon|"
    r"pregnan|embryo|larva|insect|crystal)\w*\b",
    re.IGNORECASE,
)
CONDITION_TERMS = re.compile(
    r"\b(?:water|watering|light|lighting|dark|temperature|heat|cold|soil|hydroponic|"
    r"fertili[sz]|nutrient|humidity|greenhouse|indoor|outdoor|sun|shade|photoperiod|"
    r"treatment|condition|experiment)\w*\b",
    re.IGNORECASE,
)


def _captions(paths: list[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                video_id = row.get("videoid")
                if not video_id:
                    continue
                result[video_id.replace("✨", "#U2728")] = {
                    "caption": row.get("name", "").strip(),
                    "is_transmit": int(row.get("is_transmit") or 0),
                    "caption_file": path.name,
                }
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit_one(args: tuple[str, dict[str, Any] | None]) -> dict[str, Any]:
    path_string, caption_row = args
    path = Path(path_string)
    row: dict[str, Any] = {
        "video_id": path.stem,
        "filename": path.name,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "caption_present": caption_row is not None,
        "caption": (caption_row or {}).get("caption"),
        "is_transmit": (caption_row or {}).get("is_transmit"),
        "caption_file": (caption_row or {}).get("caption_file"),
    }
    caption = row["caption"] or ""
    row["caption_screen"] = {
        "plant_term": bool(PLANT_TERMS.search(caption)),
        "growth_term": bool(GROWTH_TERMS.search(caption)),
        "excluded_term": bool(EXCLUDED_TERMS.search(caption)),
        "recorded_condition_term": bool(CONDITION_TERMS.search(caption)),
    }
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=index,codec_type,codec_name,width,height,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        row.update({"probe_ok": False, "decode_ok": False, "error": probe.stderr.strip()})
        return row
    payload = json.loads(probe.stdout)
    streams = payload.get("streams", [])
    video_streams = [item for item in streams if item.get("codec_type") == "video"]
    row["probe_ok"] = len(video_streams) == 1
    row["media_probe"] = payload
    if not row["probe_ok"]:
        row.update({"decode_ok": False, "error": "expected exactly one video stream"})
        return row
    video = video_streams[0]
    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    row["decode_ok"] = decode.returncode == 0
    row["decode_error"] = decode.stderr.strip() or None
    try:
        row["decoded_frame_count"] = int(video.get("nb_frames"))
    except (TypeError, ValueError):
        count = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True,
        )
        try:
            row["decoded_frame_count"] = int(count.stdout.strip())
        except ValueError:
            row["decoded_frame_count"] = None
    frames = row["decoded_frame_count"] or 0
    row["disjoint_48_frame_capacity"] = frames // 48
    screen = row["caption_screen"]
    row["automatic_crop_candidate"] = bool(
        row["probe_ok"] and row["decode_ok"] and frames >= 48
        and row["is_transmit"] == 0
        and screen["plant_term"] and screen["growth_term"] and not screen["excluded_term"]
    )
    row["automatic_gate_a_condition_candidate"] = bool(
        row["automatic_crop_candidate"] and screen["recorded_condition_term"]
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--caption", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    args = parser.parse_args()
    captions = _captions(args.caption)
    paths = sorted(args.video_root.glob("*.mp4"), key=lambda item: item.name)
    work = [(str(path), captions.get(path.stem)) for path in paths]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(_audit_one, work, chunksize=1))
    hashes: dict[str, list[str]] = {}
    for row in rows:
        hashes.setdefault(row["sha256"], []).append(row["video_id"])
    for row in rows:
        row["byte_duplicate_ids"] = [
            value for value in hashes[row["sha256"]] if value != row["video_id"]
        ]
        if row["byte_duplicate_ids"]:
            row["automatic_crop_candidate"] = False
            row["automatic_gate_a_condition_candidate"] = False
    summary = {
        "schema_version": "task37-chronomagic-full-audit/1.0.0",
        "video_object_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "probe_pass_count": sum(row["probe_ok"] for row in rows),
        "full_decode_pass_count": sum(row["decode_ok"] for row in rows),
        "caption_join_count": sum(row["caption_present"] for row in rows),
        "forward_time_count": sum(row["is_transmit"] == 0 for row in rows),
        "at_least_48_frames_count": sum((row["decoded_frame_count"] or 0) >= 48 for row in rows),
        "automatic_crop_candidate_count": sum(row["automatic_crop_candidate"] for row in rows),
        "automatic_gate_a_condition_candidate_count": sum(
            row["automatic_gate_a_condition_candidate"] for row in rows
        ),
        "automatic_crop_disjoint_window_capacity": sum(
            row["disjoint_48_frame_capacity"] for row in rows if row["automatic_crop_candidate"]
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
