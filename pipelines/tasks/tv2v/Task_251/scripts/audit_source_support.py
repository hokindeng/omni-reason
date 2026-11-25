#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.base import probe_video
from src.pipeline.config import FPS, HEIGHT, INPUT_VIEW, RAW_PREFIX, TARGET_VIEW, WIDTH
from src.pipeline.pipeline import load_inventory


def write_state(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--inventory-sha256", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--progress-every", type=int, default=100)
    args = p.parse_args()
    candidates = load_inventory(args.inventory, args.inventory_sha256)
    if not 0 <= args.start <= args.end <= len(candidates):
        raise ValueError("invalid audit range")
    state = {"schema_version": "task251-source-support-audit-shard/1",
             "inventory_sha256": args.inventory_sha256, "range_start": args.start,
             "range_end": args.end, "next_ordinal": args.start, "scanned": 0,
             "excluded_short": []}
    if args.output.exists():
        observed = json.loads(args.output.read_text())
        for key in ("schema_version", "inventory_sha256", "range_start", "range_end"):
            if observed.get(key) != state[key]:
                raise ValueError(f"resume state mismatch: {key}")
        state = observed
    s3 = boto3.client("s3", region_name="us-east-2")
    raw_prefix = RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/") + "/"
    args.cache.mkdir(parents=True, exist_ok=True)
    for ordinal in range(state["next_ordinal"], args.end):
        candidate = candidates[ordinal]
        frames = {}
        for role, view in (("input", INPUT_VIEW), ("target", TARGET_VIEW)):
            row = candidate["views"][view]
            key = raw_prefix + row["path"]
            head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key)
            if head["ContentLength"] != row["bytes"]:
                raise ValueError(f"Raw size mismatch: {row['path']}")
            local = args.cache / f"{role}.mp4"
            s3.download_file("__OMNI_TV2V_BUCKET__", key, str(local))
            if local.stat().st_size != row["bytes"]:
                raise ValueError(f"download size mismatch: {row['path']}")
            media = probe_video(local)
            if (media["width"], media["height"]) != (WIDTH, HEIGHT) or abs(media["fps"] - FPS) > 1e-9:
                raise ValueError(f"Raw media contract mismatch: {row['path']}")
            frames[role] = media["num_frames"]
            local.unlink()
        common = min(frames.values())
        if common < 60:
            state["excluded_short"].append({"ordinal": ordinal,
                                             "episode": candidate["episode"],
                                             "input_frames": frames["input"],
                                             "target_frames": frames["target"],
                                             "common_frames": common,
                                             "reason": "common_support_below_60_frames"})
        state["next_ordinal"] = ordinal + 1
        state["scanned"] = state["next_ordinal"] - args.start
        if state["scanned"] % args.progress_every == 0:
            write_state(args.output, state)
            print(json.dumps({"range_start": args.start, "range_end": args.end,
                              "scanned": state["scanned"],
                              "excluded_short": len(state["excluded_short"])}), flush=True)
    write_state(args.output, state)
    print(json.dumps({"range_start": args.start, "range_end": args.end,
                      "scanned": state["scanned"],
                      "excluded_short": len(state["excluded_short"]),
                      "status": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
