"""Finalize complete source episodes only after a verified streaming index has finished."""

import argparse
import collections
import hashlib
import json
import math
import sqlite3
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.config import MAX_HISTORY_SCREENS, MAX_VIDEO_SECONDS, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--index", type=Path, required=True)
parser.add_argument("--status", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--episode-cap",
    default="3",
    help="positive cap, or all to retain every eligible episode",
)
args = parser.parse_args()
episode_cap = None if args.episode_cap == "all" else int(args.episode_cap)
if episode_cap is not None and episode_cap < 1:
    raise ValueError("episode cap must be positive or all")
if args.output.exists():
    raise FileExistsError("census output already exists")
status = json.loads(args.status.read_text())
if (
    status["state"] != "PASS"
    or status["verified_shards"] != status["planned_shards"]
    or status["failures"]
):
    raise ValueError("source intake is incomplete")
db = sqlite3.connect("file:" + str(args.index.resolve()) + "?mode=ro", uri=True)
binding = db.execute(
    "SELECT value FROM metadata WHERE key='inventory_digest'"
).fetchone()
if binding is None or binding[0] != status["inventory_digest"]:
    raise ValueError("index identity mismatch")
EP = collections.defaultdict(list)
counts = collections.Counter()
for episode, payload in db.execute(
    "SELECT episode_id,payload FROM records ORDER BY shard,record_index"
):
    row = json.loads(zlib.decompress(payload))
    if row["episode_id"] != episode:
        raise ValueError("index episode identity mismatch")
    EP[episode].append(row)
    counts["records"] += 1
if counts["records"] != status["records"]:
    raise ValueError("index record inventory mismatch")
db.close()
clean = []
exclusions = []
for eid, rows in EP.items():
    reasons = {x for r in rows for x in r["excluded"]}
    rows.sort(key=lambda r: r["step_id"])
    if len({(r["subset"], r["instruction"], r["episode_length"]) for r in rows}) != 1:
        reasons.add("inconsistent_episode")
    if [r["step_id"] for r in rows] != list(range(rows[0]["episode_length"])):
        reasons.add("incomplete_or_duplicate_steps")
    if rows[-1]["action_type"] != 10:
        reasons.add("not_successful_episode")
    if len(rows) < 3:
        reasons.add("insufficient_history")
    if reasons:
        exclusions.append({"episode_id": eid, "reasons": sorted(reasons)})
        for reason in reasons:
            counts["exclude_" + reason] += 1
    else:
        clean.append(rows)
groups = collections.defaultdict(list)
for rows in clean:
    instruction = " ".join(rows[0]["instruction"].casefold().split())
    groups[instruction].append(rows)
selected = []
for instruction, episodes in sorted(groups.items()):
    episodes.sort(
        key=lambda rows: hashlib.sha256(
            ("Task486/K3/" + rows[0]["episode_id"]).encode()
        ).hexdigest()
    )
    selected += episodes if episode_cap is None else episodes[:episode_cap]
    counts["exclude_episode_cap"] += (
        0 if episode_cap is None else max(0, len(episodes) - episode_cap)
    )
candidates = []
for rows in selected:
    for pos, r in enumerate(rows):
        if pos < 1 or r["action_type"] != 4:
            continue
        if len({x["image_sha256"] for x in rows[: pos + 1]}) < 2:
            counts["exclude_unchanged_history"] += 1
            continue
        dist = math.dist(r["yx_touch"], r["yx_lift"])
        if dist > 0.04:
            counts["exclude_swipe_target"] += 1
            continue
        if pos + 1 > MAX_HISTORY_SCREENS:
            counts["exclude_target_duration_over_60s"] += 1
            continue
        mode = "tap"
        item = dict(
            r,
            mode=mode,
            history_records=[
                {
                    "source_shard": x["source_shard"],
                    "record_index": x["record_index"],
                    "step_id": x["step_id"],
                    "image_sha256": x["image_sha256"],
                }
                for x in rows[: pos + 1]
            ],
        )
        candidates.append(item)
        counts["eligible_" + mode] += 1
        counts["eligible_" + r["subset"]] += 1
counts.update(
    {
        "episodes_seen": len(EP),
        "clean_complete_episodes": len(clean),
        "instructions_before_cap": len(groups),
        "episodes_after_episode_cap": len(selected),
        "eligible_samples": len(candidates),
    }
)
out = args.output
result = {
    "status": "CAPACITY_GO" if len(candidates) >= 1000 else "CAPACITY_NO_GO",
    "counts": dict(counts),
    "selection_policy": {
        "episode_cap_per_instruction": episode_cap,
        "allowed_target_modes": ["tap"],
        "max_video_seconds": MAX_VIDEO_SECONDS,
        "max_history_screens": MAX_HISTORY_SCREENS,
    },
    "source_inventory_digest": status["inventory_digest"],
    "source_shard_count": status["verified_shards"],
    "source_intake_complete": True,
    "exclusions": exclusions,
    "candidates": candidates,
    "selected_episodes": [r[0]["episode_id"] for r in selected],
}
write_json(out, result)
print(result["status"], json.dumps(dict(counts), sort_keys=True), flush=True)
