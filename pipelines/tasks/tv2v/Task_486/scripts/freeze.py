"""Freeze the deterministic candidate manifest and exact-eight risk cohort."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.config import (
    MAX_HISTORY_SCREENS,
    MAX_VIDEO_SECONDS,
    balanced_split_assignment,
    digest,
    freeze_candidates,
    read_json,
    select_review,
    write_json,
)

parser = argparse.ArgumentParser()
parser.add_argument("--census", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--balanced-groups", action="store_true")
args = parser.parse_args()
census = read_json(args.census)
assignment = (
    balanced_split_assignment(census["candidates"]) if args.balanced_groups else None
)
episode_cap = census.get("selection_policy", {}).get("episode_cap_per_instruction", 3)
rows = freeze_candidates(census, assignment, episode_cap=episode_cap)
manifest = {
    "candidate_digest": digest(rows),
    "rows": rows,
    "selection_policy": {
        "episode_cap_per_instruction": episode_cap,
        "allowed_target_modes": ["tap"],
        "max_video_seconds": MAX_VIDEO_SECONDS,
        "max_history_screens": MAX_HISTORY_SCREENS,
    },
    "review_ids": [r["sample_id"] for r in select_review(rows)],
}
if assignment is not None:
    manifest["split_assignment"] = assignment
for key in ("source_inventory_digest", "source_shard_count", "source_intake_complete"):
    if key in census:
        manifest[key] = census[key]
write_json(args.output, manifest)
print(
    json.dumps(
        {
            "candidate_digest": manifest["candidate_digest"],
            "samples": len(rows),
            "review_ids": manifest["review_ids"],
        }
    )
)
