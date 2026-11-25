"""Verify every retained record against the frozen selected history before Raw publication."""

import argparse
import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.config import audit_population, digest
from src.pipeline.source import feature_bytes, feature_int, records, sha256_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--source-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError("audit already exists")
manifest = json.loads(args.manifest.read_text())
rows = manifest["rows"]
if digest(rows) != manifest["candidate_digest"]:
    raise ValueError("manifest digest mismatch")
audit_population(rows)
inventory = json.loads(
    (args.source_root / "retained-source-inventory.json").read_text()
)
if inventory["candidate_digest"] != manifest["candidate_digest"]:
    raise ValueError("inventory binding mismatch")
groups = collections.defaultdict(list)
for row in rows:
    groups[row["episode_id"]].append(row)
if set(groups) != {r["episode_id"] for r in inventory["objects"]}:
    raise ValueError("episode inventory mismatch")
record_count = 0
import hashlib

for number, item in enumerate(inventory["objects"], 1):
    eid = item["episode_id"]
    path = args.source_root / item["relative_path"]
    if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
        raise ValueError("retained file mismatch")
    candidates = {r["step_id"]: r for r in groups[eid]}
    last = max(groups[eid], key=lambda r: r["step_id"])
    expected = {h["step_id"]: h for h in last["history_records"]}
    steps = []
    for features in records(path):
        step = feature_int(features, "step_id")
        steps.append(step)
        if (
            step not in expected
            or feature_bytes(features, "episode_id").decode() != eid
        ):
            raise ValueError("unexpected retained record")
        if feature_bytes(features, "goal_info").decode() != last["instruction"]:
            raise ValueError("instruction mismatch")
        width, height = (
            feature_int(features, "image/width"),
            feature_int(features, "image/height"),
        )
        pixels = feature_bytes(features, "image/encoded")
        if (width, height) != (last["width"], last["height"]) or len(
            pixels
        ) != width * height * 3:
            raise ValueError("geometry mismatch")
        if hashlib.sha256(pixels).hexdigest() != expected[step]["image_sha256"]:
            raise ValueError("screen identity mismatch")
        if step in candidates:
            row = candidates[step]
            touch = list(features["results/yx_touch"].float_list.value)
            lift = list(features["results/yx_lift"].float_list.value)
            if (
                feature_int(features, "results/action_type") != 4
                or touch != row["yx_touch"]
                or lift != row["yx_lift"]
            ):
                raise ValueError("action mismatch")
            mode = "tap" if math.dist(touch, lift) <= 0.04 else "swipe"
            if mode != row["mode"]:
                raise ValueError("action mode mismatch")
        record_count += 1
    if steps != list(range(last["step_id"] + 1)) or len(steps) != item["record_count"]:
        raise ValueError("history continuity mismatch")
    if number % 100 == 0:
        print("AUDITED", number, "episodes", record_count, "records", flush=True)
result = {
    "schema": "task486-retained-audit/1",
    "status": "PASS",
    "candidate_digest": manifest["candidate_digest"],
    "episodes": len(groups),
    "records": record_count,
    "candidates": len(rows),
    "bytes": sum(r["bytes"] for r in inventory["objects"]),
    "all_selected_history_screen_hashes_and_actions_verified": True,
}
with args.output.open("x") as f:
    json.dump(result, f, indent=2)
    f.write("\n")
print(json.dumps(result), flush=True)
