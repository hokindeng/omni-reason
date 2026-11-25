import argparse
import collections
import gzip
import hashlib
import json
import math
import re
import struct
from pathlib import Path

import google_crc32c
from tfrecord import example_pb2


def tfrecord_loader(path, index, compression_type):
    def masked(b):
        x = google_crc32c.value(b)
        return (((x >> 15) | (x << 17)) + 0xA282EAD8) & 0xFFFFFFFF

    with gzip.open(path, "rb") as f:
        while True:
            size = f.read(8)
            if not size:
                break
            if len(size) != 8:
                raise ValueError("truncated TFRecord length")
            crc = f.read(4)
            if len(crc) != 4 or struct.unpack("<I", crc)[0] != masked(size):
                raise ValueError("TFRecord length CRC")
            n = struct.unpack("<Q", size)[0]
            if n > 100 * 1024**2:
                raise ValueError("TFRecord record exceeds inspection bound")
            b = f.read(n)
            crc = f.read(4)
            if len(b) != n or len(crc) != 4 or struct.unpack("<I", crc)[0] != masked(b):
                raise ValueError("TFRecord payload CRC")
            ex = example_pb2.Example()
            ex.ParseFromString(b)
            r = {}
            for k, v in ex.features.feature.items():
                kind = v.WhichOneof("kind")
                if kind == "bytes_list":
                    values = list(v.bytes_list.value)
                    r[k] = values[0] if len(values) == 1 else values
                elif kind == "int64_list":
                    r[k] = list(v.int64_list.value)
                elif kind == "float_list":
                    r[k] = list(v.float_list.value)
                else:
                    r[k] = b""
            yield r


parser = argparse.ArgumentParser(
    description="Audit the frozen source universe and enforce K=3"
)
parser.add_argument("--inventory", required=True, type=Path)
parser.add_argument("--source-root", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError("census output already exists")
inventory = json.loads(args.inventory.read_text())
EP = collections.defaultdict(list)
counts = collections.Counter()
unsafe_goal = re.compile(
    r"password|passcode|sign[ -]?(?:in|up)|log[ -]?in|account|email|gmail|message|contact|credit card|payment|bank|captcha|verification code",
    re.IGNORECASE,
)
unsafe_screen = re.compile(
    r"password|passcode|verification code|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|\b\d{9,}\b",
    re.IGNORECASE,
)
for item in inventory:
    name = item["name"]
    p = args.source_root / name.split("/")[1] / name.split("/")[-1]
    receipt = json.loads(p.with_name(p.name + ".receipt.json").read_text())
    if receipt["source_name"] != name or receipt["generation"] != item["generation"]:
        raise ValueError("source receipt identity mismatch")
    hsh = hashlib.sha256()
    with p.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b""):
            hsh.update(chunk)
    if p.stat().st_size != receipt["bytes"] or hsh.hexdigest() != receipt["sha256"]:
        raise ValueError("source file integrity mismatch")
    for idx, r in enumerate(tfrecord_loader(str(p), None, compression_type="gzip")):

        def n(k, r=r):
            return int(r[k][0])

        def txt(k, r=r):
            x = r.get(k, b"")
            if isinstance(x, bytes):
                return x.decode("utf-8", errors="strict")
            return " ".join(
                v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
                for v in x
            )

        eid = txt("episode_id")
        goal = txt("goal_info")
        h, w, c = n("image/height"), n("image/width"), n("image/channels")
        img = r["image/encoded"]
        actual = len(img)
        bad = []
        if unsafe_goal.search(goal):
            bad.append("sensitive_goal")
        if unsafe_screen.search(
            txt("image/ui_annotations_text") + " " + txt("results/type_action")
        ):
            bad.append("sensitive_screen_or_type")
        if actual != h * w * c or c != 3:
            bad.append("invalid_raw_rgb_size")
        touch = [float(v) for v in r["results/yx_touch"]]
        lift = [float(v) for v in r["results/yx_lift"]]
        if n("results/action_type") == 4 and (
            len(touch) != 2
            or len(lift) != 2
            or not all(math.isfinite(v) and 0 <= v <= 1 for v in touch + lift)
        ):
            bad.append("invalid_dual_point")
        row = {
            "subset": name.split("/")[1],
            "episode_id": eid,
            "step_id": n("step_id"),
            "episode_length": n("episode_length"),
            "instruction": goal if not bad else None,
            "source_shard": name,
            "source_generation": item["generation"],
            "record_index": idx,
            "height": h,
            "width": w,
            "action_type": n("results/action_type"),
            "yx_touch": touch,
            "yx_lift": lift,
            "image_sha256": hashlib.sha256(img).hexdigest(),
            "excluded": bad,
        }
        EP[eid].append(row)
        counts["records"] += 1
    print("SCANNED", name, "records", counts["records"], flush=True)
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
    selected += episodes[:3]
    counts["exclude_episode_cap"] += max(0, len(episodes) - 3)
candidates = []
for rows in selected:
    for pos, r in enumerate(rows):
        if pos < 1 or r["action_type"] != 4:
            continue
        if len({x["image_sha256"] for x in rows[: pos + 1]}) < 2:
            counts["exclude_unchanged_history"] += 1
            continue
        dist = math.dist(r["yx_touch"], r["yx_lift"])
        mode = "tap" if dist <= 0.04 else "swipe"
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
        "episodes_after_K3": len(selected),
        "eligible_samples": len(candidates),
    }
)
out = args.output
result = {
    "status": "CAPACITY_GO" if len(candidates) >= 1000 else "CAPACITY_NO_GO",
    "counts": dict(counts),
    "exclusions": exclusions,
    "candidates": candidates,
    "selected_episodes": [r[0]["episode_id"] for r in selected],
}
with out.open("x") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
    f.write("\n")
print(result["status"], json.dumps(dict(counts), sort_keys=True), flush=True)
