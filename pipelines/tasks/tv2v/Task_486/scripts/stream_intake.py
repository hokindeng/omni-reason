"""Stream generation-pinned AITW shards into a bounded, resumable metadata index."""

import argparse
import base64
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

from tfrecord import example_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.config import digest
from src.pipeline.source import masked_crc

SENSITIVE_GOAL = re.compile(
    r"password|passcode|sign[ -]?(?:in|up)|log[ -]?in|account|email|gmail|message|contact|credit card|payment|bank|captcha|verification code",
    re.IGNORECASE,
)
SENSITIVE_TEXT = re.compile(
    r"password|passcode|verification code|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|\b\d{9,}\b",
    re.IGNORECASE,
)


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()
        self.md5 = hashlib.md5()
        self.size = 0

    def read(self, n=-1):
        data = self.stream.read(n)
        self.sha.update(data)
        self.md5.update(data)
        self.size += len(data)
        return data


def stream_records(stream, with_frame=False):
    with gzip.GzipFile(fileobj=stream, mode="rb") as f:
        while True:
            size = f.read(8)
            if not size:
                return
            crc = f.read(4)
            if (
                len(size) != 8
                or len(crc) != 4
                or struct.unpack("<I", crc)[0] != masked_crc(size)
            ):
                raise ValueError("TFRecord length CRC mismatch")
            length_crc = crc
            n = struct.unpack("<Q", size)[0]
            if n > 100 * 1024**2:
                raise ValueError("oversized record")
            data, crc = f.read(n), f.read(4)
            if (
                len(data) != n
                or len(crc) != 4
                or struct.unpack("<I", crc)[0] != masked_crc(data)
            ):
                raise ValueError("TFRecord payload CRC mismatch")
            ex = example_pb2.Example()
            ex.ParseFromString(data)
            yield (
                (ex.features.feature, size + length_crc + data + crc)
                if with_frame
                else ex.features.feature
            )


def inspect_features(f, item, index):
    def integer(key):
        values = f[key].int64_list.value
        if len(values) != 1:
            raise ValueError("non-scalar integer")
        return int(values[0])

    def text(key):
        return " ".join(
            x.decode("utf-8", errors="strict") for x in f[key].bytes_list.value
        )

    eid, goal = text("episode_id"), text("goal_info")
    height, width, channels = (
        integer("image/height"),
        integer("image/width"),
        integer("image/channels"),
    )
    values = f["image/encoded"].bytes_list.value
    if len(values) != 1:
        raise ValueError("non-scalar image")
    pixels = values[0]
    reasons = []
    if SENSITIVE_GOAL.search(goal):
        reasons.append("sensitive_goal")
    if SENSITIVE_TEXT.search(
        text("image/ui_annotations_text") + " " + text("results/type_action")
    ):
        reasons.append("sensitive_screen_or_type")
    if len(pixels) != height * width * channels or channels != 3:
        reasons.append("invalid_raw_rgb_size")
    touch, lift = (
        list(f["results/yx_touch"].float_list.value),
        list(f["results/yx_lift"].float_list.value),
    )
    action = integer("results/action_type")
    if action == 4 and (
        len(touch) != 2
        or len(lift) != 2
        or not all(math.isfinite(x) and 0 <= x <= 1 for x in touch + lift)
    ):
        reasons.append("invalid_dual_point")
    return {
        "subset": item["name"].split("/")[1],
        "episode_id": eid,
        "step_id": integer("step_id"),
        "episode_length": integer("episode_length"),
        "instruction": None if reasons else goal,
        "source_shard": item["name"],
        "source_generation": item["generation"],
        "record_index": index,
        "height": height,
        "width": width,
        "action_type": action,
        "yx_touch": touch,
        "yx_lift": lift,
        "image_sha256": hashlib.sha256(pixels).hexdigest(),
        "excluded": reasons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--cached-source", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = json.loads(args.inventory.read_text())
    identity = digest(items)
    if len({i["name"] for i in items}) != len(items):
        raise ValueError("duplicate intake key")
    args.index.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.index)
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS shards (name TEXT PRIMARY KEY,generation TEXT NOT NULL,bytes INTEGER NOT NULL,sha256 TEXT NOT NULL,records INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS records (shard TEXT NOT NULL,record_index INTEGER NOT NULL,episode_id TEXT NOT NULL,payload BLOB NOT NULL,PRIMARY KEY(shard,record_index));
        CREATE INDEX IF NOT EXISTS records_episode ON records(episode_id);
    """)
    old = db.execute(
        "SELECT value FROM metadata WHERE key='inventory_digest'"
    ).fetchone()
    if old is not None and old[0] != identity:
        raise ValueError("index belongs to another intake")
    db.execute(
        "INSERT OR IGNORE INTO metadata VALUES ('inventory_digest',?)", (identity,)
    )
    db.commit()
    completed = {r[0] for r in db.execute("SELECT name FROM shards")}
    totals = list(
        db.execute(
            "SELECT COUNT(*),COALESCE(SUM(bytes),0),COALESCE(SUM(records),0) FROM shards"
        ).fetchone()
    )
    failures = []
    start = time.monotonic()
    start_bytes = totals[1]

    def status(state):
        elapsed = time.monotonic() - start
        rate = (totals[1] - start_bytes) / max(elapsed, 0.001)
        report = {
            "schema": "task486-streaming-intake-status/1",
            "state": state,
            "inventory_digest": identity,
            "planned_shards": len(items),
            "planned_bytes": sum(int(i["size"]) for i in items),
            "verified_shards": totals[0],
            "verified_bytes": totals[1],
            "records": totals[2],
            "failures": failures,
            "bytes_per_second_this_session": rate,
            "estimated_remaining_seconds": (
                sum(int(i["size"]) for i in items) - totals[1]
            )
            / rate
            if rate
            else None,
            "selected_population_not_yet_frozen": True,
        }
        temporary = args.status.with_suffix(".partial")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        os.replace(temporary, args.status)

    def inspect(item):
        rows = []
        cache = None
        if args.cached_source:
            cache = (
                args.cached_source
                / item["name"].split("/")[1]
                / item["name"].split("/")[2]
            )
        url = (
            "https://storage.googleapis.com/download/storage/v1/b/gresearch/o/"
            + urllib.parse.quote(item["name"], safe="")
            + "?alt=media&generation="
            + item["generation"]
        )
        for attempt in range(3):
            rows.clear()
            try:
                response = (
                    cache.open("rb")
                    if cache and cache.exists()
                    else urllib.request.urlopen(url, timeout=120)
                )
                with response:
                    stream = HashReader(response)
                    for index, features in enumerate(stream_records(stream)):
                        row = inspect_features(features, item, index)
                        encoded = zlib.compress(
                            json.dumps(
                                row, separators=(",", ":"), ensure_ascii=False
                            ).encode(),
                            3,
                        )
                        rows.append((item["name"], index, row["episode_id"], encoded))
                    if stream.read(1):
                        raise ValueError("trailing unconsumed source bytes")
                if (
                    stream.size != int(item["size"])
                    or base64.b64encode(stream.md5.digest()).decode() != item["md5Hash"]
                ):
                    raise ValueError("publisher source MD5/size mismatch")
                return item, rows, stream.sha.hexdigest()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    status("RUNNING")
    print(
        "INTAKE_START",
        len(items),
        "shards",
        len(completed),
        "already_verified",
        flush=True,
    )
    # At most workers*2 in-flight results; slow shards cannot accumulate an unbounded result queue.
    pending_items = iter(i for i in items if i["name"] not in completed)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}
        for item in [next(pending_items, None) for _ in range(args.workers)]:
            if item is not None:
                active[pool.submit(inspect, item)] = item
        while active:
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                item = active.pop(future)
                try:
                    item, rows, sha = future.result()
                    with db:
                        db.executemany("INSERT INTO records VALUES (?,?,?,?)", rows)
                        db.execute(
                            "INSERT INTO shards VALUES (?,?,?,?,?)",
                            (
                                item["name"],
                                item["generation"],
                                int(item["size"]),
                                sha,
                                len(rows),
                            ),
                        )
                    totals[0] += 1
                    totals[1] += int(item["size"])
                    totals[2] += len(rows)
                    if totals[0] % 25 == 0:
                        print(
                            "VERIFIED",
                            totals[0],
                            "shards",
                            totals[2],
                            "records",
                            totals[1],
                            "bytes",
                            flush=True,
                        )
                    del rows
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                    failures.append(
                        {
                            "shard": item["name"],
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    )
                    print("SHARD_FAILED", item["name"], type(exc).__name__, flush=True)
                status("RUNNING")
                next_item = next(pending_items, None)
                if next_item is not None:
                    active[pool.submit(inspect, next_item)] = next_item
            db.execute("PRAGMA wal_checkpoint(PASSIVE)")
    state = "PASS" if totals[0] == len(items) and not failures else "INCOMPLETE"
    status(state)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    print("INTAKE_" + state, totals, flush=True)
    if state != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
