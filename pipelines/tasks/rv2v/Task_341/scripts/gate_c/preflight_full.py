#!/usr/bin/env python3
"""Preflight every frozen DROID Raw candidate before any Task 341 Final write."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import full_raw  # noqa: E402


SCHEMA = "rv2v-task341-full-preflight/1"
RECORD_SCHEMA = "rv2v-task341-full-preflight-record/1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_create_only(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{get_ident()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-candidates", type=int, default=59_431)
    parser.add_argument("--workers", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.summary.exists():
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        if summary.get("schema_version") != SCHEMA or summary.get("status") != "PASS":
            raise ValueError("existing summary is not a completed PASS")
        print(json.dumps(summary, sort_keys=True))
        return 0
    inventory_sha256 = sha256_file(args.inventory)
    candidates = list(full_raw.iter_candidates(args.inventory))
    if len(candidates) != args.expected_candidates:
        raise ValueError("candidate count differs")
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)

    def process(candidate: dict[str, Any]) -> dict[str, Any]:
        index = candidate["candidate_index"]
        checkpoint = args.checkpoint_root / f"{index:09d}.json"
        if checkpoint.is_file():
            record = json.loads(checkpoint.read_text(encoding="utf-8"))
            if (
                record.get("schema_version") != RECORD_SCHEMA
                or record.get("candidate_index") != index
                or record.get("inventory_sha256") != inventory_sha256
                or record.get("status") not in {"eligible", "rejected"}
            ):
                raise ValueError(f"preflight checkpoint differs: {index}")
            return record
        base = {
            "schema_version": RECORD_SCHEMA,
            "inventory_sha256": inventory_sha256,
            "candidate_index": index,
            "episode_root": candidate["episode_root"],
            "lab": candidate["lab"],
        }
        try:
            source = full_raw.resolve_source(candidate, args.cache_root)
            signals, alignment = full_raw.load_aligned_signals(
                source["h5_path"], source["camera_serial"]
            )
            start, magnitude = full_raw.select_episode_window(signals)
            selected = signals["rgb_step_index"][start:start + full_raw.render.FRAME_COUNT]
            record = {
                **base,
                "status": "eligible",
                "source_id": source["metadata"]["uuid"],
                "camera_serial": source["camera_serial"],
                "mp4_object": source["mp4_object"],
                "selected_start": start,
                "selected_rgb_first": int(selected[0]),
                "selected_rgb_last": int(selected[-1]),
                "alignment": alignment,
                "magnitude": magnitude,
            }
        except full_raw.EpisodeRejected as error:
            record = {
                **base,
                "status": "rejected",
                "rejected_reason": error.reason,
                "rejected_detail": error.detail,
            }
        write_json_create_only(checkpoint, record)
        print(json.dumps({
            "event": "preflight", "candidate_index": index, "status": record["status"],
            "reason": record.get("rejected_reason"),
        }, sort_keys=True), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(process, candidates))
    records.sort(key=lambda value: value["candidate_index"])
    eligible = [value["candidate_index"] for value in records if value["status"] == "eligible"]
    rejected = Counter(
        value["rejected_reason"] for value in records if value["status"] == "rejected"
    )
    eligible_digest = hashlib.sha256(
        json.dumps(eligible, separators=(",", ":")).encode()
    ).hexdigest()
    summary = {
        "schema_version": SCHEMA,
        "status": "PASS",
        "inventory_file": str(args.inventory),
        "inventory_sha256": inventory_sha256,
        "candidate_count": len(records),
        "eligible_count": len(eligible),
        "rejected_count": len(records) - len(eligible),
        "rejected_reasons": dict(sorted(rejected.items())),
        "eligible_candidate_indices": eligible,
        "eligible_candidate_indices_sha256": eligible_digest,
        "checkpoint_schema": RECORD_SCHEMA,
    }
    write_json_create_only(args.summary, summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
