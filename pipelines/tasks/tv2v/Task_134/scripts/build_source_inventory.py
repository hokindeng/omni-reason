#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


EXPECTED_COUNT = 4_408
ARCHIVE_NAME = "encoded_train.tar.gz"
ARCHIVE_BYTES = 14_982_403_670
ARCHIVE_SHA256 = "73ea4d606316575970115c8683f737b805808288b8145974dd460ce7d4bbaa56"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Task 134's complete content-addressed X-TRAIN source inventory"
    )
    parser.add_argument("--records-jsonl", type=Path, required=True)
    parser.add_argument("--official-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.official_url.startswith("https://"):
        raise SystemExit("--official-url must use https://")
    records = [
        json.loads(line)
        for line in args.records_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records.sort(key=lambda item: item["member"].encode("utf-8"))
    if len(records) != EXPECTED_COUNT:
        raise ValueError(f"expected {EXPECTED_COUNT} source records, found {len(records)}")
    candidates = []
    seen_sequences: set[str] = set()
    for index, record in enumerate(records):
        source_id = record["member"]
        parts = PurePosixPath(source_id).parts
        if len(parts) != 3 or parts[0] != "encoded_train":
            raise ValueError(f"unexpected source path: {source_id}")
        frame_hashes = record["frame_rgb_sha256"]
        sequence = hashlib.sha256(
            b"".join(bytes.fromhex(value) for value in frame_hashes)
        ).hexdigest()
        if sequence != record["full_rgb_sequence_sha256"]:
            raise ValueError(f"source sequence digest mismatch: {source_id}")
        if sequence in seen_sequences:
            raise ValueError(f"duplicate source sequence: {source_id}")
        seen_sequences.add(sequence)
        candidates.append(
            {
                "index": index,
                "source_id": source_id,
                "source_scene_group": parts[1],
                "member_bytes": record["member_size"],
                "member_sha256": record["file_sha256"],
                "width": record["dimensions"][0][0],
                "height": record["dimensions"][0][1],
                "num_frames": record["decoded_frames"],
                "frame_rgb_sha256": frame_hashes,
                "source_sequence_sha256": sequence,
                "mean_adjacent_luma_mad": record["mean_adjacent_luma_mad"],
                "max_adjacent_luma_mad": record["max_adjacent_luma_mad"],
                "max_adjacent_luma_mad_boundary": record[
                    "max_adjacent_luma_mad_boundary"
                ],
            }
        )
    inventory = {
        "schema_version": "task134-source-inventory/1",
        "task": {"id": "Task_134", "name": "video_frame_interpolation"},
        "source_archive": {
            "name": ARCHIVE_NAME,
            "bytes": ARCHIVE_BYTES,
            "sha256": ARCHIVE_SHA256,
            "official_url": args.official_url,
        },
        "candidate_order": "source_id UTF-8 byte order",
        "candidate_count": len(candidates),
        "total_source_bytes": sum(item["member_bytes"] for item in candidates),
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate_count": len(candidates),
                "total_source_bytes": inventory["total_source_bytes"],
                "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
