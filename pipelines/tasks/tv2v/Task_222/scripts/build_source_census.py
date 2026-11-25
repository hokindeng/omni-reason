#!/usr/bin/env python3
"""Build the complete paired-record census from `unzip -Z1` inventories."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


MEMBER = re.compile(
    r"^images/(?P<modality>vision|touch)/(?P<object>[^/]+)/"
    r"(?P<record>rec_[^/]+)/frame(?P<frame>[0-9]+)\.jpg$"
)


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_split(
    split: str, path: Path
) -> tuple[list[dict[str, object]], dict[str, object]]:
    state: dict[tuple[str, str], dict[str, int]] = {}
    jpeg_members = 0
    malformed_jpegs: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for raw_line in stream:
            member = raw_line.strip()
            if not member.endswith(".jpg"):
                continue
            match = MEMBER.fullmatch(member)
            if match is None:
                malformed_jpegs.append(member)
                continue
            jpeg_members += 1
            key = (match.group("object"), match.group("record"))
            record = state.setdefault(key, {"vision": 0, "touch": 0})
            frame = int(match.group("frame"))
            bit = 1 << frame
            modality = match.group("modality")
            if record[modality] & bit:
                raise ValueError(f"duplicate member: {member}")
            record[modality] |= bit

    records: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    for (object_id, record_id), modalities in sorted(state.items()):
        vision = modalities["vision"]
        touch = modalities["touch"]
        union = vision | touch
        frame_count = bin(union).count("1")
        reasons = []
        if vision != touch:
            reasons.append("vision-touch-frame-set-mismatch")
        if frame_count == 0:
            reasons.append("empty")
        if frame_count and union != (1 << frame_count) - 1:
            reasons.append("non-contiguous-or-nonzero-start")
        record = {
            "split": split,
            "object_group": object_id,
            "record": record_id,
            "source_unit": f"{split}/{object_id}/{record_id}",
            "frame_count": frame_count,
            "first_frame": 0 if frame_count else None,
            "last_frame": frame_count - 1 if frame_count else None,
            "frame_set_sha256": hashlib.sha256(
                canonical_json(list(range(frame_count)))
            ).hexdigest(),
        }
        if reasons:
            rejects.append({**record, "reasons": reasons})
        else:
            records.append(record)

    summary = {
        "split": split,
        "member_inventory_bytes": path.stat().st_size,
        "member_inventory_sha256": sha256_file(path),
        "jpeg_member_count": jpeg_members,
        "record_directories": len(state),
        "eligible_records": len(records),
        "rejected_records": len(rejects),
        "paired_frames": sum(int(record["frame_count"]) for record in records),
        "minimum_frames": min(int(record["frame_count"]) for record in records),
        "maximum_frames": max(int(record["frame_count"]) for record in records),
        "malformed_jpeg_members": malformed_jpegs,
        "rejects": rejects,
    }
    return records, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seen-members", type=Path, required=True)
    parser.add_argument("--unseen-members", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seen_records, seen_summary = audit_split("seen", args.seen_members)
    unseen_records, unseen_summary = audit_split("unseen", args.unseen_members)
    records = seen_records + unseen_records
    result_without_digest = {
        "schema_version": "task222-full-source-census/1",
        "ordering": "seen before unseen; object-group and record ID ascending byte order",
        "sample_count": len(records),
        "total_paired_frames": sum(int(record["frame_count"]) for record in records),
        "splits": {"seen": seen_summary, "unseen": unseen_summary},
        "records": records,
    }
    result = {
        **result_without_digest,
        "inventory_sha256": hashlib.sha256(
            canonical_json(result_without_digest)
        ).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "schema_version": result["schema_version"],
                "sample_count": result["sample_count"],
                "total_paired_frames": result["total_paired_frames"],
                "splits": result["splits"],
                "inventory_sha256": result["inventory_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
