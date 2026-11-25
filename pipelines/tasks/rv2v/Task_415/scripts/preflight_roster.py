#!/usr/bin/env python3
"""Freeze the selected ZIP64 member inventory and prove sparse disk sufficiency."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from src.pipeline.identity import canonical_digest, write_json_create_only  # noqa: E402
from src.pipeline.remote_zip import HTTPRangeSource, RemoteZipIndex  # noqa: E402
from src.pipeline.source_inventory import ARCHIVE_BY_SESSION, discover_sequences  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roster = json.loads(args.roster.read_text(encoding="utf-8"))
    rows = roster.get("sequences")
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("Gate B roster must contain exactly eight sequences")
    entries = []
    for row in rows:
        archive = ARCHIVE_BY_SESSION[row["session"]]
        source = HTTPRangeSource(archive.url)
        if source.size != archive.bytes:
            raise ValueError(f"official archive size drift: {archive.session}")
        index = RemoteZipIndex.load(source)
        matches = [
            item for item in discover_sequences(index, archive.session)
            if item.activity == row["activity"]
        ]
        if len(matches) != 1:
            raise ValueError(f"formal sequence is absent or ambiguous: {archive.session}/{row['activity']}")
        sequence = matches[0]
        declared_archive_activity = row.get("archive_member_activity", row["activity"])
        if declared_archive_activity != sequence.archive_activity:
            raise ValueError(
                "roster archive activity differs from the frozen mapping: "
                f"{archive.session}/{row['activity']} -> {declared_archive_activity} "
                f"!= {sequence.archive_activity}"
            )
        entries.append(
            {
                "archive": archive.to_dict(),
                "publisher_identity_probe": {
                    "method": source.probe_method,
                    "resolved_url": source.resolved_url,
                    "content_length": source.size,
                    "etag": source.etag,
                },
                "sequence_key": sequence.sequence_key,
                "archive_member_activity": sequence.archive_activity,
                "members": [
                    {
                        "path": member.name,
                        "central_directory_crc32": member.crc32_hex,
                        "compressed_bytes": member.compressed_size,
                        "uncompressed_bytes": member.uncompressed_size,
                        "compression_method": member.compression_method,
                    }
                    for member in sequence.members
                ],
            }
        )
    compressed = sum(item["compressed_bytes"] for row in entries for item in row["members"])
    uncompressed = sum(item["uncompressed_bytes"] for row in entries for item in row["members"])
    free = shutil.disk_usage(args.work_root).free
    required_free = uncompressed + 15_000_000_000
    if free < required_free:
        raise OSError(
            f"sparse roster needs {required_free} free bytes including margin; only {free} available"
        )
    report = {
        "schema": "eventkitchen-gate-b-roster-preflight/1",
        "sparse_member_count": len(entries) * 5,
        "archive_count": len(entries),
        "entries": entries,
        "compressed_bytes": compressed,
        "uncompressed_bytes": uncompressed,
        "free_bytes_before_extraction": free,
        "required_free_bytes": required_free,
        "disk_sufficient": True,
    }
    report["inventory_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(report["inventory_digest"])


if __name__ == "__main__":
    main()
