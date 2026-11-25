#!/usr/bin/env python3
"""Audit every pairable NYU scene for truncated frozen-Raw raster members."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import RAW_S3_URI
from src.pipeline.sources import RawStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=RAW_S3_URI)
    parser.add_argument(
        "--source-ledger", type=Path, default=PIPELINE_ROOT / "config/source_ledger.csv"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.source_ledger.read_text().splitlines()))
    sources = sorted(
        row["source_id"]
        for row in rows
        if row["dataset"] == "NYU_Depth_V2_raw" and int(row["paired_frames"]) >= 2
    )
    by_archive: dict[str, list[str]] = defaultdict(list)
    for source in sources:
        archive, scene = source.split(":", 1)
        by_archive[archive].append(scene)

    store = RawStore(args.raw_root)
    pattern = re.compile(r"([rd])-([0-9]+\.[0-9]+)-.*\.(ppm|pgm)$")
    bad = []
    audited = 0
    for archive_name in sorted(by_archive):
        archive = store.zip(f"NYU_Depth_V2_raw/{archive_name}")
        try:
            wanted = set(by_archive[archive_name])
            for info in archive.infolist():
                scene = str(PurePosixPath(info.filename).parent)
                if scene not in wanted:
                    continue
                match = pattern.fullmatch(PurePosixPath(info.filename).name)
                if not match:
                    continue
                audited += 1
                role = match.group(1)
                minimum = 640 * 480 * (3 if role == "r" else 2)
                if info.file_size < minimum:
                    bad.append(
                        {
                            "archive": archive_name,
                            "scene": scene,
                            "member": info.filename,
                            "role": "rgb" if role == "r" else "depth",
                            "bytes": info.file_size,
                            "minimum_pixel_bytes": minimum,
                            "crc32": f"{info.CRC:08x}",
                        }
                    )
        finally:
            archive.close()

    result = {
        "schema_version": "task47-nyu-member-integrity-audit/1",
        "source_count": len(sources),
        "archive_count": len(by_archive),
        "audited_members": audited,
        "bad_member_count": len(bad),
        "bad_source_count": len(
            {(item["archive"], item["scene"]) for item in bad}
        ),
        "bad_members": bad,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "bad_members"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
