#!/usr/bin/env python3
"""Build the deterministic SA-FARI source census and Gate B selection."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.sources import load_candidates, select_gate_b  # noqa: E402


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = load_candidates(args.annotation_root)
    records = []
    for candidate in candidates:
        records.append({
            "ordinal": candidate.ordinal,
            "split": candidate.split,
            "video_name": candidate.video_name,
            "location_id": str(candidate.video.get("location_id")),
            "frames": int(candidate.video["length"]),
            "duration_seconds": round(int(candidate.video["length"]) / 6, 6),
            "source_fps": candidate.video.get("video_fps"),
            "source_num_frames": candidate.video.get("video_num_frames"),
            "species": sorted({str(annotation["noun_phrase"]) for annotation in candidate.annotations}),
            "masklet_count": len(candidate.annotations),
            "annotated_frames": sum(
                any(annotation["segmentations"][index] is not None for annotation in candidate.annotations)
                for index in range(int(candidate.video["length"]))
            ),
        })
    gate_b = select_gate_b(candidates)
    report = {
        "schema_version": "task556-safari-source-inventory/1",
        "candidate_count": len(records),
        "split_counts": dict(sorted(Counter(row["split"] for row in records).items())),
        "location_count": len({row["location_id"] for row in records}),
        "species_count": len({species for row in records for species in row["species"]}),
        "masklet_count": sum(row["masklet_count"] for row in records),
        "gate_b_video_names": [candidate.video_name for candidate in gate_b],
        "records": records,
    }
    report["inventory_sha256"] = hashlib.sha256(canonical(report)).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("candidate_count", "split_counts", "location_count", "species_count", "masklet_count", "inventory_sha256")}, sort_keys=True))


if __name__ == "__main__":
    main()
