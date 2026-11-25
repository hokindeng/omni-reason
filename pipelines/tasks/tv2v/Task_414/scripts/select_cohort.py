#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.source import canonical_json, deterministic_sample_id


def parse_spec(value: str) -> tuple[str, str, str, int]:
    fields = value.split("|", 3)
    if len(fields) != 4:
        raise argparse.ArgumentTypeError("sample spec must be STRATUM|ARCHIVE|SEQUENCE|WINDOW_INDEX")
    try:
        index = int(fields[3])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("WINDOW_INDEX must be an integer") from exc
    if index < 0 or not all(fields[:3]):
        raise argparse.ArgumentTypeError("sample spec fields must be non-empty and WINDOW_INDEX non-negative")
    return fields[0], fields[1], fields[2], index


def main() -> None:
    parser = argparse.ArgumentParser(description="Seal an explicit risk-stratified Task_414 cohort from a full annotation census")
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--sample", action="append", type=parse_spec, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    census = json.loads(args.census.read_text(encoding="utf-8"))
    if census.get("schema") != "epose-annotation-census/1" or not census.get("census_sha256"):
        raise SystemExit("invalid census manifest")
    archives = {item["archive"]: item for item in census["archives"]}
    samples = []
    windows_seen: set[tuple[str, str, int, int]] = set()
    for stratum, archive_name, sequence_name, window_index in args.sample:
        archive = archives.get(archive_name)
        if not archive:
            raise SystemExit(f"archive absent from census: {archive_name}")
        sequence = next((item for item in archive["sequences"] if item["sequence"] == sequence_name), None)
        if not sequence or sequence.get("status") != "eligible":
            raise SystemExit(f"sequence is not eligible: {archive_name}|{sequence_name}")
        windows = sequence["candidate_windows"]
        if window_index >= len(windows):
            raise SystemExit(f"window index {window_index} unavailable for {archive_name}|{sequence_name}")
        window = windows[window_index]
        identity = (archive_name, sequence_name, window["start"], window["end"])
        if identity in windows_seen:
            raise SystemExit(f"duplicate source window: {identity}")
        windows_seen.add(identity)
        candidate = {
            "archive": archive_name,
            "figshare_file_id": archive["figshare_file_id"],
            "archive_sha256": archive["sha256"],
            "sequence": sequence_name,
            "frame_ids": window["frame_ids"],
            "object_count": sequence["object_count"],
            "split": archive["split"],
            "stratum": stratum,
        }
        candidate["sample_id"] = deterministic_sample_id(candidate)
        samples.append(candidate)
    strata = [item["stratum"] for item in samples]
    if len(samples) < 6 or len(set(strata)) != len(strata):
        raise SystemExit("Gate B selection requires at least six uniquely named risk strata")
    payload = {
        "schema": "epose-selection/1",
        "census_sha256": census["census_sha256"],
        "selection_policy": "explicit archive/sequence/non-overlapping-81-frame-window specs resolved only against the sealed full-release census",
        "sample_count": len(samples),
        "samples": samples,
    }
    payload["selection_sha256"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"status": "PASS", "sample_count": len(samples), "selection_sha256": payload["selection_sha256"], "sample_ids": [item["sample_id"] for item in samples]}))


if __name__ == "__main__":
    main()
