#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.source import canonical_json, census_archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Census complete per-sequence E-POSE annotation intersections and strict 81-frame windows")
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--unrar", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", action="append", dest="archives")
    args = parser.parse_args()
    release_path = ROOT / "source_release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    selected = set(args.archives or [item["name"] for item in release["files"]])
    unknown = selected - {item["name"] for item in release["files"]}
    if unknown:
        raise SystemExit(f"unknown frozen release archives: {sorted(unknown)}")
    archives = [census_archive(args.unrar, args.archive_dir / item["name"], item) for item in release["files"] if item["name"] in selected]
    payload = {
        "schema": "epose-annotation-census/1",
        "release_sha256": hashlib.sha256(canonical_json(release)).hexdigest(),
        "archive_count": len(archives),
        "archives": archives,
    }
    payload["census_sha256"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"status": "PASS", "archive_count": len(archives), "census_sha256": payload["census_sha256"]}))


if __name__ == "__main__":
    main()
