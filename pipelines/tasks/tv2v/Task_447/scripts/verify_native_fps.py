#!/usr/bin/env python3
"""EC2-only native-FPS repair regression; never publishes Validation or Final."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.config import GATE_B_INDICES
from src.pipeline.inventory import load_inventory
from src.pipeline.pipeline import generate


def hashes(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--profile")
    args = parser.parse_args()
    inv = load_inventory(ROOT / "source_manifests/vfx-inventory.json.gz")
    census = json.loads((ROOT / "verification/native_fps_census.json").read_text())
    indices = sorted(set(census["affected_indices"]) | set(GATE_B_INDICES) | {38})
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    client = boto3.Session(profile_name=args.profile, region_name="us-east-2").client("s3")
    first = args.output_root / "first"
    second = args.output_root / "reproduction"
    generate(inv, indices, first, commit, client)
    before = hashes(first)
    resumed = generate(inv, indices, first, commit, client)
    assert all(row["status"] == "skipped-valid" for row in resumed)
    assert before == hashes(first), "resume changed payloads"
    generate(inv, indices, second, commit, client)
    assert before == hashes(second), "fresh reproduction changed payloads"
    print(json.dumps({"status": "PASS", "scope": "engineering-regression-only", "indices": indices,
                      "samples": len(indices), "byte_identical_files": len(before), "commit": commit}))


if __name__ == "__main__":
    main()
