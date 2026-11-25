#!/usr/bin/env python3
"""EC2-only source freezer for a small, reproducible OpenVidHD cohort.

The script uses remotezip HTTP Range requests. It never downloads a complete
OpenVid ZIP; only selected member bytes are materialized and hashed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = "d8a63bd22989c80b5734ec2bb989f4e1b61a5807"
BASE = "https://huggingface.co/datasets/nkp37/OpenVid-1M/resolve/" + REVISION


def split_for(name: str) -> str:
    bucket = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % 1000
    return "train" if bucket < 800 else "validation" if bucket < 900 else "test"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_names(index: list[dict], per_split: int) -> list[dict]:
    selected: list[dict] = []
    counts = {"train": 0, "validation": 0, "test": 0}
    for group in index:
        for part, names in group.items():
            for name in names:
                split = split_for(name)
                if counts[split] >= per_split:
                    continue
                selected.append({"video": name, "part": part, "split": split,
                                 "filename_sha256": hashlib.sha256(name.encode()).hexdigest()})
                counts[split] += 1
                if all(value >= per_split for value in counts.values()):
                    return selected
    raise RuntimeError(f"could not find {per_split} names in each split: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=4)
    parser.add_argument("--s3", help="staging S3 prefix when an EC2 role is available")
    parser.add_argument("--upload-map", type=Path, help="JSON map of relative output path to presigned PUT URL")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    subprocess.run(["python3", "-m", "pip", "install", "--quiet", "remotezip"], check=True)
    index_url = f"{BASE}/OpenVidHD/OpenVidHD.json"
    with urlopen(index_url) as response:
        index = json.load(response)
    selected = select_names(index, args.per_split)
    manifest = {"schema": "task540-source-freeze/1", "task_id": "Task_540",
                "dataset": "nkp37/OpenVid-1M", "revision": REVISION,
                "selection": {"algorithm": "sha256(video filename) mod 1000",
                              "per_split": args.per_split}, "items": []}
    from remotezip import RemoteZip
    for item in selected:
        part_number = re.sub(r"^part", "", item["part"])
        archive_url = f"{BASE}/OpenVidHD/OpenVidHD_part_{part_number}.zip"
        target = args.output / item["split"] / item["video"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with RemoteZip(archive_url) as archive:
            with archive.open(item["video"]) as source, target.open("wb") as dest:
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    dest.write(block)
        item["content_sha256"] = sha256_file(target)
        item["bytes"] = target.stat().st_size
        manifest["items"].append(item)
    manifest["counts"] = {split: sum(item["split"] == split for item in manifest["items"])
                           for split in ("train", "validation", "test")}
    manifest_path = args.output / "source-freeze.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.s3:
        subprocess.run(["aws", "s3", "cp", str(manifest_path), f"{args.s3}/source-freeze.json", "--only-show-errors"], check=True)
        subprocess.run(["aws", "s3", "sync", str(args.output), f"{args.s3}/sources", "--only-show-errors"], check=True)
    if args.upload_map:
        upload_map = json.loads(args.upload_map.read_text())
        for relative, url in upload_map.items():
            source = args.output / relative
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--upload-file", str(source), url], check=True)
    print(json.dumps({"manifest": str(manifest_path), "s3": args.s3, "counts": manifest["counts"]}))


if __name__ == "__main__":
    main()
