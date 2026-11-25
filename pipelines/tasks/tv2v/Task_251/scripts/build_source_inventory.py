#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

REPO = "cadene/droid"
REVISION = "c8fbc029c9786fd4377ea20d9535e86d88199c0f"
VIEWS = ("observation.images.exterior_image_2_left", "observation.images.wrist_image_left")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for item in HfApi().list_repo_tree(REPO, repo_type="dataset", revision=REVISION,
                                       recursive=True, expand=False):
        if isinstance(item, RepoFile) and any(f"/{view}/" in item.path for view in VIEWS):
            rows.append({"repo": REPO, "revision": REVISION, "path": item.path,
                         "bytes": item.size, "lfs_sha256": getattr(item.lfs, "sha256", None)})
    rows.sort(key=lambda row: row["path"].encode())
    by_episode = {}
    for row in rows:
        episode = row["path"].rsplit("/", 1)[-1]
        view = row["path"].split("/")[-2]
        if view in by_episode.setdefault(episode, {}):
            raise SystemExit(f"duplicate view: {episode} {view}")
        by_episode[episode][view] = row
    bad = [episode for episode, views in by_episode.items() if set(views) != set(VIEWS)]
    if bad:
        raise SystemExit(f"unpaired episodes: {len(bad)} first={bad[0]}")
    payload = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                       for row in rows)
    args.output.write_bytes(payload)
    print(json.dumps({"schema_version": "task251-hf-source-inventory/1", "repo": REPO,
                      "revision": REVISION, "episodes": len(by_episode), "objects": len(rows),
                      "bytes": sum(row["bytes"] for row in rows),
                      "sha256": hashlib.sha256(payload).hexdigest()}, sort_keys=True))

if __name__ == "__main__":
    main()
