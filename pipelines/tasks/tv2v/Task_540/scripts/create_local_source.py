#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np

GENERATOR_VERSION = "task540-local-clean-source/1"

def split_for(name: str) -> str:
    bucket = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % 1000
    return "train" if bucket < 800 else "validation" if bucket < 900 else "test"

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--per-split", type=int, default=4)
    ap.add_argument("--frames", type=int, default=24)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = []
    counts = {"train": 0, "validation": 0, "test": 0}
    index = 0
    while min(counts.values()) < args.per_split:
        name = f"synthetic_scene_{index:03d}.mp4"
        split = split_for(name)
        index += 1
        if counts[split] >= args.per_split:
            continue
        selected.append((name, split, index - 1)); counts[split] += 1
    for name, split, seed in selected:
        path = args.output / split / name; path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 29.97, (320, 180))
        if not writer.isOpened(): raise RuntimeError("failed to open local source writer")
        for frame_id in range(args.frames):
            yy, xx = np.mgrid[0:180, 0:320]
            frame = np.zeros((180, 320, 3), np.uint8)
            frame[..., 0] = (xx + 3 * frame_id + seed * 11) % 256
            frame[..., 1] = (yy * 2 + seed * 17) % 256
            frame[..., 2] = ((xx // 8 + yy // 6 + frame_id * 5 + seed * 7) % 2) * 255
            cx = 40 + ((frame_id * (2 + seed % 3) + seed * 13) % 240)
            cv2.circle(frame, (int(cx), 92), 28, (240, 30 + (seed * 19) % 180, 220), -1)
            cv2.line(frame, (0, 20 + seed % 70), (319, 150 + seed % 25), (20, 245, 35), 2)
            writer.write(frame)
        writer.release()
    manifest = {"schema": "task540-local-source-freeze/1", "task_id": "Task_540",
                "generator": GENERATOR_VERSION, "dimensions": [320, 180], "fps": 29.97,
                "frames": args.frames, "license": "original deterministic synthetic content",
                "split_rule": "sha256(filename) mod 1000: train<800, validation<900, test>=900", "items": []}
    for name, split, _ in selected:
        path = args.output / split / name
        manifest["items"].append({"video": name, "split": split, "relative_path": str(path.relative_to(args.output)), "bytes": path.stat().st_size, "content_sha256": file_sha256(path), "filename_sha256": hashlib.sha256(name.encode()).hexdigest()})
    manifest["counts"] = counts
    (args.output / "source-freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "counts": counts, "manifest": str(args.output / 'source-freeze.json')}))

if __name__ == "__main__":
    main()
