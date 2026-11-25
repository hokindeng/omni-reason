#!/usr/bin/env python3
"""Freeze exact identity and decoded quality for selected ChronoMagic frame materializations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from PIL import Image

from src.pipeline.pipeline import _gray_pixels_pillow, _pixel_quality


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit(path_string: str) -> dict:
    path = Path(path_string)
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        rgb_sha256 = hashlib.sha256(rgb.tobytes()).hexdigest()
    return {
        "relative_key": "/".join(path.parts[-4:]),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "width": width,
        "height": height,
        "source_decoded_rgb_sha256": rgb_sha256,
        "quality": _pixel_quality(_gray_pixels_pillow(path)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exact-audit", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    exact = json.loads(args.exact_audit.read_text())
    selected = [row for row in exact["rows"] if row["exact_pass"]]
    paths = []
    for row in selected:
        frame_root = args.raw_root / "chronomagic-cc-by-4-v1" / "frames" / row["video_id"]
        paths.extend(frame_root / f"frame_{ordinal:09d}.png" for ordinal in range(row["start_frame"], row["start_frame"] + 48))
    if len(paths) != len(set(paths)):
        raise ValueError("selected materialized frames are reused")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(_audit, map(str, sorted(paths)), chunksize=4))
    payload = {
        "schema_version": "task37-chronomagic-materialized-frame-audit/1.0.0",
        "selected_sample_count": len(selected), "frame_count": len(rows), "rows": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"selected_sample_count": len(selected), "frame_count": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
