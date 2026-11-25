#!/usr/bin/env python3
"""Audit Task 338 four-file media, Metadata 1.2, and outside-HUD alignment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from core.base import validate_metadata_set  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_rgb(path: Path, output: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", str(output)], check=True)


def outside_hud_equal(input_path: Path, target_path: Path) -> tuple[bool, int]:
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp) / "a.rgb"; b = Path(tmp) / "b.rgb"
        decode_rgb(input_path, a); decode_rgb(target_path, b)
        aa = a.read_bytes(); bb = b.read_bytes()
    frame_size = 320 * 320 * 3
    if len(aa) != 36 * frame_size or len(bb) != len(aa):
        return False, -1
    changed_inside = 0
    for frame in range(36):
        offset = frame * frame_size
        for y in range(320):
            for x in range(320):
                i = offset + (y * 320 + x) * 3
                same = aa[i:i+3] == bb[i:i+3]
                inside = 6 <= x < 314 and 6 <= y < 64
                if not inside and not same:
                    return False, changed_inside
                if inside and not same:
                    changed_inside += 1
    return changed_inside > 0, changed_inside


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = sorted(x for x in args.sample_root.iterdir() if x.is_dir() and not x.name.startswith("."))
    metadata_audit = validate_metadata_set([x / "metadata.json" for x in samples], expected_commit=args.expected_commit)
    results = []
    for sample in samples:
        files = {x.name for x in sample.iterdir()}
        if files != {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
            raise ValueError(f"four-file contract failure: {sample}")
        metadata = json.loads((sample / "metadata.json").read_text())
        outside_ok, changed_inside = outside_hud_equal(sample / "input_video.mp4", sample / "target_video.mp4")
        if not outside_ok:
            raise ValueError(f"outside-HUD decoded pixels changed: {sample}")
        results.append({"sample_id": sample.name, "clip_label": metadata["optional"]["clip_label"], "input_sha256": sha256(sample / "input_video.mp4"), "target_sha256": sha256(sample / "target_video.mp4"), "outside_hud_exact": True, "changed_inside_pixel_instances": changed_inside})
    report = {"schema_version": "task338-validation-audit/1", "status": "PASS", "sample_count": len(samples), "metadata": metadata_audit, "samples": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "sample_count": len(samples)}))


if __name__ == "__main__":
    main()
