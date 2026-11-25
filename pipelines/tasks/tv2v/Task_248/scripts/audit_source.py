#!/usr/bin/env python3
"""Audit TAO v1.2 annotations and optionally every official train/val JPEG."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.source import TAOSource  # noqa: E402


def write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.write_bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--deep-frames", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    raw_root = args.raw_root.resolve()
    source = TAOSource(
        raw_root=raw_root,
        raw_s3_prefix=None,
        aws_profile=None,
        source_inventory=(
            args.source_inventory.resolve()
            if args.source_inventory is not None
            else None
        ),
        require_official_counts=True,
    )
    candidates = source.candidates()
    report = source.inventory_report()
    unique_frames = {}
    for candidate in candidates:
        for frame in candidate.frames:
            unique_frames[frame.file_name] = frame
    frame_audit = {
        "requested": args.deep_frames,
        "expected_unique_official_frames": len(unique_frames),
        "verified_frames": 0,
        "verified_bytes": 0,
        "aggregate_sha256": None,
    }
    if args.deep_frames:
        try:
            from PIL import Image
        except ImportError as error:
            raise RuntimeError("Pillow is required for --deep-frames") from error
        aggregate = hashlib.sha256()
        for file_name in sorted(unique_frames):
            frame = unique_frames[file_name]
            path = raw_root / "frames" / file_name
            payload = path.read_bytes()
            with Image.open(path) as image:
                image.load()
                if image.size != (frame.width, frame.height):
                    raise ValueError(f"JPEG geometry mismatch: {file_name}")
            digest = hashlib.sha256(payload).hexdigest()
            aggregate.update(file_name.encode("utf-8"))
            aggregate.update(b"\0")
            aggregate.update(str(len(payload)).encode("ascii"))
            aggregate.update(b"\0")
            aggregate.update(digest.encode("ascii"))
            aggregate.update(b"\n")
            frame_audit["verified_frames"] += 1
            frame_audit["verified_bytes"] += len(payload)
        frame_audit["aggregate_sha256"] = aggregate.hexdigest()
    report["frame_audit"] = frame_audit
    report["audit_result"] = "PASS"
    payload = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    write_same_or_fail(args.report.resolve(), payload)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
