#!/usr/bin/env python3
"""Build one self-contained, privacy-reduced public presentation from a Gate B packet.

The exact review packet remains private.  This display proxy keeps the thermal
target at review resolution, while reducing RGB input to a smooth low-detail
representation that cannot retain readable faces, plates, or small text.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

RGB_REDACTED_WIDTH = 160
RGB_REDACTED_HEIGHT = 120


def public_metadata(sample_dir: Path) -> str:
    """Return review-relevant metadata without storage or raw-member routing."""
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    source = metadata["source"]
    public = {
        "schema_version": metadata["schema_version"],
        "sample_id": metadata["sample_id"],
        "task": metadata["task"],
        "source": {
            "dataset": source["dataset"],
            "split": source["split"],
            "sample_id": source["sample_id"],
            "raw_routing": "redacted from public display",
        },
        "media": metadata["media"],
        "pipeline": metadata["pipeline"],
        "identity": metadata["identity"],
    }
    rendered = html.escape(json.dumps(public, ensure_ascii=False, indent=2))
    return f"<details><summary>Sanitized canonical metadata</summary><pre>{rendered}</pre></details>"


def redact_video(source: Path, destination: Path, *, redact_rgb: bool) -> None:
    capture = cv2.VideoCapture(str(source))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, frame_count = float(capture.get(cv2.CAP_PROP_FPS)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise ValueError(f"unreadable review video: {source}")
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        raise RuntimeError("cannot open redaction encoder")
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if redact_rgb:
            # Blur before reduction so small direct identifiers cannot survive a
            # nearest-neighbour-like pixel grid in the public proxy.  Cubic
            # enlargement keeps traffic flow, lane geometry, and scene changes
            # legible without pretending this is the exact private media.
            softened = cv2.GaussianBlur(frame, (13, 13), 0)
            reduced = cv2.resize(
                softened, (RGB_REDACTED_WIDTH, RGB_REDACTED_HEIGHT), interpolation=cv2.INTER_AREA
            )
            redacted = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_CUBIC)
        else:
            # Thermal presentation contains no readable RGB faces, plates, or
            # storefront text in the admitted review windows.  Retain it so the
            # paired thermal modality remains independently reviewable.
            redacted = frame
        process.stdin.write(np.ascontiguousarray(redacted).tobytes())
        count += 1
    capture.release()
    process.stdin.close()
    if process.wait() != 0 or count != frame_count:
        raise RuntimeError(f"redaction encoder failed or frame count changed for {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a self-contained redacted Task 36 review HTML")
    parser.add_argument("--packet-dir", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    args = parser.parse_args()
    original = (args.packet_dir / "gate_b_review.html").read_text(encoding="utf-8")
    sample_ids = sorted(path.name for path in args.packet_dir.iterdir()
                        if path.is_dir() and path.name.startswith("Task_36_thermal_video_"))
    if not sample_ids:
        raise ValueError("packet has no Task 36 samples")
    with tempfile.TemporaryDirectory(prefix="task36-public-redaction-") as temporary:
        temporary_path = Path(temporary)
        replacement: dict[str, str] = {}
        for sample_id in sample_ids:
            for role in ("input", "target"):
                source = args.packet_dir / sample_id / f"{role}_video.mp4"
                redacted = temporary_path / f"{sample_id}-{role}.mp4"
                redact_video(source, redacted, redact_rgb=(role == "input"))
                replacement[f'{sample_id}/{role}_video.mp4'] = (
                    "data:video/mp4;base64," + base64.b64encode(redacted.read_bytes()).decode("ascii")
                )
    for relative_path, data_uri in replacement.items():
        original = original.replace(f'src="{relative_path}"', f'src="{data_uri}"')
    # The full audit page is an internal artifact: do not expose the private
    # S3 routing or source-member metadata in the public display proxy.
    original = re.sub(
        r"<p><b>Validation prefix:</b>.*?</p>",
        "<p><b>Validation:</b> exact-head media and metadata were audited against the private "
        "packet; this public page intentionally omits storage routing and raw-member details.</p>",
        original,
        count=1,
        flags=re.DOTALL,
    )
    original = original.replace(
        "Visible identifiers remain internal/restricted; review access must not be public.",
        "This page is the explicitly approved redacted public presentation; the unredacted packet "
        "remains internal/restricted.",
    )
    safe_details = iter(public_metadata(args.packet_dir / sample_id) for sample_id in sample_ids)
    original = re.sub(r"<details>.*?</details>", lambda _: next(safe_details), original, flags=re.DOTALL)
    banner = (
        "<p><b>Public presentation redaction:</b> RGB inputs are Gaussian-blurred then reduced to "
        f"{RGB_REDACTED_WIDTH}×{RGB_REDACTED_HEIGHT} and smoothly enlarged; this removes readable "
        "faces, plates, and small text while retaining traffic motion and road geometry. Paired "
        "thermal targets remain at review resolution because these windows contain no readable RGB "
        "identifiers. This is a privacy-reduced display proxy, not a replacement for the private "
        "exact S3 packet audited above.</p>"
    )
    original = original.replace("</h1>", "</h1>" + banner, 1)
    if re.search(r'src="Task_36_thermal_video_', original) or "s3://" in original:
        raise RuntimeError("not every review video was embedded")
    args.output_html.write_text(original, encoding="utf-8")
    print(args.output_html)


if __name__ == "__main__":
    main()
