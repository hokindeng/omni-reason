#!/usr/bin/env python3
"""Create a self-contained public Task 34 review page without subject/member identifiers."""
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


def redact_title_video(source: Path, destination: Path, *, target: bool) -> None:
    capture = cv2.VideoCapture(str(source))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, frame_count = float(capture.get(cv2.CAP_PROP_FPS)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise ValueError(f"unreadable review video: {source}")
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        raise RuntimeError("cannot open title-redaction encoder")
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        # Only the source-derived title occupies this band. Motion geometry remains untouched.
        frame[:48, :, :] = (30, 18, 42) if target else (25, 18, 10)
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
        count += 1
    capture.release()
    process.stdin.close()
    if process.wait() != 0 or count != frame_count:
        raise RuntimeError(f"redaction encoder failed or frame count changed for {source}")


def public_metadata(sample_dir: Path) -> str:
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    public = {
        "schema_version": metadata["schema_version"], "sample_id": metadata["sample_id"],
        "task": metadata["task"],
        "source": {"dataset": metadata["source"]["dataset"], "split": metadata["source"]["split"],
                   "source_identity": "redacted from public display"},
        "media": metadata["media"], "pipeline": metadata["pipeline"],
        "optional": {"window": metadata["optional"]["window"]},
        "identity": metadata["identity"],
    }
    return "<details><summary>Sanitized canonical metadata</summary><pre>" + html.escape(
        json.dumps(public, ensure_ascii=False, indent=2)
    ) + "</pre></details>"


def main() -> None:
    raise SystemExit(
        "Task_34 public Gate B redaction is disabled: the LAFAN1 review packet is superseded "
        "by the current Penn Action RGB-to-skeleton Gate B contract."
    )
    parser = argparse.ArgumentParser(description="Create a self-contained redacted Task 34 review HTML")
    parser.add_argument("--packet-dir", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    args = parser.parse_args()
    page = (args.packet_dir / "gate_b_review.html").read_text(encoding="utf-8")
    sample_ids = sorted(path.name for path in args.packet_dir.iterdir()
                        if path.is_dir() and path.name.startswith("Task_34_motion_transfer_"))
    if not sample_ids:
        raise ValueError("packet has no Task 34 samples")
    with tempfile.TemporaryDirectory(prefix="task34-public-redaction-") as temporary:
        temporary_path = Path(temporary)
        for sample_id in sample_ids:
            for role in ("input", "target"):
                source = args.packet_dir / sample_id / f"{role}_video.mp4"
                redacted = temporary_path / f"{sample_id}-{role}.mp4"
                redact_title_video(source, redacted, target=(role == "target"))
                data_uri = "data:video/mp4;base64," + base64.b64encode(redacted.read_bytes()).decode("ascii")
                page = page.replace(f'src="{sample_id}/{role}_video.mp4"', f'src="{data_uri}"')
    page = re.sub(r"<p><b>Validation prefix:</b>.*?</p>",
                  "<p><b>Validation:</b> the exact-head packet was audited internally; public storage routing is omitted.</p>",
                  page, count=1, flags=re.DOTALL)
    page = re.sub(r"<b>Source:</b>.*?<br><b>Stratum:</b>",
                  "<b>Source:</b> redacted LAFAN1 motion window<br><b>Stratum:</b>", page)
    page = re.sub(r"<details><summary>Review-relevant facts</summary>.*?</details>", "", page, flags=re.DOTALL)
    safe_details = iter(public_metadata(args.packet_dir / sample_id) for sample_id in sample_ids)
    page = re.sub(r"<details><summary>Complete canonical metadata</summary>.*?</details>",
                  lambda _: next(safe_details), page, flags=re.DOTALL)
    banner = ("<p><b>Public presentation redaction:</b> only source-derived title bands, member/subject "
              "identifiers, Raw routes, and archive-member names are removed. Skeleton and stylized-body "
              "motion geometry are otherwise unchanged from the private exact-head review packet.</p>")
    page = page.replace("</h1>", "</h1>" + banner, 1)
    forbidden = ("s3://", "archive_member", "subject1", "subject2", "subject3", "subject4", "subject5")
    if re.search(r'src="Task_34_motion_transfer_', page) or any(value in page.lower() for value in forbidden):
        raise RuntimeError("public page still contains a local video reference or restricted identifier")
    args.output_html.write_text(page, encoding="utf-8")
    print(args.output_html)


if __name__ == "__main__":
    main()
