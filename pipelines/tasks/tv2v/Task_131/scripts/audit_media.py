from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core import read_video_metadata  # noqa: E402
from src.pipeline.validation import validate_task_sample  # noqa: E402


def fully_decode(path: Path, ffmpeg: str) -> None:
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise ValueError(f"Full decode failed: {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    sample_dirs = sorted(
        path
        for path in args.sample_root.iterdir()
        if path.is_dir() and path.name.startswith("Task_131_")
    )
    if not sample_dirs:
        raise ValueError("No Task 131 samples found")
    robotwin_tasks = Counter()
    media_records = []
    total_bytes = 0
    for sample_dir in sample_dirs:
        validate_task_sample(sample_dir)
        metadata = json.loads(
            (sample_dir / "metadata.json").read_text(encoding="utf-8")
        )
        robotwin_tasks[
            metadata["optional"]["source_episode"]["robotwin_task"]
        ] += 1
        for role in ("input", "target"):
            path = sample_dir / f"{role}_video.mp4"
            fully_decode(path, args.ffmpeg)
            observed = read_video_metadata(path)
            expected = {
                key: value
                for key, value in metadata["media"][role].items()
                if key != "file"
            }
            if observed != expected:
                raise ValueError(f"Media metadata mismatch: {path}")
            total_bytes += path.stat().st_size
            media_records.append(
                {
                    "sample_id": sample_dir.name,
                    "role": role,
                    "bytes": path.stat().st_size,
                    **observed,
                }
            )

    report = {
        "schema_version": "task131-v2-media-audit/1",
        "sample_count": len(sample_dirs),
        "video_count": len(media_records),
        "fully_decoded_video_count": len(media_records),
        "total_video_bytes": total_bytes,
        "robotwin_task_count": len(robotwin_tasks),
        "samples_per_robotwin_task": dict(sorted(robotwin_tasks.items())),
        "media_records": media_records,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "media_records"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
