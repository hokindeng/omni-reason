#!/usr/bin/env python3
"""Deterministically encode and verify Task 314 TV2V media."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import av
import imageio_ffmpeg


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode(ffmpeg: str, pattern: Path, start: int, count: int, output: Path) -> None:
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", "20", "-start_number", str(start), "-i", str(pattern),
            "-frames:v", str(count), "-map_metadata", "-1", "-map_chapters", "-1",
            "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-g", "20", "-keyint_min", "20",
            "-sc_threshold", "0", "-threads", "1",
            "-x264-params", "threads=1:lookahead_threads=1:sliced_threads=0",
            "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-video_track_timescale", "20000", "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def probe(path: Path) -> dict[str, Any]:
    with av.open(str(path)) as container:
        stream_types = [stream.type for stream in container.streams]
        videos = [stream for stream in container.streams if stream.type == "video"]
        if len(videos) != 1:
            raise ValueError(f"expected one video stream: {path}")
        stream = videos[0]
        frames = list(container.decode(stream))
        pts = [int(frame.pts) for frame in frames]
        return {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
            "stream_types": stream_types,
            "video_stream_count": stream_types.count("video"),
            "audio_stream_count": stream_types.count("audio"),
            "width": int(stream.codec_context.width),
            "height": int(stream.codec_context.height),
            "average_rate": str(stream.average_rate),
            "time_base": str(stream.time_base),
            "start_time": int(stream.start_time or 0),
            "duration": int(stream.duration or 0),
            "num_frames": len(frames),
            "pts": pts,
            "pts_strictly_increasing": all(left < right for left, right in zip(pts, pts[1:])),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--source-start", type=int, required=True)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.frame_count != 81:
        raise SystemExit("formal Task 314 media must contain exactly 81 frames")
    end = args.source_start + args.frame_count - 1
    for role in ("source", "target"):
        for index in range(args.source_start, end + 1):
            path = args.frames_dir / f"{role}_{index:04d}.ppm"
            if not path.is_file():
                raise SystemExit(f"missing frame: {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    outputs = {
        "input": args.output_dir / "input_video.mp4",
        "target": args.output_dir / "target_video.mp4",
        "input_repeat": args.output_dir / "input_video_repeat.mp4",
        "target_repeat": args.output_dir / "target_video_repeat.mp4",
    }
    for role, pattern in (("input", "source_%04d.ppm"), ("target", "target_%04d.ppm")):
        encode(ffmpeg, args.frames_dir / pattern, args.source_start, args.frame_count, outputs[role])
        encode(ffmpeg, args.frames_dir / pattern, args.source_start, args.frame_count, outputs[f"{role}_repeat"])

    input_facts = probe(outputs["input"])
    target_facts = probe(outputs["target"])
    paired = ("width", "height", "average_rate", "time_base", "start_time", "duration", "num_frames", "pts")
    report = {
        "schema_version": "task314-tv2v-media/1",
        "source_window": {"start": args.source_start, "end": end, "frame_count": args.frame_count, "fps": 20},
        "input": input_facts,
        "target": target_facts,
        "checks": {
            "input_target_paired_timing_exact": all(input_facts[key] == target_facts[key] for key in paired),
            "input_video_only": input_facts["stream_types"] == ["video"],
            "target_video_only": target_facts["stream_types"] == ["video"],
            "input_repeat_byte_identical": file_sha256(outputs["input"]) == file_sha256(outputs["input_repeat"]),
            "target_repeat_byte_identical": file_sha256(outputs["target"]) == file_sha256(outputs["target_repeat"]),
            "exact_512_geometry": input_facts["width"] == target_facts["width"] == 512 and input_facts["height"] == target_facts["height"] == 512,
            "exact_81_frames": input_facts["num_frames"] == target_facts["num_frames"] == 81,
            "no_reference_artifact": not any(args.output_dir.glob("reference*")),
        },
    }
    report["status"] = "PASS" if all(report["checks"].values()) else "FAIL"
    output = args.output_dir / "report.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output), "status": report["status"]}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
