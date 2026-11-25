#!/usr/bin/env python3
"""Render Dynamic Replica left/right RGB frame sequences into V2V review samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


PROMPT = (
    "Generate the synchronized right-eye stereo view of this video. Preserve the "
    "scene, subjects, motion, timing, lighting, and image style while applying the "
    "same camera-baseline shift shown by the paired stereo capture."
)


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def media_info(path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "codec": stream["codec_name"],
        "pixel_format": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "num_frames": int(stream["nb_frames"]),
    }


def render_sequence(
    source_root: Path,
    scene: str,
    output_root: Path,
    sample_index: int,
    start_frame: int,
    num_frames: int,
    fps: int,
) -> Path:
    left_view = f"{scene}_left"
    right_view = f"{scene}_right"
    left_dir = source_root / left_view / "images"
    right_dir = source_root / right_view / "images"
    if not left_dir.is_dir() or not right_dir.is_dir():
        raise FileNotFoundError(f"Missing stereo images for {scene}")

    for view, directory in ((left_view, left_dir), (right_view, right_dir)):
        expected = [
            directory / f"{view}-{frame:04d}.png"
            for frame in range(start_frame, start_frame + num_frames)
        ]
        missing = [str(path) for path in expected if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{view}: {len(missing)} missing frames; first={missing[0]}")

    sample_id = f"Task_62_video_depth_enhancement_{sample_index:09d}"
    sample_dir = output_root / sample_id
    sample_dir.mkdir(parents=True, exist_ok=False)

    for view, directory, output_name in (
        (left_view, left_dir, "input_video.mp4"),
        (right_view, right_dir, "target_video.mp4"),
    ):
        run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-framerate", str(fps), "-start_number", str(start_frame),
                "-i", str(directory / f"{view}-%04d.png"),
                "-frames:v", str(num_frames), "-c:v", "libx264",
                "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(sample_dir / output_name),
            ]
        )

    input_info = media_info(sample_dir / "input_video.mp4")
    target_info = media_info(sample_dir / "target_video.mp4")
    required = {
        "codec": "h264", "pixel_format": "yuv420p", "width": 1280,
        "height": 720, "fps": float(fps), "num_frames": num_frames,
    }
    if input_info != required or target_info != required:
        raise RuntimeError(
            f"Media validation failed: input={input_info}, target={target_info}, expected={required}"
        )

    source = {
        "dataset": "Dynamic Replica",
        "split": "valid",
        "sample_id": scene,
        "uri": (
            "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_62_video_depth_enhancement/"
            "DynamicReplica/valid/archives/valid_002.zip"
        ),
    }
    optional = {
        "archive_member_left": f"{left_view}/images/",
        "archive_member_right": f"{right_view}/images/",
        "start_frame": start_frame,
        "end_frame_exclusive": start_frame + num_frames,
        "stereo_mapping": "left_to_right",
    }
    fingerprint_payload = {
        "task": {"id": "Task_62", "name": "video_depth_enhancement", "modality": "v2v"},
        "source": source,
        "optional": optional,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": "1.1",
        "sample_id": sample_id,
        "task": fingerprint_payload["task"],
        "source": source,
        "media": {
            "input": {"file": "input_video.mp4", **input_info},
            "target": {"file": "target_video.mp4", **target_info},
        },
        "pipeline": {
            "name": "Task_62_dynamic_replica_rgb_review_renderer",
            "version": "2026-07-23",
        },
        "identity": {"sample_fingerprint": fingerprint},
        "optional": optional,
    }
    (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    (sample_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sample_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=128)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--sample-index-start", type=int, default=0)
    args = parser.parse_args()
    if args.num_frames < 1 or args.num_frames > 128:
        raise ValueError("--num-frames must be in [1, 128]")
    args.output_root.mkdir(parents=True, exist_ok=True)
    for offset, scene in enumerate(args.scene):
        output = render_sequence(
            args.source_root, scene, args.output_root,
            args.sample_index_start + offset, args.start_frame, args.num_frames, args.fps,
        )
        print(output)


if __name__ == "__main__":
    main()
