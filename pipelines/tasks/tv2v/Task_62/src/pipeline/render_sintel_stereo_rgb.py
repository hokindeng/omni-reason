#!/usr/bin/env python3
"""Convert MPI Sintel Stereo RGB frame folders into synchronized V2V videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


PASSES = ("clean", "final")
FRAME_RE = re.compile(r"^frame_(\d{4})\.png$")
PROMPT = (
    "Generate the synchronized right-eye stereo view of this video. Preserve the "
    "scene, subjects, motion, timing, lighting, and render style while applying "
    "the 10 cm camera-baseline shift represented by the paired stereo capture."
)


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def probe(path: Path) -> dict[str, object]:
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


def frame_numbers(directory: Path) -> list[int]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    numbers = sorted(
        int(match.group(1))
        for path in directory.iterdir()
        if path.is_file() and (match := FRAME_RE.fullmatch(path.name))
    )
    if not numbers:
        raise ValueError(f"No Sintel frames found in {directory}")
    expected = list(range(1, len(numbers) + 1))
    if numbers != expected:
        raise ValueError(
            f"Frames must be contiguous and start at 1: {directory}; "
            f"found {numbers[0]}..{numbers[-1]} across {len(numbers)} files"
        )
    if len(numbers) > 128:
        raise ValueError(f"Sequence exceeds the 128-frame contract: {directory}")
    return numbers


def discover_scenes(source_root: Path, render_passes: list[str]) -> list[str]:
    scene_sets = []
    for render_pass in render_passes:
        for view in ("left", "right"):
            root = source_root / "training" / f"{render_pass}_{view}"
            if not root.is_dir():
                raise FileNotFoundError(root)
            scene_sets.append({path.name for path in root.iterdir() if path.is_dir()})
    common = set.intersection(*scene_sets)
    union = set.union(*scene_sets)
    if common != union:
        raise ValueError(
            "Scene inventory differs across selected render passes/views: "
            f"common={len(common)}, union={len(union)}"
        )
    return sorted(common)


def encode_frames(directory: Path, output: Path, fps: int, num_frames: int) -> None:
    run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(fps), "-start_number", "1",
            "-i", str(directory / "frame_%04d.png"), "-frames:v", str(num_frames),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ]
    )


def render_pair(
    source_root: Path,
    output_root: Path,
    scene: str,
    render_pass: str,
    sample_index: int,
    fps: int,
) -> dict[str, object]:
    left_dir = source_root / "training" / f"{render_pass}_left" / scene
    right_dir = source_root / "training" / f"{render_pass}_right" / scene
    left_frames = frame_numbers(left_dir)
    right_frames = frame_numbers(right_dir)
    if left_frames != right_frames:
        raise ValueError(
            f"Left/right frame mismatch for {scene}/{render_pass}: "
            f"{len(left_frames)} vs {len(right_frames)}"
        )

    sample_id = f"Task_62_video_depth_enhancement_{sample_index:09d}"
    sample_dir = output_root / sample_id
    if sample_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing sample; use a fresh output root: {sample_dir}"
        )
    sample_dir.mkdir(parents=True)
    input_video = sample_dir / "input_video.mp4"
    target_video = sample_dir / "target_video.mp4"
    encode_frames(left_dir, input_video, fps, len(left_frames))
    encode_frames(right_dir, target_video, fps, len(right_frames))

    input_info = probe(input_video)
    target_info = probe(target_video)
    expected = {
        "codec": "h264", "pixel_format": "yuv420p", "width": 1024,
        "height": 436, "fps": float(fps), "num_frames": len(left_frames),
    }
    if input_info != expected or target_info != expected:
        raise RuntimeError(
            f"Media validation failed: input={input_info}, target={target_info}, expected={expected}"
        )

    raw_root = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_62_video_depth_enhancement/training"
    task = {"id": "Task_62", "name": "video_depth_enhancement", "modality": "v2v"}
    source = {
        "dataset": "MPI Sintel Stereo", "split": "training", "sample_id": scene,
        "uri": f"{raw_root}/{render_pass}_left/{scene}/",
    }
    optional = {
        "source_scene": scene,
        "render_pass": render_pass,
        "right_source_uri": f"{raw_root}/{render_pass}_right/{scene}/",
        "frame_start": 1,
        "frame_end_inclusive": len(left_frames),
        "stereo_mapping": "left_to_right",
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            {"task": task, "source": source, "optional": optional},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": "1.1",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {"file": "input_video.mp4", **input_info},
            "target": {"file": "target_video.mp4", **target_info},
        },
        "pipeline": {
            "name": "Task_62_sintel_stereo_rgb_renderer",
            "version": "2026-07-23",
        },
        "identity": {"sample_fingerprint": fingerprint},
        "optional": optional,
    }
    (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    (sample_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "sample_id": sample_id,
        "source_scene": scene,
        "render_pass": render_pass,
        "num_frames": len(left_frames),
        "fps": fps,
        "sample_fingerprint": fingerprint,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--render-pass", action="append", choices=PASSES, dest="render_passes")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--sample-index-start", type=int, default=0)
    args = parser.parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")

    render_passes = args.render_passes or list(PASSES)
    discovered = discover_scenes(args.source_root, render_passes)
    scenes = sorted(set(args.scene)) if args.scene else discovered
    unknown = sorted(set(scenes) - set(discovered))
    if unknown:
        raise ValueError(f"Unknown or incomplete scenes: {unknown}")

    jobs = [(scene, render_pass) for scene in scenes for render_pass in render_passes]
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for offset, (scene, render_pass) in enumerate(jobs):
        row = render_pair(
            args.source_root, args.output_root, scene, render_pass,
            args.sample_index_start + offset, args.fps,
        )
        manifest_rows.append(row)
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    (args.output_root / "render_manifest.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in manifest_rows
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
