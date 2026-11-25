"""Deterministic Task 74 accepted-Raw to four-file V2V renderer."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_ID = "Task_74"
TASK_NAME = "timelapse_prediction"
TASK_PREFIX = f"{TASK_ID}_{TASK_NAME}"
FPS = 10
WIDTH = 640
PIPELINE_VERSION = "3.5.0"
PROMPT = (
    "Continue this fixed-camera time-lapse into the immediately following interval, "
    "preserving the scene, viewpoint, framing, time-lapse speed, cloud-motion trend, "
    "and illumination evolution. Do not introduce cuts, camera motion, or new objects."
)
ACCEPTED_QC = {
    "accepted_after_official_visual_qc_v1",
    "technical_accepted",
    "visual_accepted",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {command[0]}\n{result.stderr[-2000:]}"
        )


def probe(path: Path) -> dict[str, int | float | str]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr[-2000:]}")
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "codec": stream["codec_name"],
        "pix_fmt": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "num_frames": int(stream["nb_read_frames"]),
    }


def load_manifest(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen: set[str] = set()
    for row in rows:
        uid = row.get("clip_uid")
        media = row.get("media", {})
        frames = media.get("num_frames")
        if not uid or uid in seen:
            raise ValueError(f"missing or duplicate clip_uid: {uid!r}")
        seen.add(uid)
        if row.get("qc_status") not in ACCEPTED_QC:
            raise ValueError(f"{uid}: row is not accepted")
        if media.get("fps") != FPS or frames not in range(60, 101, 5):
            raise ValueError(f"{uid}: expected 60..100 frames in steps of 5 at 10 FPS")
        if not str(media.get("uri", "")).startswith("s3://"):
            raise ValueError(f"{uid}: media.uri is not S3")
        if not re.fullmatch(r"[0-9a-f]{64}", str(media.get("sha256", ""))):
            raise ValueError(f"{uid}: invalid media SHA-256")
    return rows


def resolve_source(row: dict, cache: Path, raw_root: Path | None) -> Path:
    media = row["media"]
    uri = media["uri"]
    if raw_root:
        candidates = [raw_root / uri.split("/", 3)[-1], raw_root / Path(uri).name]
        source = next((item for item in candidates if item.is_file()), None)
        if source is None:
            raise FileNotFoundError(uri)
    else:
        source = cache / Path(uri).name
        if not source.exists():
            if os.name == "nt" and importlib.util.find_spec("awscli"):
                aws_command = [sys.executable, "-m", "awscli"]
            else:
                aws = shutil.which("aws")
                if not aws:
                    raise RuntimeError("aws CLI not found")
                aws_command = [aws]
            run([
                *aws_command, "--profile", "engineer", "--region", "us-east-2",
                "s3", "cp", uri, str(source), "--only-show-errors",
            ])
    if source.stat().st_size != int(media["size_bytes"]):
        raise RuntimeError(f"{row['clip_uid']}: source size mismatch")
    if sha256_file(source) != media["sha256"]:
        raise RuntimeError(f"{row['clip_uid']}: source SHA-256 mismatch")
    return source


def encode(source: Path, start_frame: int, frames: int, output: Path) -> None:
    run([
        "ffmpeg", "-v", "error", "-y", "-i", str(source),
        "-vf",
        f"trim=start_frame={start_frame}:end_frame={start_frame + frames},"
        f"setpts=N/({FPS}*TB),scale={WIDTH}:-2:flags=lanczos",
        "-frames:v", str(frames), "-an", "-r", str(FPS), "-fps_mode", "cfr",
        "-c:v", "libx264", "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
        "-movflags", "+faststart", str(output),
    ])


def metadata(row: dict, sample_id: str, commit: str, input_info: dict, target_info: dict) -> dict:
    total = int(row["media"]["num_frames"])
    boundary = total // 5
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    source = {
        "dataset": row["source"]["dataset"],
        "split": row["split"],
        "sample_id": row["clip_uid"],
        "uri": row["media"]["uri"],
    }
    optional = {
        "accepted_collection": row.get("accepted_collection"),
        "continuation_boundary_frame": boundary,
        "input_source_frame_range": [0, boundary],
        "target_source_frame_range": [boundary, total],
        "raw_media_sha256": row["media"]["sha256"],
    }
    fingerprint = hashlib.sha256(
        canonical_json({"task": task, "source": source, "optional": optional})
    ).hexdigest()
    return {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": input_info["width"],
                "height": input_info["height"],
                "fps": input_info["fps"],
                "num_frames": input_info["num_frames"],
            },
            "target": {
                "file": "target_video.mp4",
                "width": target_info["width"],
                "height": target_info["height"],
                "fps": target_info["fps"],
                "num_frames": target_info["num_frames"],
            },
        },
        "pipeline": {
            "name": "timelapse_prediction",
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": fingerprint},
    }


def render(row: dict, index: int, output_root: Path, cache: Path, raw_root: Path | None,
           commit: str) -> str:
    sample_id = f"{TASK_PREFIX}_{index:09d}"
    destination = output_root / sample_id
    if destination.exists():
        expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        if destination.is_dir() and {p.name for p in destination.iterdir()} == expected:
            existing = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
            if (
                existing.get("source", {}).get("sample_id") == row["clip_uid"]
                and existing.get("pipeline", {}).get("commit") == commit
            ):
                return sample_id
        raise FileExistsError(f"refusing to overwrite {destination}")

    source = resolve_source(row, cache, raw_root)
    total = int(row["media"]["num_frames"])
    boundary = total // 5
    with tempfile.TemporaryDirectory(dir=output_root) as temporary:
        staging = Path(temporary)
        input_path = staging / "input_video.mp4"
        target_path = staging / "target_video.mp4"
        encode(source, 0, boundary, input_path)
        encode(source, boundary, total - boundary, target_path)
        input_info, target_info = probe(input_path), probe(target_path)
        for info, frames in ((input_info, boundary), (target_info, total - boundary)):
            if (
                info["codec"] != "h264"
                or info["pix_fmt"] != "yuv420p"
                or info["fps"] != float(FPS)
                or info["num_frames"] != frames
            ):
                raise RuntimeError(f"{sample_id}: media contract mismatch: {info}")
        (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        (staging / "metadata.json").write_text(
            json.dumps(
                metadata(row, sample_id, commit, input_info, target_info),
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        staging.replace(destination)
    return sample_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--pick",
        action="append",
        help="render this accepted clip_uid at its canonical manifest index; repeatable",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        parser.error("--pipeline-commit must be a full lowercase 40-character SHA")
    for command in ("ffmpeg", "ffprobe"):
        if not shutil.which(command):
            parser.error(f"{command} is required")
    if (
        args.raw_root is None
        and not shutil.which("aws")
        and importlib.util.find_spec("awscli") is None
    ):
        parser.error("aws is required unless --raw-root is supplied")

    rows = load_manifest(args.manifest)
    indexed_rows = list(enumerate(rows))
    if args.pick:
        requested = set(args.pick)
        missing = requested.difference(row["clip_uid"] for row in rows)
        if missing:
            parser.error(f"unknown --pick values: {', '.join(sorted(missing))}")
        indexed_rows = [
            (index, row) for index, row in indexed_rows if row["clip_uid"] in requested
        ]
    elif args.num_samples is not None:
        indexed_rows = indexed_rows[: args.num_samples]
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir or (args.output / ".source-cache")
    cache.mkdir(parents=True, exist_ok=True)
    completed = [
        render(row, args.start_index + canonical_index, args.output, cache, args.raw_root,
               args.pipeline_commit)
        for canonical_index, row in indexed_rows
    ]
    print(json.dumps({"completed": completed, "count": len(completed)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
