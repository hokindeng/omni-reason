"""Generate chronological restoration pairs from version-pinned DROID videos."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_metadata
from .corruption import FPS, FRAMES, permutation, source_start


TASK_ID = "Task_673"
TASK_NAME = "droid_local_temporal_corruption_restoration"
VERSION = "0.4.0"
BUCKET = "__OMNI_TV2V_BUCKET__"
WIDTH = 1280
HEIGHT = 720
FRAME_BYTES = WIDTH * HEIGHT * 3


def prompt_for(corruption: dict) -> str:
    boundaries = sorted({0, FRAMES, *(frame for block in corruption["blocks"] for frame in block)})
    frames = ", ".join(str(frame) for frame in boundaries)
    seconds = ", ".join(f"{frame / FPS:.2f}" for frame in boundaries)
    return (
        "Restore the original temporal order of this six-second DROID robot manipulation video. "
        f"The 180-frame input is split at zero-based frame boundaries {frames} "
        f"(approximately {seconds} seconds at 30 FPS). "
        "Use these segments to reconstruct a continuous chronological sequence from the same camera "
        "without changing its appearance."
    )


def sample_id(record: dict) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{record['ordinal']:09d}"


def _run(args: list[str], *, input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(args, input=input_bytes, capture_output=True, check=True)
    return result.stdout


def probe(path: Path) -> dict:
    data = json.loads(
        _run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path),
            ]
        )
    )
    streams = data["streams"]
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    result = streams[0]
    result["fps"] = float(Fraction(result["avg_frame_rate"]))
    result["num_frames"] = int(result["nb_frames"])
    return result


def download_source(s3, record: dict, cache_root: Path) -> Path:
    key = record["video_key"]
    version = record["video_version_id"]
    head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=version)
    if (
        head.get("VersionId") != version
        or head["ContentLength"] != record["video_bytes"]
        or head["ETag"].strip('"') != record["video_etag"]
    ):
        raise ValueError("pinned Raw video identity changed")
    cache_root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{key}\n{version}".encode()).hexdigest()
    path = cache_root / f"{digest}.mp4"
    if not path.exists():
        temporary = cache_root / f"{digest}.part"
        s3.download_file(BUCKET, key, str(temporary), ExtraArgs={"VersionId": version})
        if temporary.stat().st_size != record["video_bytes"]:
            raise ValueError("incomplete Raw video download")
        temporary.replace(path)
    if path.stat().st_size != record["video_bytes"]:
        raise ValueError("cached Raw video size changed")
    source = probe(path)
    if (source["width"], source["height"], source["fps"], source["num_frames"]) != (
        WIDTH, HEIGHT, 60, record["source_frame_count"]
    ):
        raise ValueError("Raw video timing differs from frozen source audit")
    return path


def window_frames(source: Path, start: int, raw_path: Path) -> None:
    graph = (
        f"trim=start_frame={start}:end_frame={start + 360},"
        "select=not(mod(n\\,2)),setpts=N/(30*TB),format=rgb24"
    )
    _run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-vf", graph,
            "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_path),
        ]
    )
    if raw_path.stat().st_size != FRAMES * FRAME_BYTES:
        raise ValueError(f"source window did not decode to exactly {FRAMES} frames")


def encode(raw_path: Path, order: list[int], output: Path) -> None:
    args = [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-threads", "1", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ]
    with raw_path.open("rb") as source, subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    ) as process:
        assert process.stdin is not None and process.stderr is not None
        for index in order:
            source.seek(index * FRAME_BYTES)
            frame = source.read(FRAME_BYTES)
            if len(frame) != FRAME_BYTES:
                raise ValueError("incomplete decoded source frame")
            process.stdin.write(frame)
        process.stdin.close()
        errors = process.stderr.read()
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, args, stderr=errors)
    media = probe(output)
    if (media["width"], media["height"], media["fps"], media["num_frames"]) != (
        WIDTH, HEIGHT, FPS, FRAMES
    ):
        raise ValueError("encoded media differs from task contract")
    _run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(output), "-f", "null", "-"])


def expected_metadata(record: dict, commit: str) -> dict:
    start = source_start(record["ordinal"], record["source_frame_count"])
    _, corruption = permutation(record["ordinal"])
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id(record),
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "DROID 1.0.1 720p subset",
            "split": record["split"],
            "sample_id": f"{record['source_uuid']}:{record['camera_role']}",
            "uri": f"s3://{BUCKET}/{record['video_key']}",
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAMES},
            "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAMES},
        },
        "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
        "optional": {
            "source_camera": record["camera_role"],
            "source_video_version_id": record["video_version_id"],
            "source_start_frame": start,
            "source_end_frame_exclusive": start + 360,
            "source_fps": 60,
            "corruption": corruption,
        },
    }
    metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
    validate_metadata(metadata, sample_id=metadata["sample_id"], expected_commit=commit, require_1_2=True)
    return metadata


def _validate_existing(destination: Path, metadata: dict) -> None:
    expected_files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if {path.name for path in destination.iterdir()} != expected_files:
        raise ValueError(f"existing sample has noncanonical files: {destination}")
    if json.loads((destination / "metadata.json").read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"existing sample metadata conflicts: {destination}")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != prompt_for(metadata["optional"]["corruption"]) + "\n":
        raise ValueError(f"existing sample prompt conflicts: {destination}")
    for role in ("input", "target"):
        media = probe(destination / f"{role}_video.mp4")
        if (media["width"], media["height"], media["fps"], media["num_frames"]) != (
            WIDTH, HEIGHT, FPS, FRAMES
        ):
            raise ValueError(f"existing sample media conflicts: {destination}")


def generate_one(s3, record: dict, output_root: Path, cache_root: Path, commit: str) -> str:
    metadata = expected_metadata(record, commit)
    destination = output_root / metadata["sample_id"]
    if destination.exists():
        _validate_existing(destination, metadata)
        return "skipped"
    source = download_source(s3, record, cache_root)
    start = metadata["optional"]["source_start_frame"]
    order, _ = permutation(record["ordinal"])
    with tempfile.TemporaryDirectory(prefix=f".{metadata['sample_id']}.", dir=output_root) as scratch:
        temporary = Path(scratch)
        raw_path = temporary / "window.rgb"
        window_frames(source, start, raw_path)
        encode(raw_path, order, temporary / "input_video.mp4")
        encode(raw_path, list(range(FRAMES)), temporary / "target_video.mp4")
        raw_path.unlink()
        (temporary / "prompt.txt").write_bytes(
            (prompt_for(metadata["optional"]["corruption"]) + "\n").encode("utf-8")
        )
        (temporary / "metadata.json").write_bytes(
            (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        )
        temporary.rename(destination)
    return "created"
