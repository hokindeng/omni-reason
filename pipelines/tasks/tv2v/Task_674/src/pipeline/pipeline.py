"""Generate chronological restoration pairs from version-pinned robot videos."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_metadata
from .corruption import FPS, FRAMES, permutation


TASK_ID = "Task_674"
TASK_NAME = "robot_manipulation_local_temporal_corruption_restoration"
VERSION = "0.2.0"
BUCKET = "__OMNI_TV2V_BUCKET__"
WIDTH = 640
HEIGHT = 480
FRAME_BYTES = WIDTH * HEIGHT * 3 // 2


def prompt_for(corruption: dict) -> str:
    return "Restore the original chronological order of this video. Preserve the same frames, scene, and viewpoint."


def sample_id(record: dict) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{record['ordinal']:09d}"


def full_eligible_records(inventory: dict, exclusions_path: Path, inventory_path: Path | None = None) -> list[dict]:
    """Apply the frozen content-quality exclusions without renumbering samples."""
    raw = json.loads(exclusions_path.read_text(encoding="utf-8"))
    if raw["schema_version"] not in ("task674-full-exclusions/1", "task674-candidate-exclusions/1"):
        raise ValueError("invalid quality exclusion schema")
    if inventory_path is None:
        inventory_path = exclusions_path.parents[1] / "source_inventory.json"
    if raw["source_inventory_sha256"] != hashlib.sha256(inventory_path.read_bytes()).hexdigest():
        raise ValueError("Full exclusions bind a different source inventory")
    ordinals = raw["excluded_ordinals"]
    if ordinals != sorted(set(ordinals)) or not all(isinstance(value, int) for value in ordinals):
        raise ValueError("Full exclusions must be sorted unique ordinals")
    records = inventory["records"]
    present = {record["ordinal"] for record in records}
    if not set(ordinals) <= present:
        raise ValueError("Full exclusion references unknown ordinal")
    excluded = set(ordinals)
    return [record for record in records if record["ordinal"] not in excluded]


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
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["video_sha256"]:
        raise ValueError("cached Raw video SHA-256 differs from frozen source")
    source = probe(path)
    if (source["width"], source["height"], source["fps"], source["num_frames"]) != (
        record["source_width"], record["source_height"], record["source_fps"], record["source_frame_count"]
    ):
        raise ValueError("Raw video timing differs from frozen source audit")
    return path


def source_window_filter(record: dict, *, start_frame: int | None = None) -> str:
    start = record["source_start_frame"] if start_frame is None else start_frame
    source_fps = record["source_fps"]
    if source_fps not in (30, 50, 60):
        raise ValueError("unsupported frozen source frame rate")
    end = start + FRAMES * source_fps // FPS
    graph = f"trim=start_frame={start}:end_frame={end},"
    if source_fps == 60:
        graph += "select=not(mod(n\\,2)),"
    elif source_fps == 50:
        graph += "setpts=N/(50*TB),fps=30:round=down,"
    graph += "setpts=N/(30*TB),scale=640:480:force_original_aspect_ratio=decrease,"
    graph += "pad=640:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p"
    return graph


def window_frames(source: Path, record: dict, raw_path: Path) -> None:
    # Accurate input seeking avoids decoding each packed REBOOT chunk from its
    # beginning for every episode. The independent audit keeps the absolute
    # non-seeking filter and verifies equality against recorded source order.
    graph = source_window_filter(record, start_frame=0)
    seek_seconds = record["source_start_frame"] / record["source_fps"]
    _run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{seek_seconds:.9f}",
            "-i", str(source), "-vf", graph,
            "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(raw_path),
        ]
    )
    if raw_path.stat().st_size != FRAMES * FRAME_BYTES:
        raise ValueError(f"source window did not decode to exactly {FRAMES} frames")


def encode(raw_path: Path, order: list[int], output: Path) -> None:
    args = [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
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
    start = record["source_start_frame"]
    _, corruption = permutation(record["ordinal"])
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id(record),
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": record["dataset"],
            "split": record["split"],
            "sample_id": record["source_id"],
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
            "source_end_frame_exclusive": start + FRAMES * record["source_fps"] // FPS,
            "source_fps": record["source_fps"],
            "source_width": record["source_width"],
            "source_height": record["source_height"],
            "source_video_sha256": record["video_sha256"],
            "corruption": corruption,
        },
    }
    if "source_episode_start_frame" in record:
        metadata["optional"]["source_episode_start_frame"] = record["source_episode_start_frame"]
        metadata["optional"]["source_episode_end_frame_exclusive"] = record["source_episode_end_frame_exclusive"]
    if "source_video_cadence_note" in record:
        metadata["optional"]["source_video_cadence_note"] = record["source_video_cadence_note"]
    for key in (
        "source_archive_sha256", "source_archive_version_id", "source_hdf5_member",
        "source_hdf5_key", "source_hdf5_version_id", "source_hdf5_sha256",
        "source_hdf5_bytes",
    ):
        if key in record:
            metadata["optional"][key] = record[key]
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
        _run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(destination / f"{role}_video.mp4"), "-f", "null", "-"])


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
        raw_path = temporary / "window.yuv"
        window_frames(source, record, raw_path)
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
