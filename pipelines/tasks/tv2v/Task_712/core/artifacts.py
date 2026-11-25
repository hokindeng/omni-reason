"""Task-agnostic local artifact checks; no external publishing."""

import hashlib
import json
import subprocess
from pathlib import Path
from .base import validate_metadata

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_video(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout)["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError("Exactly one video stream and no audio are required")
    stream = streams[0]
    n, d = map(int, stream["avg_frame_rate"].split("/"))
    return {
        "file": Path(path).name,
        "width": stream["width"],
        "height": stream["height"],
        "fps": n / d,
        "num_frames": int(stream["nb_read_frames"]),
    }


def validate_sample(directory, expected_metadata, prompt, commit):
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != FILES:
        raise ValueError("Sample must contain exactly four canonical files")
    for name in FILES:
        p = directory / name
        if p.is_symlink() or not p.is_file() or not p.stat().st_size:
            raise ValueError("Sample files must be nonempty regular files")
    text = (directory / "metadata.json").read_text()
    metadata = json.loads(text)
    validate_metadata(
        metadata, sample_id=directory.name, expected_commit=commit, require_1_2=True
    )
    if (
        metadata != expected_metadata
        or text != json.dumps(expected_metadata, ensure_ascii=False, indent=2) + "\n"
    ):
        raise ValueError("Existing sample metadata identity or canonical bytes differ")
    if (directory / "prompt.txt").read_bytes() != prompt.encode():
        raise ValueError("Exact prompt bytes differ")
    for role in ("input", "target"):
        if inspect_video(directory / f"{role}_video.mp4") != metadata["media"][role]:
            raise ValueError("Video properties differ from metadata")
    return {
        name: {
            "bytes": (directory / name).stat().st_size,
            "sha256": sha256(directory / name),
        }
        for name in sorted(FILES)
    }
