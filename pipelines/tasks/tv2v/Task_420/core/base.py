"""Task-local Metadata 1.2 and canonical four-file validation."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
TOP_LEVEL_ORDER = ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata) -> str:
    logical = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    return hashlib.sha256(canonical_json(logical).encode("utf-8")).hexdigest()


def validate_metadata(metadata, *, sample_id=None, expected_commit=None):
    if list(metadata) != TOP_LEVEL_ORDER or set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must use canonical Metadata 1.2 top-level fields and order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("new Pilot requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("sample_id mismatch")
    if list(metadata["task"]) != ["id", "name", "modality"] or metadata["task"]["modality"] != "v2v":
        raise ValueError("invalid task section")
    if list(metadata["source"]) != ["dataset", "split", "sample_id", "uri"]:
        raise ValueError("invalid source section")
    if not metadata["source"]["uri"].startswith(("s3://", "generator://")):
        raise ValueError("source URI must follow canonical scheme")
    if list(metadata["media"]) != ["input", "target"]:
        raise ValueError("invalid media section")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if list(media) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(f"invalid media.{role} section")
        if media["file"] != f"{role}_video.mp4" or min(media["width"], media["height"], media["fps"], media["num_frames"]) <= 0:
            raise ValueError(f"invalid media.{role} values")
    if list(metadata["pipeline"]) != ["name", "version", "commit"]:
        raise ValueError("invalid pipeline section")
    commit = metadata["pipeline"]["commit"]
    if not FULL_COMMIT.fullmatch(commit) or expected_commit is not None and commit != expected_commit:
        raise ValueError("pipeline commit mismatch")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("optional must be an object")
    if list(metadata["identity"]) != ["sample_fingerprint"]:
        raise ValueError("invalid identity section")
    if metadata["identity"]["sample_fingerprint"] != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise ValueError("formal Pilot generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("invalid git commit")
    return commit


def probe_video(path: Path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt",
            "-show_entries", "format=duration", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    if len(payload.get("streams", [])) != 1:
        raise ValueError(f"expected one video stream: {path}")
    return payload


def validate_sample(sample_dir: Path, *, expected_commit: str, expected_sample_id: str | None = None):
    expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if {path.name for path in sample_dir.iterdir()} != expected:
        raise ValueError(f"four-file contract failure: {sample_dir}")
    if not (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip():
        raise ValueError("empty prompt")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id if expected_sample_id is not None else sample_dir.name,
        expected_commit=expected_commit,
    )
    for role in ("input", "target"):
        path = sample_dir / f"{role}_video.mp4"
        if path.stat().st_size <= 0:
            raise ValueError(f"empty {role} video")
        probe = probe_video(path)
        stream = probe["streams"][0]
        declared = metadata["media"][role]
        numerator, denominator = stream["avg_frame_rate"].split("/")
        fps = float(numerator) / float(denominator)
        if (
            int(stream["width"]) != declared["width"]
            or int(stream["height"]) != declared["height"]
            or int(stream["nb_frames"]) != declared["num_frames"]
            or abs(fps - declared["fps"]) > 1e-6
            or stream["codec_name"] != "h264"
            or stream["pix_fmt"] != "yuv420p"
        ):
            raise ValueError(f"media mismatch for {role}: {sample_dir.name}")
    return metadata
