"""Manifest validation, immutable source staging, and Task 510 generation."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import boto3
import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    FRAME_COUNT,
    MAX_INTRUSION_FRAMES,
    MIN_INTRUSION_FRAMES,
    MIN_INTRUSION_LUMA_MAD,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    publisher_source_id,
    source_split,
)
from .video import (
    Probe,
    decode_donor_frames,
    decode_yuv420,
    encode_yuv420,
    luma_mad,
    probe,
    render_target,
)


@dataclass(frozen=True)
class Candidate:
    selection_rank: int
    split: str
    target_clip_id: str
    target_source_id: str
    target_uri: str
    target_sha256: str
    target_local_path: Path
    target_start_frame: int
    donor_clip_id: str
    donor_source_id: str
    donor_uri: str
    donor_sha256: str
    donor_local_path: Path
    donor_start_frame: int
    intrusion_start: int
    intrusion_length: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.selection_rank:09d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lower_sha(value: object, field: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return text


def _versioned_s3(uri: str) -> tuple[str, str, str]:
    parsed = urlsplit(uri)
    query = parse_qs(parsed.query)
    version_id = query.get("versionId", [""])[0]
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key or not version_id:
        raise ValueError("formal source URI must be s3://bucket/key?versionId=...")
    return parsed.netloc, key, version_id


def _materialize(
    row: dict[str, object],
    *,
    prefix: str,
    cache_root: Path,
    formal: bool,
) -> tuple[Path, str, str]:
    uri = str(row[f"{prefix}_uri"])
    expected_sha = _lower_sha(row[f"{prefix}_sha256"], f"{prefix}_sha256")
    if not formal:
        path = Path(str(row[f"{prefix}_local_path"])).expanduser().resolve()
        if not path.is_file() or sha256_file(path) != expected_sha:
            raise ValueError(f"local {prefix} file is missing or has the wrong SHA-256")
        return path, uri, expected_sha

    if f"{prefix}_local_path" in row:
        raise ValueError("formal publish manifest must not contain local paths")
    bucket, key, version_id = _versioned_s3(uri)
    identity = hashlib.sha256(f"{bucket}/{key}?versionId={version_id}".encode()).hexdigest()
    suffix = Path(key).suffix or ".object"
    path = cache_root / "objects" / f"{identity}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256_file(path) != expected_sha:
            raise ValueError(f"cached {prefix} object has the wrong SHA-256")
        return path, uri, expected_sha
    temporary = path.with_suffix(path.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    boto3.client("s3", region_name="us-east-2").download_file(
        bucket,
        key,
        str(temporary),
        ExtraArgs={"VersionId": version_id},
    )
    if sha256_file(temporary) != expected_sha:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"downloaded {prefix} object has the wrong SHA-256")
    temporary.replace(path)
    return path, uri, expected_sha


def load_candidates(manifest: Path, cache_root: Path, *, formal: bool) -> list[Candidate]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("candidate manifest is empty")
    ranks = [row.get("selection_rank") for row in rows]
    if ranks != list(range(len(rows))):
        raise ValueError("selection_rank must be ordered and continuous from zero")

    candidates: list[Candidate] = []
    seen_pairs: set[tuple[str, int, str, int]] = set()
    source_splits: dict[str, str] = {}
    for row in rows:
        if row.get("decision") != "publish":
            raise ValueError("every manifest row must have decision=publish")
        target_clip = str(row["target_clip_id"])
        donor_clip = str(row["donor_clip_id"])
        target_source = publisher_source_id(target_clip)
        donor_source = publisher_source_id(donor_clip)
        if target_source == donor_source:
            raise ValueError("target and donor must have different publisher source-video IDs")
        split = str(row["split"])
        if split != source_split(target_source) or split != source_split(donor_source):
            raise ValueError("target and donor must share their deterministic source-ID split")
        for source_id in (target_source, donor_source):
            previous = source_splits.setdefault(source_id, split)
            if previous != split:
                raise ValueError("one publisher source-video ID appears in multiple splits")
        intrusion_start = int(row["intrusion_start"])
        intrusion_length = int(row["intrusion_length"])
        if not MIN_INTRUSION_FRAMES <= intrusion_length <= MAX_INTRUSION_FRAMES:
            raise ValueError("intrusion_length must be between one and three")
        if intrusion_start < 1 or intrusion_start + intrusion_length >= FRAME_COUNT:
            raise ValueError("intrusion interval must be strictly interior to the 81-frame clip")
        target_start = int(row["target_start_frame"])
        donor_start = int(row["donor_start_frame"])
        if target_start < 0 or donor_start < 0:
            raise ValueError("source frame starts must be non-negative")
        identity = (target_clip, target_start, donor_clip, donor_start)
        if identity in seen_pairs:
            raise ValueError("duplicate target/donor window pair")
        seen_pairs.add(identity)
        target_path, target_uri, target_sha = _materialize(
            row, prefix="target", cache_root=cache_root, formal=formal
        )
        donor_path, donor_uri, donor_sha = _materialize(
            row, prefix="donor", cache_root=cache_root, formal=formal
        )
        candidates.append(
            Candidate(
                selection_rank=int(row["selection_rank"]),
                split=split,
                target_clip_id=target_clip,
                target_source_id=target_source,
                target_uri=target_uri,
                target_sha256=target_sha,
                target_local_path=target_path,
                target_start_frame=target_start,
                donor_clip_id=donor_clip,
                donor_source_id=donor_source,
                donor_uri=donor_uri,
                donor_sha256=donor_sha,
                donor_local_path=donor_path,
                donor_start_frame=donor_start,
                intrusion_start=intrusion_start,
                intrusion_length=intrusion_length,
            )
        )
    return candidates


def _media_record(info: Probe, role: str) -> dict[str, object]:
    return {
        "file": f"{role}_video.mp4",
        "width": info.width,
        "height": info.height,
        "fps": float(info.fps),
        "num_frames": info.frames,
    }


def _metadata(candidate: Candidate, commit: str, media: dict[str, object]) -> dict[str, object]:
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    source = {
        "dataset": "OpenVid-1M",
        "split": candidate.split,
        "sample_id": f"{candidate.target_clip_id}#frames={candidate.target_start_frame}:{candidate.target_start_frame + FRAME_COUNT}",
        "uri": candidate.target_uri,
    }
    optional = {
        "target": {
            "clip_id": candidate.target_clip_id,
            "publisher_source_video_id": candidate.target_source_id,
            "sha256": candidate.target_sha256,
            "start_frame": candidate.target_start_frame,
            "end_frame": candidate.target_start_frame + FRAME_COUNT,
        },
        "donor": {
            "clip_id": candidate.donor_clip_id,
            "publisher_source_video_id": candidate.donor_source_id,
            "uri": candidate.donor_uri,
            "sha256": candidate.donor_sha256,
            "start_frame": candidate.donor_start_frame,
            "end_frame": candidate.donor_start_frame + candidate.intrusion_length,
        },
        "intrusion": {
            "start_frame": candidate.intrusion_start,
            "end_frame": candidate.intrusion_start + candidate.intrusion_length,
            "length_frames": candidate.intrusion_length,
            "strategy": "same-split-different-source-real-frame-replacement",
        },
        "split_policy": "sha256-task510-split-v1-source-video-id-80-10-10",
    }
    value: dict[str, object] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": task,
        "source": source,
        "media": media,
        "pipeline": {
            "name": f"{TASK_ID}_{TASK_NAME}_data-pipeline",
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {},
    }
    value["identity"] = {"sample_fingerprint": compute_sample_fingerprint(value)}
    validate_metadata(
        value,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return value


def audit_pair(directory: Path, candidate: Candidate) -> dict[str, object]:
    input_info = probe(directory / "input_video.mp4")
    target_info = probe(directory / "target_video.mp4")
    if input_info != target_info or input_info.frames != FRAME_COUNT:
        raise ValueError("Input and Target media properties must be identical and exactly 81 frames")
    input_frames = decode_yuv420(directory / "input_video.mp4", input_info)
    target_frames = decode_yuv420(directory / "target_video.mp4", target_info)
    left = candidate.intrusion_start
    right = left + candidate.intrusion_length
    outside = np.r_[0:left, right:FRAME_COUNT]
    if not np.array_equal(input_frames[outside], target_frames[outside]):
        raise ValueError("a decoded frame outside the intrusion interval changed")
    observed_mad = [
        luma_mad(input_frames[index], target_frames[index], input_info.width, input_info.height)
        for index in range(left, right)
    ]
    if min(observed_mad) < MIN_INTRUSION_LUMA_MAD:
        raise ValueError("foreign-frame intrusion is not visibly different enough")
    return {
        "outside_frames_equal": True,
        "intrusion_luma_mad": observed_mad,
        "minimum_intrusion_luma_mad": min(observed_mad),
        "input": _media_record(input_info, "input"),
        "target": _media_record(target_info, "target"),
    }


def _verify_existing(directory: Path, candidate: Candidate, commit: str) -> dict[str, object]:
    required = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if {path.name for path in directory.iterdir()} != required:
        raise FileExistsError(f"existing sample is incomplete or has extra files: {directory}")
    if (directory / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
        raise FileExistsError(f"existing Prompt bytes differ: {directory}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=commit, require_1_2=True)
    expected = _metadata(candidate, commit, metadata["media"])
    if metadata != expected:
        raise FileExistsError(f"existing Metadata identity differs: {directory}")
    return audit_pair(directory, candidate)


def generate(candidate: Candidate, output_root: Path, commit: str) -> dict[str, object]:
    destination = output_root / candidate.sample_id
    if destination.exists():
        audit = _verify_existing(destination, candidate, commit)
        return {"sample_id": candidate.sample_id, "status": "verified-existing", **audit}

    temporary = output_root / f".{candidate.sample_id}.partial"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        target_info = render_target(
            candidate.target_local_path,
            temporary / "target_video.mp4",
            candidate.target_start_frame,
        )
        target_frames = decode_yuv420(temporary / "target_video.mp4", target_info)
        donor_frames = decode_donor_frames(
            candidate.donor_local_path,
            start_frame=candidate.donor_start_frame,
            frame_count=candidate.intrusion_length,
            width=target_info.width,
            height=target_info.height,
        )
        left = candidate.intrusion_start
        right = left + candidate.intrusion_length
        preencode_mad = [
            luma_mad(donor_frames[offset], target_frames[left + offset], target_info.width, target_info.height)
            for offset in range(candidate.intrusion_length)
        ]
        if min(preencode_mad) < MIN_INTRUSION_LUMA_MAD:
            raise ValueError("candidate donor interval fails the visible-difference threshold")
        input_frames = target_frames.copy()
        input_frames[left:right] = donor_frames
        input_info = encode_yuv420(input_frames, temporary / "input_video.mp4", target_info)
        (temporary / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        metadata = _metadata(
            candidate,
            commit,
            {"input": _media_record(input_info, "input"), "target": _media_record(target_info, "target")},
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        audit = audit_pair(temporary, candidate)
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "sample_id": candidate.sample_id,
        "status": "generated",
        "intrusion_start": candidate.intrusion_start,
        "intrusion_length": candidate.intrusion_length,
        "preencode_intrusion_luma_mad": preencode_mad,
        **audit,
    }
