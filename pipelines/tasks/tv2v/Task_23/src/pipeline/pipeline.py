from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3

from core.base import compute_sample_fingerprint, validate_metadata
from .config import DEFAULT_CROP, PIPELINE_NAME, PIPELINE_VERSION, TASK_ID, TASK_NAME
from .media import probe, render_pair

VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".webm"}

def build_prompt(known_region: dict, target_media: dict) -> str:
    return (
        "Expand the visible video into the masked border regions while preserving the original "
        "content and temporal motion. "
        "The input video is "
        f"{target_media['width']}x{target_media['height']} pixels and masked into a visible region of "
        f"{known_region['width']}x{known_region['height']} pixels. "
        "The output video is cropped from its original resolution to "
        f"{target_media['width']}x{target_media['height']} pixels."
    )

@dataclass(frozen=True)
class Candidate:
    media_uri: str
    media_version_id: str | None
    source_uri: str
    source_version_id: str | None
    dataset: str
    split: str
    source_id: str
    media_start_seconds: float
    source_start_seconds: float
    duration_seconds: float
    crop: dict

def _git_commit(root: Path, formal: bool) -> str:
    if formal and subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1"], check=True,
                                 capture_output=True, text=True).stdout:
        raise ValueError("Validation/Full generation requires a clean worktree")
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()

def _read_manifest(path: Path) -> list[Candidate]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for item in payload["candidates"]:
        window = item["window"]
        media_start = float(window["start_seconds"])
        result.append(Candidate(
            item["media_uri"], item.get("media_version_id"),
            item.get("source_uri", item["media_uri"]), item.get("source_version_id"), item["dataset"],
            item.get("split", "train"), item["source_id"], media_start,
            float(window.get("source_start_seconds", media_start)),
            float(window["duration_seconds"]), item["crop"]
        ))
    validate_non_overlapping(result)
    return result

def validate_non_overlapping(candidates: list[Candidate]) -> None:
    groups: dict[str, list[Candidate]] = {}
    for item in candidates:
        if min(item.media_start_seconds, item.source_start_seconds) < 0 or item.duration_seconds <= 0:
            raise ValueError("window start must be non-negative and duration positive")
        groups.setdefault(item.source_uri, []).append(item)
    for uri, windows in groups.items():
        previous_end = -1.0
        for item in sorted(windows, key=lambda value: value.source_start_seconds):
            if item.source_start_seconds < previous_end - 1e-9:
                raise ValueError(f"overlapping half-open windows for {uri}")
            previous_end = item.source_start_seconds + item.duration_seconds

def validate_version_binding(candidate: Candidate) -> None:
    for label, uri, version_id in (
        ("media", candidate.media_uri, candidate.media_version_id),
        ("source", candidate.source_uri.split("#", 1)[0], candidate.source_version_id),
    ):
        if urlparse(uri).scheme == "s3" and not version_id:
            raise ValueError(f"formal S3 candidate requires {label}_version_id")

class OutpaintingPipeline:
    def __init__(self, *, source_prefix: str, candidate_manifest: Path | None, output_dir: Path,
                 repository_root: Path, dataset_name: str, split: str, width: int, height: int,
                 fps: int, frames: int, formal: bool) -> None:
        self.source_prefix, self.candidate_manifest = source_prefix.rstrip("/") + "/", candidate_manifest
        self.output_dir, self.dataset_name, self.split = output_dir, dataset_name, split
        self.width, self.height, self.fps, self.frames = width // 2 * 2, height // 2 * 2, fps, frames
        self.formal = formal
        self.commit, self.s3 = _git_commit(repository_root, formal), boto3.client("s3")

    def candidates(self) -> list[Candidate]:
        if self.candidate_manifest:
            return _read_manifest(self.candidate_manifest)
        parsed = urlparse(self.source_prefix)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError("--source-prefix must be an s3:// URI")
        keys = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=parsed.netloc, Prefix=parsed.path.lstrip("/")):
            keys += [x["Key"] for x in page.get("Contents", []) if Path(x["Key"]).suffix.lower() in VIDEO_SUFFIXES and "/masks/" not in x["Key"].lower()]
        return [Candidate(f"s3://{parsed.netloc}/{key}", None,
                          f"s3://{parsed.netloc}/{key}", None, self.dataset_name,
                          self.split, Path(key).stem, 0, 0, self.frames / self.fps, DEFAULT_CROP) for key in sorted(keys)]

    def generate(self, *, num_samples: int | None) -> dict[str, int]:
        candidates = self.candidates()
        selected = candidates if num_samples is None else candidates[:num_samples]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        counts = {"candidates": len(candidates), "selected": len(selected), "generated": 0, "skipped": 0, "failed": 0}
        with tempfile.TemporaryDirectory(prefix=".task23-", dir=self.output_dir) as tmp:
            root = Path(tmp)
            cached_identity: tuple[str, str | None] | None = None
            cached_source: Path | None = None
            for index, candidate in enumerate(selected, 1):
                sample_id, destination = f"{TASK_ID}_{TASK_NAME}_{index:09d}", self.output_dir / f"{TASK_ID}_{TASK_NAME}_{index:09d}"
                if destination.exists():
                    expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
                    try:
                        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
                        validate_metadata(metadata, sample_id=sample_id)
                        valid = ({p.name for p in destination.iterdir()} == expected and
                                 metadata["source"]["uri"] == candidate.source_uri and
                                 metadata["optional"]["crop_profile"] == candidate.crop.get("name", "custom") and
                                 metadata["optional"]["extraction"].get("media_version_id") == candidate.media_version_id and
                                 metadata["optional"]["extraction"].get("source_version_id") == candidate.source_version_id and
                                 all((destination / name).stat().st_size > 0 for name in expected))
                    except (OSError, KeyError, ValueError, json.JSONDecodeError):
                        valid = False
                    if not valid:
                        raise ValueError(f"refusing to overwrite invalid existing sample: {destination}")
                    counts["skipped"] += 1
                    continue
                try:
                    if self.formal:
                        validate_version_binding(candidate)
                    if abs(candidate.duration_seconds - self.frames / self.fps) > 1e-6:
                        raise ValueError("window duration must equal frames / fps")
                    parsed = urlparse(candidate.media_uri)
                    media_identity = (candidate.media_uri, candidate.media_version_id)
                    if media_identity != cached_identity:
                        if cached_source is not None:
                            cached_source.unlink(missing_ok=True)
                        cached_source = root / f"source-{index:06d}{Path(parsed.path).suffix.lower()}"
                        extra_args = ({"VersionId": candidate.media_version_id}
                                      if candidate.media_version_id else None)
                        self.s3.download_file(parsed.netloc, parsed.path.lstrip("/"),
                                              str(cached_source), ExtraArgs=extra_args)
                        cached_identity = media_identity
                    assert cached_source is not None
                    source = cached_source
                    work = root / sample_id
                    work.mkdir()
                    crop = candidate.crop
                    known = render_pair(source, work / "input_video.mp4", work / "target_video.mp4",
                        width=self.width, height=self.height, fps=self.fps, frames=self.frames,
                        width_ratio=float(crop["width_ratio"]), height_ratio=float(crop["height_ratio"]),
                        x_anchor=float(crop["x_anchor"]), y_anchor=float(crop["y_anchor"]),
                        start_seconds=candidate.media_start_seconds)
                    input_media, target_media = probe(work / "input_video.mp4"), probe(work / "target_video.mp4")
                    if input_media != target_media or input_media["num_frames"] != self.frames:
                        raise ValueError("input/target must be frame-aligned and have the requested frame count")
                    prompt = build_prompt(known, target_media)
                    (work / "prompt.txt").write_bytes((prompt + "\n").encode("utf-8"))
                    metadata = {"schema_version":"1.2", "sample_id":sample_id,
                        "task":{"id":TASK_ID,"name":TASK_NAME,"modality":"v2v"},
                        "source":{"dataset":candidate.dataset,"split":candidate.split,"sample_id":candidate.source_id,"uri":candidate.source_uri},
                        "media":{"input":{"file":"input_video.mp4",**input_media},"target":{"file":"target_video.mp4",**target_media}},
                        "pipeline":{"name":PIPELINE_NAME,"version":PIPELINE_VERSION,"commit":self.commit},
                        "optional":{"crop_profile":crop.get("name","custom"),"known_region":known,
                                    "source_window":{"start_seconds":candidate.source_start_seconds,"end_seconds":candidate.source_start_seconds+candidate.duration_seconds},
                                    "extraction":{"media_uri":candidate.media_uri,
                                                  "media_version_id":candidate.media_version_id,
                                                  "source_version_id":candidate.source_version_id,
                                                  "media_start_seconds":candidate.media_start_seconds}},
                        "identity":{"sample_fingerprint":""}}
                    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                    validate_metadata(metadata, sample_id=sample_id)
                    metadata_bytes = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                    (work / "metadata.json").write_bytes(metadata_bytes)
                    os.replace(work, destination)
                    counts["generated"] += 1
                except Exception:
                    counts["failed"] += 1
                    raise
        return counts
