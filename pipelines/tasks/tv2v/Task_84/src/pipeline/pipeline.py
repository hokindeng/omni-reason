"""Canonical Raw-to-Final pipeline for Task 84."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import boto3
import cv2
import numpy as np

from core import (TaskSample, compute_sample_fingerprint, publish_sample, sample_exists,
                  validate_sample, video_metadata, write_sample)
from . import config as defaults


@dataclass(frozen=True)
class SceneCandidate:
    split: str
    scene_dir: Path

    @property
    def source_id(self) -> str:
        return f"{self.split}/{self.scene_dir.name}"

    @property
    def sample_id(self) -> str:
        numeric_id = int(hashlib.sha256(self.source_id.encode("utf-8")).hexdigest(), 16) % 1_000_000_000
        return f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{numeric_id:09d}"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def resolve_split_root(raw_root: Path, split: str) -> Path | None:
    candidates = (
        raw_root / split,
        raw_root / f"{split}_jpg",
        raw_root / "MIT_Multi_Illumination" / split,
        raw_root / "MIT_Multi_Illumination" / f"{split}_jpg",
    )
    match = next((path for path in candidates if path.is_dir()), None)
    if match:
        return match
    if raw_root.name in {split, f"{split}_jpg"} and any(raw_root.glob("*/dir_0_mip2.jpg")):
        return raw_root
    return None


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise ValueError(f"unsafe zip member: {member.filename}")
        handle.extractall(destination)


def validate_scene(scene_dir: Path) -> tuple[list[Path], list[dict], dict]:
    frames = [scene_dir / f"dir_{direction}_mip2.jpg" for direction in defaults.LIGHT_PATH]
    missing = [path.name for path in frames if not path.is_file()]
    if missing:
        raise ValueError(f"{scene_dir.name}: missing scene frames: {', '.join(missing)}")
    probe_dir = scene_dir / "probes"
    missing_probes = [
        name
        for direction in defaults.LIGHT_PATH
        for name in (f"dir_{direction}_chrome256.jpg", f"dir_{direction}_gray256.jpg")
        if not (probe_dir / name).is_file()
    ]
    if missing_probes:
        raise ValueError(f"{scene_dir.name}: missing probe evidence: {', '.join(missing_probes)}")
    for required in ("meta.json", "thumb.jpg", "materials_mip2.png"):
        if not (scene_dir / required).is_file():
            raise ValueError(f"{scene_dir.name}: missing required source asset: {required}")
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    direction_records = meta.get("directions", [])
    if not isinstance(direction_records, list):
        raise ValueError(f"{scene_dir.name}: meta.json directions must be a list")
    try:
        direction_ids = [int(item["direction_id"]) for item in direction_records]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{scene_dir.name}: invalid direction_id in meta.json") from error
    expected_ids = {-1, *defaults.LIGHT_PATH}
    if len(direction_ids) != len(set(direction_ids)) or set(direction_ids) != expected_ids:
        raise ValueError(f"{scene_dir.name}: meta.json must contain each direction_id -1..24 exactly once")
    directions = dict(zip(direction_ids, direction_records))
    ordered = [directions[item] for item in defaults.LIGHT_PATH]
    excluded_ambient = directions[-1]
    ambient_values = (
        float(excluded_ambient["phi"]),
        float(excluded_ambient["theta"]),
        float(excluded_ambient["brightness_normalization"]),
    )
    if not all(math.isfinite(value) for value in ambient_values) or ambient_values[2] <= 0:
        raise ValueError(f"{scene_dir.name}: invalid direction_id -1 calibration")
    for direction_id, (phi, theta) in enumerate(defaults.CALIBRATED_DIRECTIONS):
        item = ordered[direction_id]
        values = (float(item["phi"]), float(item["theta"]),
                  float(item["brightness_normalization"]))
        if not all(math.isfinite(value) for value in values) or values[2] <= 0:
            raise ValueError(f"{scene_dir.name}: invalid calibration for direction {direction_id}")
        if abs(values[0] - phi) > 1e-6 or abs(values[1] - theta) > 1e-6:
            raise ValueError(f"{scene_dir.name}: unexpected phi/theta calibration for direction {direction_id}")
    return frames, ordered, excluded_ambient


def _run_ffmpeg(command: list[str]) -> None:
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is required but was not found on PATH") from error


def render_videos(frames: list[Path], destination: Path, fps: int) -> tuple[Path, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    concat_file = destination / "target_frames.txt"

    def concat_path(path: Path) -> str:
        return path.as_posix().replace("'", "'\\''")

    duration = 1.0 / fps
    entries = "".join(f"file '{concat_path(path)}'\nduration {duration:.12f}\n" for path in frames)
    entries += f"file '{concat_path(frames[-1])}'\n"
    concat_file.write_text(entries, encoding="utf-8")
    video_filter = "scale=trunc(iw/2)*2:trunc(ih/2)*2:in_range=pc:out_range=tv,format=yuv420p"
    common = ["-hide_banner", "-loglevel", "error", "-y"]
    input_path, target_path = destination / "input.mp4", destination / "target.mp4"
    _run_ffmpeg(["ffmpeg", *common, "-loop", "1", "-framerate", str(fps), "-i", str(frames[0]),
                 "-frames:v", str(len(frames)), "-vf", video_filter, "-c:v", "libx264",
                 "-crf", "0", "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart",
                 str(input_path)])
    _run_ffmpeg(["ffmpeg", *common, "-f", "concat", "-safe", "0", "-r", str(fps),
                 "-i", str(concat_file), "-frames:v", str(len(frames)), "-vf", video_filter,
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_range", "tv",
                 "-movflags", "+faststart", str(target_path)])
    return input_path, target_path


def _decoded_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def validate_task_sample(sample_dir: Path, fps: int = defaults.FPS) -> None:
    """Enforce Task 84's fixed-scene, 25-state illumination relationship."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    input_media = video_metadata(sample_dir / "input_video.mp4")
    target_media = video_metadata(sample_dir / "target_video.mp4")
    if input_media != target_media:
        raise ValueError("Task_84 input and target must have matching media properties")
    if input_media["num_frames"] != len(defaults.LIGHT_PATH) or abs(input_media["fps"] - fps) > 0.01:
        raise ValueError("Task_84 videos must contain exactly 25 frames at the configured FPS")
    input_frames = _decoded_frames(sample_dir / "input_video.mp4")
    target_frames = _decoded_frames(sample_dir / "target_video.mp4")
    if len(input_frames) != len(defaults.LIGHT_PATH) or len(target_frames) != len(defaults.LIGHT_PATH):
        raise ValueError("Task_84 decoded frame count is invalid")
    if any(np.max(cv2.absdiff(input_frames[0], frame)) != 0 for frame in input_frames[1:]):
        raise ValueError("Task_84 input must repeat one fixed initial-light frame")
    if all(np.max(cv2.absdiff(target_frames[0], frame)) == 0 for frame in target_frames[1:]):
        raise ValueError("Task_84 target must contain changing illumination states")


class TaskPipeline:
    def __init__(self, values: dict | None = None, *, s3_client=None):
        values = values or {}
        self.raw_root = Path(values.get("raw_root", defaults.RAW_ROOT))
        self.stage = str(values.get("stage", "local"))
        self.pr_number = values.get("pr_number")
        self.head_sha = values.get("head_sha")
        self.approved_merge_commit = values.get("approved_merge_commit")
        self.generation_run_id = values.get("generation_run_id")
        self.repository_root = Path(
            values.get("repository_root", Path(__file__).resolve().parents[4])
        )
        self.producing_commit = self._producing_commit()
        self.publish_uri = self._publication_uri()
        self.output_root = Path(values.get("output_root", self._default_output_root()))
        self.raw_s3_uri = str(values.get("raw_s3_uri", defaults.RAW_S3_URI)).rstrip("/")
        self.split = values.get("split", "all")
        self.requested = set(values.get("scenes", []))
        self.num_samples = values.get("num_samples")
        self.fps = int(values.get("fps", defaults.FPS))
        self.dry_run = bool(values.get("dry_run", False))
        self.resume = bool(values.get("resume", True))
        if self.fps < 1:
            raise ValueError("fps must be positive")
        self.s3 = s3_client or boto3.client("s3", region_name="us-east-2")

    @staticmethod
    def _exact_sha(value: object) -> bool:
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None

    def _publication_uri(self) -> str | None:
        if self.stage == "local":
            return None
        if self.stage == "validation":
            if not self._exact_sha(self.head_sha):
                raise ValueError("validation stage requires an exact 40-character lowercase head SHA")
            if not re.fullmatch(r"[0-9a-f]{64}", str(self.generation_run_id)):
                raise ValueError("validation stage requires a sealed generation run ID")
            return f"{defaults.VALIDATION_S3_URI}/{self.generation_run_id}/gate-b"
        if self.stage == "final":
            if not self._exact_sha(self.approved_merge_commit):
                raise ValueError(
                    "final stage requires the exact 40-character lowercase merged Gate-B commit")
            if not re.fullmatch(r"[0-9a-f]{64}", str(self.generation_run_id)):
                raise ValueError("final stage requires a sealed generation run ID")
            return defaults.FINAL_S3_URI
        raise ValueError(f"Unknown publication stage: {self.stage}")

    def _producing_commit(self) -> str | None:
        if self.stage == "local":
            return None
        expected = self.head_sha if self.stage == "validation" else self.approved_merge_commit
        if not self._exact_sha(expected):
            return None
        status = subprocess.run(
            ["git", "-C", str(self.repository_root), "status", "--porcelain=v1",
             "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
        )
        if status.stdout:
            raise ValueError("formal generation requires a clean worktree")
        head = subprocess.run(
            ["git", "-C", str(self.repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if head != expected:
            raise ValueError("formal generation identity must equal the clean checkout HEAD")
        return head

    def _default_output_root(self) -> Path:
        if self.stage == "local":
            return defaults.LOCAL_OUTPUT_ROOT
        if self.stage == "validation":
            return defaults.VALIDATION_OUTPUT_ROOT / str(self.generation_run_id) / "gate-b"
        return defaults.FINAL_OUTPUT_ROOT / str(self.generation_run_id)

    def _raw_location(self) -> tuple[str, str]:
        parsed = urlparse(self.raw_s3_uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(f"Invalid Raw S3 URI: {self.raw_s3_uri}")
        return parsed.netloc, parsed.path.strip("/")

    def _materialize_split(self, split: str) -> Path:
        existing = resolve_split_root(self.raw_root, split)
        if existing:
            return existing
        bucket, prefix = self._raw_location()
        archive = self.raw_root / f"{split}_jpg.zip"
        destination = self.raw_root / f"{split}_jpg"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(bucket, f"{prefix}/{split}_jpg.zip", str(archive))
        destination.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(archive, destination)
        extracted = resolve_split_root(self.raw_root, split)
        if not extracted:
            raise ValueError(f"{split}_jpg.zip did not contain the documented scene layout")
        return extracted

    def candidates(self) -> list[SceneCandidate]:
        wanted = defaults.SPLIT_ORDER if self.split == "all" else (self.split,)
        candidates: list[SceneCandidate] = []
        for split in wanted:
            root = self._materialize_split(split)
            candidates.extend(SceneCandidate(split, path) for path in sorted(root.iterdir())
                              if path.is_dir() and (path / "dir_0_mip2.jpg").is_file()
                              and f"{split}/{path.name}" not in defaults.PRIVACY_EXCLUDED_SOURCE_IDS)
            if self.num_samples is not None and not self.requested and len(candidates) >= int(self.num_samples):
                break
        if self.requested:
            candidates = [item for item in candidates if item.scene_dir.name in self.requested]
            found = {item.scene_dir.name for item in candidates}
            if found != self.requested:
                raise ValueError(f"Requested scenes not found: {', '.join(sorted(self.requested - found))}")
        if not candidates:
            raise ValueError("No eligible MIT Multi-Illumination scenes found")
        return candidates[: int(self.num_samples)] if self.num_samples is not None else candidates

    def _render(self, candidate: SceneCandidate, sample_id: str) -> Path:
        frames, directions, excluded_ambient = validate_scene(candidate.scene_dir)
        with tempfile.TemporaryDirectory(prefix="task84-") as temporary:
            input_path, target_path = render_videos(frames, Path(temporary), self.fps)
            input_media, target_media = video_metadata(input_path), video_metadata(target_path)
            source_uri = f"{self.raw_s3_uri}/{candidate.split}_jpg.zip"
            metadata = {
                "schema_version": "1.2", "sample_id": sample_id,
                "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME, "modality": "v2v"},
                "source": {"dataset": defaults.DATASET, "split": candidate.split,
                           "sample_id": candidate.source_id, "uri": source_uri},
                "media": {"input": {"file": "input_video.mp4", **input_media},
                          "target": {"file": "target_video.mp4", **target_media}},
                "pipeline": {
                    "name": defaults.TASK_NAME,
                    "version": defaults.PIPELINE_VERSION,
                    "commit": self.producing_commit
                    or "0000000000000000000000000000000000000000",
                },
                "optional": {
                    "direction_ids": list(defaults.LIGHT_PATH),
                    "calibration": [
                        {"direction_id": int(item["direction_id"]), "phi": float(item["phi"]),
                         "theta": float(item["theta"]),
                         "brightness_normalization": float(item["brightness_normalization"])}
                        for item in directions
                    ],
                    "excluded_direction": {
                        "direction_id": -1,
                        "reason": "upstream ambient/reference record has no paired target frame",
                        "phi": float(excluded_ambient["phi"]),
                        "theta": float(excluded_ambient["theta"]),
                        "brightness_normalization": float(
                            excluded_ambient["brightness_normalization"]),
                    },
                },
            }
            metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
            output = write_sample(TaskSample(sample_id, defaults.PROMPT, input_path, target_path,
                                             metadata), self.output_root)
        validate_task_sample(output, self.fps)
        return output

    def run(self) -> list[Path]:
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        for candidate in self.candidates():
            validate_scene(candidate.scene_dir)
            if self.dry_run:
                print(f"validated {candidate.source_id}: 25 frames + 50 probes")
                continue
            sample_id = candidate.sample_id
            if self.resume and self.publish_uri and sample_exists(
                    sample_id, self.publish_uri, s3_client=self.s3):
                print(f"[skip] {sample_id} already exists in {self.stage}")
                continue
            destination = self.output_root / sample_id
            if self.resume and destination.exists():
                validate_task_sample(destination, self.fps)
                print(f"[skip] {sample_id} already exists locally")
                continue
            output = self._render(candidate, sample_id)
            if self.publish_uri:
                publish_sample(output, self.publish_uri, s3_client=self.s3)
            outputs.append(output)
        return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Task 84 canonical V2V samples")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-s3-uri")
    parser.add_argument("--split", choices=("train", "test", "all"), default="all")
    parser.add_argument("--scene", action="append", default=[])
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process only the first N deterministic candidates")
    parser.add_argument("--fps", type=positive_int, default=defaults.FPS)
    parser.add_argument("--stage", choices=("local", "validation", "final"), default="local")
    parser.add_argument("--pr-number", type=positive_int)
    parser.add_argument("--head-sha")
    parser.add_argument("--approved-merge-commit")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    values = {"raw_root": args.raw_root, "output_root": args.output_root,
              "raw_s3_uri": args.raw_s3_uri, "split": args.split, "scenes": args.scene,
              "num_samples": args.num_samples, "fps": args.fps,
              "stage": args.stage, "pr_number": args.pr_number, "head_sha": args.head_sha,
              "approved_merge_commit": args.approved_merge_commit, "dry_run": args.dry_run}
    values["generation_run_id"] = args.generation_run_id
    outputs = TaskPipeline({key: value for key, value in values.items() if value is not None}).run()
    if not args.dry_run:
        print(f"generated and validated {len(outputs)} sample(s)")
