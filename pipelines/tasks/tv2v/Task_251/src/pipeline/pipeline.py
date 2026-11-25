from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import boto3

from core.base import TaskSample, probe_video, validate_sample, write_sample
from .config import (FPS, FRAME_COUNT, HEIGHT, INPUT_VIEW, PIPELINE_NAME,
                     PIPELINE_VERSION, PROMPT, RAW_PREFIX, REPO, REVISION,
                     TARGET_VIEW, TASK_ID, TASK_NAME, WIDTH)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inventory(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("source inventory SHA-256 mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if any(row["repo"] != REPO or row["revision"] != REVISION for row in rows):
        raise ValueError("source inventory identity drift")
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        parts = row["path"].split("/")
        if len(parts) != 4 or parts[0] != "videos":
            raise ValueError(f"unexpected source path: {row['path']}")
        chunk, view, filename = parts[1:]
        if view not in {INPUT_VIEW, TARGET_VIEW}:
            raise ValueError(f"unexpected view: {view}")
        episode = filename.removeprefix("episode_").removesuffix(".mp4")
        if not episode.isdigit() or int(episode) // 1000 != int(chunk.removeprefix("chunk-")):
            raise ValueError(f"episode/chunk mismatch: {row['path']}")
        if view in grouped.setdefault(episode, {}):
            raise ValueError(f"duplicate source view: {episode}/{view}")
        grouped[episode][view] = row
    if any(set(views) != {INPUT_VIEW, TARGET_VIEW} for views in grouped.values()):
        raise ValueError("unpaired source episode")
    return [{"episode": episode, "views": grouped[episode]}
            for episode in sorted(grouped, key=int)]


def _selected(count: int, ordinals: list[int] | None, num_samples: int | None) -> list[int]:
    values = ordinals if ordinals is not None else list(range(min(count, num_samples or count)))
    if len(values) != len(set(values)) or any(value < 0 or value >= count for value in values):
        raise ValueError("candidate ordinals must be unique and in range")
    return values


def _common_window_start(input_frames: int, target_frames: int) -> int | None:
    common_frames = min(input_frames, target_frames)
    if common_frames < FRAME_COUNT:
        return None
    return (common_frames - FRAME_COUNT) // 2


def _encode(source: Path, destination: Path, start_frame: int) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-vf", f"select='between(n,{start_frame},{start_frame + FRAME_COUNT - 1})',setpts=N/{FPS}/TB",
        "-frames:v", str(FRAME_COUNT), "-an", "-r", str(FPS), "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
        "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0",
        "-movflags", "+faststart", "-video_track_timescale", "90000", "-map_metadata", "-1",
        str(destination),
    ]
    subprocess.run(command, check=True)


def generate(inventory_path: Path, inventory_sha256: str, output_root: Path, commit: str,
             num_samples: int | None = None, ordinals: list[int] | None = None,
             raw_cache: Path | None = None) -> dict[str, Any]:
    candidates = load_inventory(inventory_path, inventory_sha256)
    chosen = _selected(len(candidates), ordinals, num_samples)
    raw_cache = raw_cache or Path("/tmp/task251-raw-cache")
    s3 = boto3.client("s3", region_name="us-east-2")
    bucket = "__OMNI_TV2V_BUCKET__"
    raw_key_prefix = RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/") + "/"
    written = skipped = 0
    excluded_short = []
    for ordinal in chosen:
        candidate = candidates[ordinal]
        episode = candidate["episode"]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{int(episode):09d}"
        existing = output_root / sample_id
        if existing.exists():
            validate_sample(existing, commit, sample_id)
            skipped += 1
            continue
        with tempfile.TemporaryDirectory(prefix=f"task251-{episode}-") as tmp_name:
            tmp = Path(tmp_name)
            sources = {}
            probes = {}
            raw_identity = {}
            for role, view in (("input", INPUT_VIEW), ("target", TARGET_VIEW)):
                row = candidate["views"][view]
                key = raw_key_prefix + row["path"]
                head = s3.head_object(Bucket=bucket, Key=key)
                if head["ContentLength"] != row["bytes"]:
                    raise ValueError(f"Raw S3/inventory size mismatch: {row['path']}")
                cached = raw_cache / row["path"]
                if not cached.exists():
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    s3.download_file(bucket, key, str(cached))
                if cached.stat().st_size != row["bytes"]:
                    raise ValueError(f"Raw size mismatch: {row['path']}")
                sources[role] = cached
                probes[role] = probe_video(cached)
                raw_identity[role] = {"key": key, "bytes": row["bytes"],
                                      "version_id": head.get("VersionId"),
                                      "etag": head["ETag"].strip('"'),
                                      "lfs_sha256": row["lfs_sha256"]}
            for role in ("input", "target"):
                probe = probes[role]
                if (probe["width"], probe["height"]) != (WIDTH, HEIGHT) or abs(probe["fps"] - FPS) > 1e-9:
                    raise ValueError(f"Raw media contract mismatch: {episode}/{role}")
            common_frames = min(probes["input"]["num_frames"], probes["target"]["num_frames"])
            start = _common_window_start(probes["input"]["num_frames"],
                                         probes["target"]["num_frames"])
            if start is None:
                excluded_short.append({"ordinal": ordinal, "episode": episode,
                                       "common_frames": common_frames,
                                       "reason": "common_support_below_60_frames"})
                continue
            _encode(sources["input"], tmp / "input_video.mp4", start)
            _encode(sources["target"], tmp / "target_video.mp4", start)
            chunk = int(episode) // 1000
            source_uri = f"{RAW_PREFIX}/videos/chunk-{chunk:03d}/"
            sample = TaskSample(
                sample_id=sample_id, input_video=tmp / "input_video.mp4",
                target_video=tmp / "target_video.mp4", prompt=PROMPT,
                task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                source={"dataset": f"{REPO}@{REVISION}", "split": "train",
                        "sample_id": f"episode_{int(episode):06d}", "uri": source_uri},
                pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                optional={"episode_index": int(episode), "source_frame_start": start,
                          "source_frame_end": start + FRAME_COUNT, "source_common_frames": common_frames,
                          "input_view": INPUT_VIEW, "target_view": TARGET_VIEW,
                          "alignment": "shared_episode_frame_index_at_15fps",
                          "source_time_start_seconds": start / FPS,
                          "source_time_end_seconds": (start + FRAME_COUNT) / FPS,
                          "raw_objects": raw_identity,
                          "source_inventory_sha256": inventory_sha256},
            )
            status, destination = write_sample(sample, output_root)
            validate_sample(destination, commit, sample_id)
            written += status == "written"
            skipped += status == "skipped"
    return {"candidate_count": len(candidates), "selected_count": len(chosen),
            "written": written, "skipped": skipped,
            "excluded_short_count": len(excluded_short),
            "excluded_short": excluded_short,
            "inventory_sha256": inventory_sha256}
