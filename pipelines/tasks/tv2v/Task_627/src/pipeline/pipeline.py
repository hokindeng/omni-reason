"""Task 627 catalog and formal four-file generation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from core import compute_sample_fingerprint, resolve_clean_commit

from .config import (
    DATASET,
    EXPECTED_EPISODES,
    FPS,
    FRAME_COUNT,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    REPOSITORY_ROOT,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .media import compose_bilateral, decode_window, encode_h264
from .contracts import probe_video, sha256_file, validate_sample
from .source import Candidate, build_candidates, candidate_record, load_episodes


def publisher_relpaths(candidate: Candidate) -> dict[str, str]:
    episode = candidate.episode
    task_dir = f"{episode.task_suite}_task{episode.task_id}"
    base = f"{episode.subset}/{episode.task_suite}/{task_dir}/video_datasets/{task_dir}"
    demo = episode.aligned_demo
    return {
        "eye_in_hand_rgb": f"{base}/videos/{demo}_eye_in_hand_rgb.mp4",
        "gsmini_left_markers_rgb": f"{base}/tactile_outputs/{demo}_gsmini_left_markers_rgb.mp4",
        "gsmini_right_markers_rgb": f"{base}/tactile_outputs/{demo}_gsmini_right_markers_rgb.mp4",
    }


def verify_source_media(candidate: Candidate) -> None:
    episode = candidate.episode
    paths = (episode.eye_video, episode.left_video, episode.right_video)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
        fps = float(frames) / float(seconds)
        if int(frames) != episode.num_samples:
            raise ValueError(f"{path}: {frames} frames != manifest {episode.num_samples}")
        if abs(fps - FPS) > 0.05:
            raise ValueError(f"{path}: fps {fps} != {FPS}")


def load_raw_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "task627-raw-manifest/1":
        raise ValueError("unexpected Raw manifest schema")
    if manifest.get("dataset") != DATASET or manifest.get("source_revision") != SOURCE_REVISION:
        raise ValueError("Raw manifest source identity mismatch")
    if manifest.get("raw_s3_uri") != RAW_S3_URI:
        raise ValueError("Raw manifest must bind the canonical Task 627 Raw prefix")
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("Raw manifest objects must be non-empty")
    paths: set[str] = set()
    for item in objects:
        if not isinstance(item, dict) or set(item) != {"path", "bytes", "sha256", "version_id"}:
            raise ValueError("Raw manifest object fields are not canonical")
        if item["path"] in paths or not item["version_id"]:
            raise ValueError("Raw manifest object path/version identity invalid")
        paths.add(item["path"])
    return manifest


def verify_candidate_raw(candidate: Candidate, manifest: dict[str, Any]) -> None:
    index = {item["path"]: item for item in manifest["objects"]}
    logical = publisher_relpaths(candidate)
    local = {
        "eye_in_hand_rgb": candidate.episode.eye_video,
        "gsmini_left_markers_rgb": candidate.episode.left_video,
        "gsmini_right_markers_rgb": candidate.episode.right_video,
    }
    for role, relative in logical.items():
        item = index.get(relative)
        if item is None:
            raise ValueError(f"Raw manifest missing {relative}")
        path = local[role]
        if path.stat().st_size != int(item["bytes"]) or sha256_file(path) != item["sha256"]:
            raise ValueError(f"local Raw bytes differ from manifest: {relative}")


def render_media(candidate: Candidate, output_dir: Path) -> dict[str, Any]:
    verify_source_media(candidate)
    eye, eye_hashes, _ = decode_window(candidate.episode.eye_video, candidate.start, FRAME_COUNT)
    left, left_hashes, _ = decode_window(candidate.episode.left_video, candidate.start, FRAME_COUNT)
    right, right_hashes, _ = decode_window(candidate.episode.right_video, candidate.start, FRAME_COUNT)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"media output directory is not empty: {output_dir}")
    encode_h264(eye, output_dir / "input_video.mp4", FPS, FRAME_COUNT)
    encode_h264(
        (compose_bilateral(l_frame, r_frame) for l_frame, r_frame in zip(left, right, strict=True)),
        output_dir / "target_video.mp4",
        FPS,
        FRAME_COUNT,
    )
    return {
        "input_source_frame_sha256": eye_hashes,
        "left_source_frame_sha256": left_hashes,
        "right_source_frame_sha256": right_hashes,
        "input": probe_video(output_dir / "input_video.mp4"),
        "target": probe_video(output_dir / "target_video.mp4"),
    }


def _metadata(candidate: Candidate, media: dict[str, Any], commit: str, raw_s3_uri: str) -> dict[str, Any]:
    episode = candidate.episode
    source_id = f"{episode.episode_key}#frames={candidate.start}:{candidate.stop}"
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": episode.subset,
            "sample_id": source_id,
            "uri": raw_s3_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", **media["input"]},
            "target": {"file": "target_video.mp4", **media["target"]},
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "publisher_task_id": episode.task_id,
            "aligned_demo": episode.aligned_demo,
            "demo_id": episode.demo_id,
            "language": episode.language,
            "frame_window": {"start": candidate.start, "stop_exclusive": candidate.stop},
            "publisher_paths": publisher_relpaths(candidate),
            "source_revision": SOURCE_REVISION,
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def generate_sample(candidate: Candidate, output_root: Path, commit: str, raw_s3_uri: str) -> dict[str, Any]:
    destination = output_root / candidate.sample_id
    if destination.exists():
        metadata = validate_sample(destination, commit)
        expected = _metadata(candidate, metadata["media"], commit, raw_s3_uri)
        if metadata != expected:
            raise FileExistsError(f"existing sample identity differs: {destination}")
        return {"sample_id": candidate.sample_id, "action": "skipped-valid", "path": str(destination)}
    staging = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root))
    try:
        media = render_media(candidate, staging)
        (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8", newline="\n")
        metadata = _metadata(candidate, media, commit, raw_s3_uri)
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        validate_sample(staging, commit, sample_id=candidate.sample_id)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {
        "sample_id": candidate.sample_id,
        "action": "generated",
        "path": str(destination),
        "files": {name: sha256_file(destination / name) for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=os.environ.get("SOFTVTBENCH_DATA"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--raw-s3-uri", default=RAW_S3_URI)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices", help="comma-separated 1-based global candidate indices")
    parser.add_argument("--catalog-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source_root is None:
        raise ValueError("--source-root or SOFTVTBENCH_DATA is required")
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    episodes = load_episodes(args.source_root)
    candidates = build_candidates(args.source_root)
    if len(episodes) != EXPECTED_EPISODES:
        raise ValueError(f"expected {EXPECTED_EPISODES} episodes, found {len(episodes)}")
    if args.catalog_only:
        print(json.dumps({
            "dataset": DATASET,
            "revision": SOURCE_REVISION,
            "episodes": len(episodes),
            "candidates": len(candidates),
            "available_candidates": sum(candidate_record(item)["source_available"] for item in candidates),
        }, indent=2))
        return
    if args.output_root is None or args.raw_manifest is None:
        raise ValueError("formal generation requires --output-root and --raw-manifest")
    if args.raw_s3_uri != RAW_S3_URI:
        raise ValueError("alternate Raw prefix is forbidden")
    manifest = load_raw_manifest(args.raw_manifest)
    if args.candidate_indices:
        indices = [int(value) for value in args.candidate_indices.split(",")]
        if indices != sorted(set(indices)) or min(indices, default=0) <= 0 or max(indices, default=0) > len(candidates):
            raise ValueError("candidate indices must be unique, increasing, and in range")
        selected = [candidates[index - 1] for index in indices]
    else:
        selected = candidates[: args.num_samples] if args.num_samples is not None else candidates
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for candidate in selected:
        verify_candidate_raw(candidate, manifest)
        results.append(generate_sample(candidate, args.output_root, commit, args.raw_s3_uri))
    report = {
        "schema": "task627-local-generation-report/1",
        "producing_commit": commit,
        "raw_manifest_sha256": sha256_file(args.raw_manifest),
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
