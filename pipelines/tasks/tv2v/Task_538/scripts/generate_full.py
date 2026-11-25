#!/usr/bin/env python3
"""Create the complete Task 538 Final payload in a local staging directory.

This command deliberately does not upload to S3.  It requires a complete,
exact-version Raw manifest and both immutable census records before it opens a
single source archive.  The caller can therefore run it on the approved
compute boundary and publish the resulting staging directory only after the
canonical Final-prefix authorization is separately recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.catalog import Candidate, trajectory_split  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.metadata import build_metadata, verify_local_sources  # noqa: E402
from src.pipeline.render import decode_depth, depth_to_turbo, stereo_frame  # noqa: E402


FULL_RAW_SCHEMA = "task538-full-raw-manifest/1"
RUN_ID = re.compile(r"^[0-9a-f]{64}$")
ARCHIVES = ("image_lcam_front.zip", "image_rcam_front.zip", "depth_lcam_front.zip")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generation_manifest(
    *, run_id: str, producing_commit: str, source_census: dict[str, Any],
    depth_census: dict[str, Any], raw_manifest: dict[str, Any],
    candidate_count: int, output: Path,
) -> dict[str, Any]:
    """Describe the completed payload without invocation-specific resume counts."""
    manifest = {
        "schema": "task538-full-generation-run/1",
        "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name, "modality": "v2v"},
        "run_id": run_id,
        "producing_commit": producing_commit,
        "source_census_digest": source_census["census_digest"],
        "depth_census_digest": depth_census["depth_census_digest"],
        "raw_manifest_digest": raw_manifest["manifest_digest"],
        "candidate_count": candidate_count,
        "output": str(output),
    }
    manifest["manifest_digest"] = canonical_sha256(manifest)
    return manifest


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_census(path: Path) -> dict[str, Any]:
    value = read_json(path)
    if value.get("schema") != "task538-gate-a-source-census/2":
        raise ValueError("source census schema mismatch")
    if value.get("complete_archive_population") is not True:
        raise ValueError("Full generation requires the complete source census")
    observed = value.get("census_digest")
    expected = canonical_sha256({key: item for key, item in value.items() if key != "census_digest"})
    if observed != expected:
        raise ValueError("source census digest mismatch")
    return value


def load_depth_census(path: Path, source_census: dict[str, Any]) -> dict[str, Any]:
    value = read_json(path)
    if value.get("schema") != "task538-depth-validity-census/1":
        raise ValueError("depth census schema mismatch")
    if value.get("source_census_digest") != source_census["census_digest"]:
        raise ValueError("depth census is not bound to the supplied source census")
    observed = value.get("depth_census_digest")
    expected = canonical_sha256({key: item for key, item in value.items() if key != "depth_census_digest"})
    if observed != expected:
        raise ValueError("depth census digest mismatch")
    if value.get("summary", {}).get("rejected_window_count") != 0:
        raise ValueError("Full generation requires zero rejected windows in the approved depth census")
    return value


def load_raw_manifest(path: Path, source_census: dict[str, Any]) -> dict[str, Any]:
    value = read_json(path)
    if value.get("schema") != FULL_RAW_SCHEMA:
        raise ValueError("Full Raw manifest schema mismatch")
    if value.get("task") != {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name, "modality": "v2v"}:
        raise ValueError("Full Raw manifest task identity mismatch")
    upstream = value.get("upstream") or {}
    if upstream.get("revision") != DEFAULT_CONFIG.upstream_revision:
        raise ValueError("Full Raw manifest upstream revision mismatch")
    if not upstream.get("raw_ingest_revision"):
        raise ValueError("Full Raw manifest must bind the Raw ingest revision")
    if upstream.get("source_census_digest") != source_census["census_digest"]:
        raise ValueError("Full Raw manifest is not bound to the source census")
    observed = value.get("manifest_digest")
    expected = canonical_sha256({key: item for key, item in value.items() if key != "manifest_digest"})
    if observed != expected:
        raise ValueError("Full Raw manifest digest mismatch")

    expected_archives = {
        item["path"]: (item["bytes"], item["sha256"])
        for item in source_census["source_archives"]
    }
    archives = value.get("archives")
    if not isinstance(archives, list):
        raise ValueError("Full Raw manifest archives must be a list")
    observed_archives = {}
    for item in archives:
        path_value = item.get("path")
        if path_value in observed_archives:
            raise ValueError(f"duplicate Raw manifest archive: {path_value}")
        if not item.get("uri", "").startswith("s3://"):
            raise ValueError(f"Raw manifest URI must be canonical S3: {path_value}")
        if not item.get("version_id") or item["version_id"] == "null":
            raise ValueError(f"Raw manifest lacks VersionId: {path_value}")
        if path_value not in expected_archives:
            raise ValueError(f"Raw manifest has archive outside source census: {path_value}")
        if (item.get("bytes"), item.get("sha256")) != expected_archives[path_value]:
            raise ValueError(f"Raw manifest archive identity drift: {path_value}")
        observed_archives[path_value] = item
    if set(observed_archives) != set(expected_archives):
        missing = sorted(set(expected_archives) - set(observed_archives))
        raise ValueError(f"Full Raw manifest is incomplete; missing {len(missing)} archives")
    return value


def candidates_from_depth_census(depth_census: dict[str, Any], source_census: dict[str, Any]) -> list[Candidate]:
    source_ids = {row["source_id"] for row in source_census["trajectories"]}
    accepted = [window for window in depth_census["windows"] if window.get("accepted") is True]
    accepted.sort(key=lambda item: int(item["provisional_ordinal"]))
    candidates = []
    for ordinal, window in enumerate(accepted):
        expected_id = f"Task_538_stereo_rgb_to_metric_depth_video_{ordinal:09d}"
        if window.get("sample_id") != expected_id:
            raise ValueError(f"depth census sample ordering drift at ordinal {ordinal}")
        source_id = str(window["source_id"])
        if source_id not in source_ids or window.get("split") != trajectory_split(source_id):
            raise ValueError(f"depth census source/split drift: {source_id}")
        candidates.append(
            Candidate(
                ordinal=ordinal,
                source_id=source_id,
                split=str(window["split"]),
                start_frame_id=int(window["frame_start"]),
                end_frame_id_exclusive=int(window["frame_end_exclusive"]),
            )
        )
    expected_count = depth_census["summary"]["eligible_window_count"]
    if len(candidates) != expected_count:
        raise ValueError("depth census eligible count drift")
    return candidates


def write_lossless_video(path: Path, frames: list[np.ndarray], width: int) -> None:
    if not frames or any(frame.shape != (640, width, 3) or frame.dtype != np.uint8 for frame in frames):
        raise ValueError("generated frames do not match the frozen RGB contract")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x640", "-r", "10",
        "-i", "-", "-an", "-c:v", "libx264rgb", "-crf", "0", "-preset", "medium",
        "-pix_fmt", "rgb24", str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode lossless RGB video")
    except Exception:
        process.kill()
        process.wait()
        raise


def group_archives(raw_root: Path, raw_manifest: dict[str, Any], source_group: str) -> dict[str, zipfile.ZipFile]:
    result = {}
    for item in raw_manifest["archives"]:
        path = Path(item["path"])
        if str(path.parent) != source_group:
            continue
        name = path.name
        if name not in ARCHIVES:
            raise ValueError(f"unexpected archive in source group: {path}")
        result[name] = zipfile.ZipFile(raw_root / path)
    if set(result) != set(ARCHIVES):
        raise ValueError(f"source group is incomplete: {source_group}")
    return result


def sample_output_complete(path: Path, candidate: Candidate) -> bool:
    expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if not path.is_dir():
        return False
    observed = {item.name for item in path.iterdir() if item.is_file()}
    if observed != expected:
        raise ValueError(f"partial or unexpected existing sample output: {path}")
    metadata = read_json(path / "metadata.json")
    if metadata.get("sample_id") != candidate.sample_id:
        raise ValueError(f"existing sample identity drift: {path}")
    return True


def generate_candidate(
    *, candidate: Candidate, archives: dict[str, zipfile.ZipFile], output_root: Path,
    repository_root: Path, raw_root: Path, raw_manifest: dict[str, Any], producing_commit: str,
) -> str:
    sample_dir = output_root / candidate.sample_id
    if sample_output_complete(sample_dir, candidate):
        return "skipped"
    partial_dir = output_root / f".{candidate.sample_id}.partial"
    if partial_dir.exists():
        raise FileExistsError(f"refusing to reuse or overwrite partial output: {partial_dir}")
    partial_dir.mkdir(parents=True, exist_ok=False)
    left_zip = archives["image_lcam_front.zip"]
    right_zip = archives["image_rcam_front.zip"]
    depth_zip = archives["depth_lcam_front.zip"]
    left_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    for frame_id in candidate.frame_ids:
        left_name = f"{candidate.source_id}/image_lcam_front/{frame_id:06d}_lcam_front.png"
        right_name = f"{candidate.source_id}/image_rcam_front/{frame_id:06d}_rcam_front.png"
        depth_name = f"{candidate.source_id}/depth_lcam_front/{frame_id:06d}_lcam_front_depth.png"
        with Image.open(left_zip.open(left_name)) as image:
            left = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(right_zip.open(right_name)) as image:
            right = np.asarray(image.convert("RGB"), dtype=np.uint8)
        depth = decode_depth(depth_zip.read(depth_name))
        left_frames.append(stereo_frame(left, right))
        target_frames.append(depth_to_turbo(depth))
    media = {
        "input": {"file": "input_video.mp4", "width": 1280, "height": 640, "fps": 10.0, "num_frames": len(left_frames)},
        "target": {"file": "target_video.mp4", "width": 640, "height": 640, "fps": 10.0, "num_frames": len(target_frames)},
    }
    write_lossless_video(partial_dir / "input_video.mp4", left_frames, 1280)
    write_lossless_video(partial_dir / "target_video.mp4", target_frames, 640)
    (partial_dir / "prompt.txt").write_text(DEFAULT_CONFIG.prompt + "\n", encoding="utf-8")
    metadata = build_metadata(
        repository_root=repository_root,
        raw_root=raw_root,
        candidate=candidate,
        media=media,
        source_receipt=raw_manifest,
        verify_sources=False,
        producing_commit=producing_commit,
    )
    (partial_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial_dir.rename(sample_dir)
    return "generated"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-census", type=Path, required=True)
    parser.add_argument("--depth-census", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    args = parser.parse_args()
    if not RUN_ID.fullmatch(args.run_id):
        raise ValueError("--run-id must be a 64-character lowercase SHA-256 identifier")
    DEFAULT_CONFIG.validate()
    producing_commit = resolve_clean_commit(args.repository_root)
    source_census = load_census(args.source_census)
    depth_census = load_depth_census(args.depth_census, source_census)
    raw_manifest = load_raw_manifest(args.raw_manifest, source_census)
    verify_local_sources(args.raw_root, raw_manifest)
    candidates = candidates_from_depth_census(depth_census, source_census)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = generation_manifest(
        run_id=args.run_id, producing_commit=producing_commit,
        source_census=source_census, depth_census=depth_census,
        raw_manifest=raw_manifest, candidate_count=len(candidates), output=args.output,
    )
    manifest_path = args.output / "_FULL_GENERATION_RUN.json"
    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"refusing to resume a different run: {manifest_path}")

    generated = skipped = 0
    current_group = None
    archives: dict[str, zipfile.ZipFile] = {}
    try:
        for candidate in candidates:
            source_group = candidate.source_id.rsplit("/", 1)[0]
            if source_group != current_group:
                for archive in archives.values():
                    archive.close()
                archives = group_archives(args.raw_root, raw_manifest, source_group)
                current_group = source_group
            result = generate_candidate(
                candidate=candidate,
                archives=archives,
                output_root=args.output,
                repository_root=args.repository_root,
                raw_root=args.raw_root,
                raw_manifest=raw_manifest,
                producing_commit=producing_commit,
            )
            if result == "generated":
                generated += 1
            else:
                skipped += 1
            if (generated + skipped) % 100 == 0:
                print(json.dumps({"status": "PROGRESS", "processed": generated + skipped, "generated": generated, "skipped": skipped}, sort_keys=True), flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    if not manifest_path.exists():
        manifest_path.write_text(payload, encoding="utf-8")
    print(json.dumps({"status": "PASS", "candidate_count": len(candidates), "generated": generated, "skipped": skipped, "producing_commit": producing_commit, "manifest": str(manifest_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
