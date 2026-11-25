"""Exact-frame real-head-camera RV2V generation for Task 681."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_sample_directory
from src.source import (FPS, INPUT_FRAMES, PROMPT, REFERENCE_OFFSET,
                        STRIDE_FRAMES, TARGET_FRAMES, TASK_ID, TASK_NAME,
                        sample_id, sha256_file, source_lock)


def run(command: list[str]) -> bytes:
    return subprocess.check_output(command, stderr=subprocess.PIPE)


def probe(path: Path) -> dict:
    result = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-count_frames", "-show_entries",
                             "stream=width,height,avg_frame_rate,nb_read_frames,duration",
                             "-of", "json", str(path)]))
    if len(result["streams"]) != 1:
        raise ValueError("source must contain exactly one primary video stream")
    stream = result["streams"][0]
    if Fraction(stream["avg_frame_rate"]) != FPS:
        raise ValueError("source head camera must be exactly 30 fps")
    frames = int(stream["nb_read_frames"])
    if frames <= 0:
        raise ValueError("source head video is empty")
    return {"width": int(stream["width"]), "height": int(stream["height"]),
            "fps": FPS, "num_frames": frames}


def decode_all(path: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path),
                    "-map", "0:v:0", "-f", "null", "-"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def cut_video(source: Path, start: int, end: int, output: Path) -> None:
    run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source),
         "-map", "0:v:0", "-an", "-vf",
         f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-threads", "1", "-movflags", "+faststart",
         "-fps_mode", "passthrough", "-y", str(output)])


def extract_reference(source: Path, frame: int, output: Path) -> None:
    run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source),
         "-map", "0:v:0", "-an", "-vf", f"select=eq(n\\,{frame})",
         "-frames:v", "1", "-fps_mode", "passthrough", "-y", str(output)])


def atomic_no_replace(source: Path, destination: Path) -> None:
    if os.name == "nt":
        source.rename(destination)  # Windows rename fails when destination exists.
        return
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        raise OSError(ctypes.get_errno(), "atomic no-overwrite rename failed")


def raw_record(candidate: dict) -> dict:
    lock = source_lock()
    records = [row for row in lock["selected_source_objects"]
               if row["task_id"] == candidate["task_id"] and row["episode_id"] == candidate["episode_id"]]
    if len(records) > 1:
        raise ValueError("ambiguous selected existing S3 head video")
    record = records[0] if records else {
        "key": candidate["source_key"], "version_id": candidate["source_version_id"],
        "sha256": candidate["source_sha256"], "bytes": candidate["source_bytes"],
    }
    if (record["key"] != candidate["source_key"]
            or record["version_id"] != candidate["source_version_id"]
            or record["sha256"] != candidate["source_sha256"]
            or record["bytes"] != candidate["source_bytes"]):
        raise ValueError("candidate differs from exact-version S3 source")
    return record


def generate(candidate: dict, head: Path, out_root: Path, commit: str) -> dict:
    """Generate one selected candidate; reject conflict rather than overwrite."""
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("full producing commit required")
    sid = sample_id(candidate["candidate_id"])
    destination = out_root / sid
    record = raw_record(candidate)
    if head.stat().st_size != record["bytes"] or sha256_file(head) != record["sha256"]:
        raise ValueError("exact-version source head video bytes differ")
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".task681-", dir=out_root) as temporary:
        scratch = Path(temporary)
        head_props = probe(head)
        decode_all(head)
        start = candidate["start_frame"]
        if start < INPUT_FRAMES or (start - INPUT_FRAMES) % STRIDE_FRAMES != 0:
            raise ValueError("candidate violates 6s context / 10s stride")
        if head_props["num_frames"] != candidate["source_frame_count"]:
            raise ValueError("source full-decode frame count differs from exact-version census")
        if head_props["num_frames"] < start + TARGET_FRAMES + 1:
            raise ValueError("source video lacks target or reference frame")
        unit = scratch / sid
        unit.mkdir()
        (unit / "reference").mkdir()
        cut_video(head, start - INPUT_FRAMES, start, unit / "input_video.mp4")
        cut_video(head, start, start + TARGET_FRAMES, unit / "target_video.mp4")
        extract_reference(head, start + REFERENCE_OFFSET, unit / "reference/goal_image.png")
        inp = probe(unit / "input_video.mp4")
        target = probe(unit / "target_video.mp4")
        if inp["num_frames"] != INPUT_FRAMES or target["num_frames"] != TARGET_FRAMES:
            raise ValueError("generated input/target frame count differs")
        if (inp["width"], inp["height"]) != (head_props["width"], head_props["height"]) or (target["width"], target["height"]) != (head_props["width"], head_props["height"]):
            raise ValueError("generated dimensions differ from native source")
        decode_all(unit / "input_video.mp4")
        decode_all(unit / "target_video.mp4")
        reference = unit / "reference/goal_image.png"
        if not reference.is_file() or reference.stat().st_size == 0:
            raise ValueError("reference extraction failed")
        asset = {"path": "reference/goal_image.png", "mime_type": "image/png",
                 "bytes": reference.stat().st_size, "sha256": sha256_file(reference),
                 "properties": {"width": head_props["width"], "height": head_props["height"]}}
        metadata = {
            "schema_version": "1.0", "sample_id": sid,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
            "source": {"dataset": "agibot_world/agibot_world_beta", "split": "unspecified",
                       "sample_id": f"task_{candidate['task_id']}/episode_{candidate['episode_id']}/frame_{start}",
                       "uri": f"s3://__OMNI_TV2V_BUCKET__/{record['key']}?versionId={record['version_id']}"},
            "media": {"input": {"file": "input_video.mp4", **inp},
                      "target": {"file": "target_video.mp4", **target}},
            "reference": {"directory": "reference", "assets": [asset]},
            "pipeline": {"name": TASK_NAME, "version": "0.2.0", "commit": commit},
            "optional": {"source_census_sha256": source_lock()["census"]["sha256"],
                         "source_head_sha256": record["sha256"],
                         "source_head_frames": head_props["num_frames"],
                         "source_census_index": candidate["source_index"],
                         "source_task_id": candidate["task_id"],
                         "source_episode_id": candidate["episode_id"],
                         "input_start_frame": start - INPUT_FRAMES,
                         "target_start_frame": start,
                         "reference_frame": start + REFERENCE_OFFSET,
                         "stride_frames": STRIDE_FRAMES,
                         "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest()},
            "identity": {},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        (unit / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        (unit / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        validate_sample_directory(unit, expected_commit=commit)
        if destination.exists():
            validate_sample_directory(destination, expected_commit=commit)
            if json.loads((destination / "metadata.json").read_text(encoding="utf-8")) != metadata:
                raise ValueError("existing sample Metadata differs")
            for relative_path in ("input_video.mp4", "target_video.mp4", "prompt.txt", "reference/goal_image.png"):
                if sha256_file(unit / relative_path) != sha256_file(destination / relative_path):
                    raise ValueError("existing sample bytes differ")
            return {"sample_id": sid, "status": "verified-existing"}
        atomic_no_replace(unit, destination)
    return {"sample_id": sid, "status": "created"}
