"""Versioned existing-S3 Beta census and deterministic 10-second windows."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

TASK_ID = "Task_681"
TASK_NAME = "agibot_goal_image_conditioned_short_horizon_rollout"
PROMPT = "Continue the robot manipulation so that the scene reaches the target state shown in the reference image.\n"
INPUT_FRAMES = 180
TARGET_FRAMES = 120
REFERENCE_OFFSET = 120
STRIDE_FRAMES = 300
FPS = 30
ROOT = Path(__file__).resolve().parents[1]
CENSUS_LOCK = ROOT / "source_manifests/beta-reuse-raw.json"
SELECTION = ROOT / "source_manifests/gate-b-selection.json"
SOURCE_PREFIX = "raw/taxonomy/Task_321_language_state_conditioned_multiview_robot_video_continuation_data-pipeline/episodes/"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def window_starts(frame_count: int) -> range:
    """Partition complete 6s Input + 4s Target spans without overlap."""
    return range(INPUT_FRAMES, frame_count - TARGET_FRAMES, STRIDE_FRAMES)


def source_lock() -> dict:
    lock = json.loads(CENSUS_LOCK.read_text(encoding="utf-8"))
    if lock["schema"] != "task681-beta-existing-s3-source/1" or lock["status"] != "VERIFIED":
        raise ValueError("existing S3 Beta source lock is not verified")
    if lock["source_video_count"] != 164986 or lock["stride_frames"] != STRIDE_FRAMES:
        raise ValueError("source population or stride differs")
    return lock


def census_rows(census_path: Path):
    lock = source_lock()
    census = lock["census"]
    if census_path.stat().st_size != census["bytes"] or sha256_file(census_path) != census["sha256"]:
        raise ValueError("full S3 source census SHA-256/bytes differ")
    seen = set()
    with census_path.open(encoding="utf-8") as stream:
        for expected_index, line in enumerate(stream):
            row = json.loads(line)
            if row["index"] != expected_index:
                raise ValueError("source census index/order differs")
            task = int(row["task_id"])
            episode = int(row["episode_id"])
            if (task, episode) in seen:
                raise ValueError("source census contains duplicate episode")
            seen.add((task, episode))
            if not re.fullmatch(re.escape(SOURCE_PREFIX) + rf"{task}/{episode}/videos/head_color\.mp4", row["key"]):
                raise ValueError("source census key differs from canonical Beta head path")
            if row["source_fps"] != FPS or row["codec"] != "av1" or not row["eligible_media_contract"]:
                raise ValueError("source census media contract differs")
            yield row
    if len(seen) != lock["source_video_count"]:
        raise ValueError("source census video count differs")


def candidates(census_path: Path):
    ordinal = 0
    for row in census_rows(census_path):
        for start in window_starts(row["source_frame_count"]):
            yield {"candidate_id": ordinal, "source_index": row["index"],
                   "task_id": int(row["task_id"]), "episode_id": int(row["episode_id"]),
                   "start_frame": start, "source_frame_count": row["source_frame_count"],
                   "source_key": row["key"], "source_version_id": row["video_version_id"],
                   "source_sha256": row["video_sha256"], "source_bytes": row["bytes"]}
            ordinal += 1


def sample_id(candidate_id: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate_id:09d}"
