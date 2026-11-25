"""Frozen task constants and deterministic identity helpers for Task 510."""

from __future__ import annotations

import hashlib
import re


TASK_ID = "Task_510"
TASK_NAME = "foreign_frame_intrusion_repair"
PIPELINE_VERSION = "0.1.0"
FRAME_COUNT = 81
MIN_INTRUSION_FRAMES = 1
MAX_INTRUSION_FRAMES = 3
MAX_OUTPUT_WIDTH = 640
MIN_INTRUSION_LUMA_MAD = 12.0
PROMPT = (
    "The Input is an 81-frame video in which one contiguous interval of 1 to 3 "
    "frames has been replaced by real frames from a different source video. "
    "Restore the original frames at that intrusion while preserving every other "
    "frame unchanged. Return a video with exactly the same resolution, frame rate, "
    "frame count, duration, and timeline as the Input."
)

OPENVID_NAME = re.compile(
    r"^(?P<source_id>.+)_(?P<clip_index>[0-9]+)_(?P<start>[0-9]+)to(?P<end>[0-9]+)\.mp4$"
)
CELEBV_NAME = re.compile(r"^celebv_(?P<source_id>[A-Za-z0-9_-]{11})_.+\.mp4$")


def publisher_source_id(filename: str) -> str:
    """Return the publisher source-video ID embedded in an OpenVid filename."""
    celebv_match = CELEBV_NAME.fullmatch(filename)
    if celebv_match is not None:
        return f"celebv_{celebv_match.group('source_id')}"
    match = OPENVID_NAME.fullmatch(filename)
    if match is None:
        raise ValueError(f"invalid OpenVid filename: {filename}")
    source_id = match.group("source_id")
    if not source_id:
        raise ValueError("OpenVid publisher source ID is empty")
    return source_id


def source_split(source_id: str) -> str:
    """Keep every clip from one publisher source in a stable 80/10/10 split."""
    if not source_id:
        raise ValueError("source_id is required")
    bucket = int.from_bytes(hashlib.sha256(f"task510-split-v1:{source_id}".encode()).digest()[:8], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def stable_int(namespace: str, identity: str, modulus: int) -> int:
    if not namespace or not identity or modulus <= 0:
        raise ValueError("namespace, identity, and positive modulus are required")
    digest = hashlib.sha256(f"task510:{namespace}:{identity}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def deterministic_intrusion(identity: str) -> tuple[int, int]:
    """Return an interior contiguous [start, start + length) interval."""
    length = MIN_INTRUSION_FRAMES + stable_int(
        "intrusion-length-v1", identity, MAX_INTRUSION_FRAMES - MIN_INTRUSION_FRAMES + 1
    )
    start = 1 + stable_int("intrusion-start-v1", identity, FRAME_COUNT - length - 1)
    return start, length
