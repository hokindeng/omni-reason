"""Task configuration and pinned runtime checks."""

import hashlib
import importlib.metadata
import json
import pathlib
import platform
import sys

TASK_ROOT = pathlib.Path(__file__).resolve().parents[2]
REPOSITORY = TASK_ROOT.parents[2]
PROJECT = REPOSITORY.parent
TASK_ID = "Task_506"
TASK_NAME = "traffic_event_causal_qa_visualization"
PIPELINE_VERSION = "1.0.0"
PROMPT = "Watch the traffic video and answer the following question: {question} Render the correct answer as text in the fixed banner at the bottom of the video, keeping the banner style constant and everything else in the video unchanged."
FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha256(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config():
    cfg = json.loads(
        (TASK_ROOT / "config/2026-09-08_task-config.proposed.json").read_text()
    )
    if (TASK_ROOT / "prompt.txt").read_text() != PROMPT:
        raise ValueError("task prompt differs from the fixed user contract")
    f = cfg["filters"]
    if (
        set(f["allowed_question_types"]) != set("AFRCI")
        or f["max_questions_per_video"] != 3
        or f["max_answer_words"] != 12
    ):
        raise ValueError("fixed type/K/answer limits changed")
    banner = cfg["banner"]
    fixed = {
        "width": 960,
        "height": 96,
        "font": "DejaVuSans.ttf",
        "font_size": 36,
        "max_lines": 2,
        "line_spacing": 42,
        "encoder_qp": 18,
        "font_sha256": "7da195a74c55bef988d0d48f9508bd5d849425c1770dba5d7bfc6ce9ed848954",
        "encoder_x264_params": "keyint=1:min-keyint=1:scenecut=0:aq-mode=0:mbtree=0:psy=0:no-deblock=1:slice-max-mbs=2040:threads=1",
    }
    if any(banner.get(key) != value for key, value in fixed.items()):
        raise ValueError("banner configuration differs from the deterministic renderer")
    if (
        cfg["source_preprocessing"]["canvas"] != [960, 640]
        or cfg["source_preprocessing"]["content_region"] != [0, 0, 960, 544]
        or cfg["selection"]["per_video_order"] != list("CAIRF")
        or cfg["prompt_template"] != PROMPT
    ):
        raise ValueError("fixed preprocessing, selection or prompt contract changed")
    return cfg


def check_runtime(runtime):
    runtime = pathlib.Path(runtime).resolve()
    if (
        sys.version_info[:2] != (3, 12)
        or platform.machine() != "x86_64"
        or sys.platform != "linux"
    ):
        raise ValueError(
            "formal generation requires the locked Python 3.12 Linux x86_64 runtime"
        )
    for line in (TASK_ROOT / "requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split()[0].split("==")
        if importlib.metadata.version(name) != version:
            raise ValueError("dependency version mismatch: " + name)
    lock = json.loads((TASK_ROOT / "config/2026-09-08_runtime-lock.json").read_text())
    for archive in lock["archives"]:
        for item in archive["files"]:
            if sha256(runtime / item["name"]) != item["sha256"]:
                raise ValueError("runtime artifact checksum mismatch: " + item["name"])
    return {
        name: str(runtime / name) for name in ("ffmpeg", "ffprobe", "DejaVuSans.ttf")
    }
