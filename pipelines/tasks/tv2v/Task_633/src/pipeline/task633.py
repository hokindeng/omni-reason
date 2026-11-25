"""Deterministic, no-overwrite VideoCUA mouse-event visualization.

The source ZIP is read only. The target never contains typed text. This module
does not publish to S3; formal publication must be separately version-bound.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASK_ID = "Task_633"
TASK_NAME = "desktop_gui_action_event_visualization"
PIPELINE_VERSION = "0.1.0"
CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
PROMPT = (
    "Overlay each visible mouse click and drag destination at its time and screen position. "
    "Use a cyan square for a single click, nested cyan squares for a double click, "
    "and a magenta square for a drag destination. Keep the original video timing "
    "and scene unchanged elsewhere; do not show typed content.\n"
)
OUTPUT_WIDTH, OUTPUT_HEIGHT = 1280, 720
EVENT_SECONDS = 0.75
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def run(*args: str) -> str:
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"command failed ({result.returncode}): {' '.join(args[:3])}: {result.stderr[-1500:]}")
    return result.stdout


def probe_video(path: Path) -> dict[str, Any]:
    payload = json.loads(run("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)))
    streams = payload["streams"]
    video = [s for s in streams if s.get("codec_type") == "video"]
    if len(video) != 1:
        raise ValueError("expected exactly one video stream")
    v = video[0]
    from fractions import Fraction

    fps = float(Fraction(v.get("avg_frame_rate") or v["r_frame_rate"]))
    frames = int(v.get("nb_read_frames") or v.get("nb_frames"))
    duration = float(v.get("duration") or payload["format"]["duration"])
    if not all(math.isfinite(x) and x > 0 for x in (fps, frames, duration)):
        raise ValueError("invalid video timing")
    return {
        "width": int(v["width"]), "height": int(v["height"]),
        "fps": fps, "num_frames": frames, "duration": duration,
        "codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "audio_streams": sum(s.get("codec_type") == "audio" for s in streams),
        "data_streams": sum(s.get("codec_type") == "data" for s in streams),
    }


@dataclass(frozen=True)
class Event:
    kind: str
    time: float
    x: int
    y: int
    clicks: int = 1

    def public(self) -> dict[str, Any]:
        return {"kind": self.kind, "time_seconds": self.time, "x": self.x, "y": self.y, "clicks": self.clicks}


def source_ids(archive: zipfile.ZipFile) -> list[int]:
    members = set(archive.namelist())
    ids = sorted({int(m.group(1)) for name in members if (m := re.fullmatch(r"([0-9]+)/action_log\.json", name))})
    return [i for i in ids if {f"{i}/action_log.json", f"{i}/video/video.mp4", f"{i}/video/video_metadata.json"} <= members]


def parse_case(archive: zipfile.ZipFile, task_id: int) -> tuple[dict[str, Any], list[Event]]:
    stem = str(task_id)
    log = json.loads(archive.read(f"{stem}/action_log.json"))
    video = json.loads(archive.read(f"{stem}/video/video_metadata.json"))
    if int(log.get("task_id", -1)) != task_id or not isinstance(log.get("action_log"), list):
        raise ValueError("invalid action-log identity")
    width, height = int(video["width"]), int(video["height"])
    fps, duration, frames = float(video["fps"]), float(video["duration_seconds"]), int(video["total_frames"])
    if not video.get("can_be_played") or not (width > 0 and height > 0 and fps in (30.0, 60.0) and 5 <= duration <= 120 and frames > 0):
        raise ValueError("video properties outside frozen admissible range")
    if abs(frames / fps - duration) > 0.1:
        raise ValueError("source metadata timing is inconsistent")
    if any(action.get("action_type") == "TYPING" for action in log["action_log"]):
        raise ValueError("typed-content source excluded")
    events: list[Event] = []
    for action in log["action_log"]:
        kind = action.get("action_type")
        if kind not in ("CLICK", "DRAG_TO"):
            continue
        params = action.get("action_params") or {}
        try:
            timestamp = float(action["timestamp"])
            x, y = int(params["x"]), int(params["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("event has no valid time/coordinates") from exc
        if not (math.isfinite(timestamp) and 0 <= timestamp < duration and 0 <= x < width and 0 <= y < height):
            raise ValueError("event time/coordinates outside source video")
        clicks = int(params.get("numClicks", 1)) if kind == "CLICK" else 1
        if clicks not in (1, 2):
            raise ValueError("unsupported click multiplicity")
        events.append(Event(kind, timestamp, x, y, clicks))
    if not events or len(events) > 100:
        raise ValueError("no supported event or excessive event count")
    if [event.time for event in events] != sorted(event.time for event in events):
        raise ValueError("event log is not in temporal order")
    return video, events


def _filter_prefix() -> str:
    return "scale=1280:720:force_original_aspect_ratio=decrease:flags=lanczos,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p"


def _scaled_xy(event: Event, width: int, height: int) -> tuple[int, int]:
    scale = min(OUTPUT_WIDTH / width, OUTPUT_HEIGHT / height)
    scaled_width, scaled_height = round(width * scale), round(height * scale)
    return round((OUTPUT_WIDTH - scaled_width) / 2 + event.x * scale), round((OUTPUT_HEIGHT - scaled_height) / 2 + event.y * scale)


def target_filter(events: list[Event], width: int, height: int) -> str:
    filters = [_filter_prefix()]
    for event in events:
        x, y = _scaled_xy(event, width, height)
        color = "0xff39d8@0.96" if event.kind == "DRAG_TO" else "0x00efff@0.96"
        enable = f"between(t\\,{event.time:.6f}\\,{event.time + EVENT_SECONDS:.6f})"
        for half_size in ((23, 12) if event.kind == "CLICK" and event.clicks == 2 else (23,)):
            left, top = max(0, x - half_size), max(0, y - half_size)
            size_x, size_y = min(OUTPUT_WIDTH - left, half_size * 2), min(OUTPUT_HEIGHT - top, half_size * 2)
            filters.append(f"drawbox=x={left}:y={top}:w={size_x}:h={size_y}:color={color}:t=4:enable='{enable}'")
    return ",".join(filters)


def encode(source: Path, destination: Path, filtergraph: str) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    run("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1", "-vf", filtergraph,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-threads", "1",
        "-fflags", "+bitexact", "-flags:v", "+bitexact",
        "-movflags", "+faststart", str(destination))


def _media(probe: dict[str, Any], role: str) -> dict[str, Any]:
    return {"file": f"{role}_video.mp4", "width": probe["width"], "height": probe["height"],
            "fps": probe["fps"], "num_frames": probe["num_frames"]}


def generate(archive_path: Path, task_id: int, output_root: Path, *, app: str,
             commit: str, source_uri: str, source_version_id: str, expected_sha256: str) -> dict[str, Any]:
    if not FULL_SHA.fullmatch(commit) or not SHA256.fullmatch(expected_sha256):
        raise ValueError("a full commit and source SHA-256 are required")
    if not source_uri.startswith("s3://") or not source_version_id:
        raise ValueError("formal source URI and VersionId are required")
    if sha256_file(archive_path) != expected_sha256:
        raise ValueError("source ZIP SHA-256 differs from immutable inventory")
    app_slug = re.sub(r"[^a-z0-9]+", "-", app.lower()).strip("-")
    sample_id = f"{TASK_ID}_{TASK_NAME}_{app_slug}_{task_id}"
    output_root.mkdir(parents=True, exist_ok=True)
    sample_root = output_root / sample_id
    if sample_root.exists():
        if not sample_root.is_dir() or {p.name for p in sample_root.iterdir()} != CANONICAL_FILES:
            raise ValueError("existing sample is incomplete; refusing to overwrite")
        metadata = json.loads((sample_root / "metadata.json").read_text())
        if (metadata["pipeline"]["commit"] != commit
                or metadata["source"]["uri"] != source_uri
                or metadata["source"]["sample_id"] != str(task_id)
                or metadata["optional"]["source_version_id"] != source_version_id
                or metadata["optional"]["source_sha256"] != expected_sha256
                or (sample_root / "prompt.txt").read_text() != PROMPT):
            raise ValueError("existing sample identity differs")
        for role in ("input", "target"):
            actual = probe_video(sample_root / f"{role}_video.mp4")
            declared = metadata["media"][role]
            if any(actual[k] != declared[k] for k in ("width", "height", "fps", "num_frames")):
                raise ValueError("existing sample media differs from metadata")
        return {"status": "verified-existing", "sample_id": sample_id}
    with zipfile.ZipFile(archive_path) as archive:
        if task_id not in source_ids(archive):
            raise ValueError("source task lacks the canonical three-file pairing")
        video_meta, events = parse_case(archive, task_id)
        source_member = archive.getinfo(f"{task_id}/video/video.mp4")
        if source_member.file_size > 2_000_000_000:
            raise ValueError("source video exceeds safety bound")
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-", dir=output_root) as temp:
            temp_path = Path(temp)
            source_path = temp_path / "source.mp4"
            with archive.open(source_member) as source, source_path.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            actual_source = probe_video(source_path)
            for field, expected in (("width", video_meta["width"]), ("height", video_meta["height"]),
                                    ("num_frames", video_meta["total_frames"])):
                if actual_source[field] != expected:
                    raise ValueError(f"source video {field} differs from metadata")
            if abs(actual_source["fps"] - float(video_meta["fps"])) > 0.01:
                raise ValueError("source FPS differs from metadata")
            output = temp_path / sample_id
            output.mkdir()
            input_path, target_path = output / "input_video.mp4", output / "target_video.mp4"
            encode(source_path, input_path, _filter_prefix())
            encode(source_path, target_path, target_filter(events, actual_source["width"], actual_source["height"]))
            input_probe, target_probe = probe_video(input_path), probe_video(target_path)
            for p in (input_probe, target_probe):
                if (p["width"], p["height"], p["num_frames"]) != (OUTPUT_WIDTH, OUTPUT_HEIGHT, actual_source["num_frames"]):
                    raise ValueError("encoded media geometry/frame count changed")
                if abs(p["fps"] - actual_source["fps"]) > 0.01 or p["codec"] != "h264" or p["pix_fmt"] != "yuv420p" or p["audio_streams"] or p["data_streams"]:
                    raise ValueError("encoded media timing/codec is not canonical")
            (output / "prompt.txt").write_bytes(PROMPT.encode())
            metadata: dict[str, Any] = {
                "schema_version": "1.2", "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {"dataset": "ServiceNow/VideoCUA", "split": "train", "sample_id": str(task_id), "uri": source_uri},
                "media": {"input": _media(input_probe, "input"), "target": _media(target_probe, "target")},
                "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
                "optional": {"application": app, "source_version_id": source_version_id,
                             "source_sha256": expected_sha256, "event_marker_seconds": EVENT_SECONDS,
                             "events": [event.public() for event in events]},
            }
            metadata["identity"] = {"sample_fingerprint": canonical_sha256({
                "task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]})}
            (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
            if sample_root.exists():
                raise FileExistsError(sample_root)
            os.rename(output, sample_root)
    return {"status": "created", "sample_id": sample_id, "events": len(events),
            "input_sha256": sha256_file(sample_root / "input_video.mp4"),
            "target_sha256": sha256_file(sample_root / "target_video.mp4")}
