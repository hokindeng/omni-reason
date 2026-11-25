#!/usr/bin/env python3
"""Generate deterministic Task 338 four-file samples from Project RISE clips."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))
from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata  # noqa: E402

TASK_ID = "Task_338"
TASK_NAME = "industrial_smoke_emission_status_visualization"
PIPELINE_VERSION = "1.1.1"
PROMPT = (
    "Review the entire fixed-view clip and use both appearance and motion over "
    "time to determine whether industrial smoke is present. Industrial smoke "
    "is a plume emitted from an industrial structure that may be white, gray, "
    "blue, or black. It commonly has soft, diffuse, or irregular edges, may "
    "have low, mixed, or changing opacity, persists while drifting, and fades "
    "gradually. Steam alone is not smoke: steam is usually bright white, very "
    "dense or highly opaque near its source, has a comparatively sharp or "
    "well-defined boundary, and dissipates or vanishes rapidly as it moves. "
    "Do not classify a plume as smoke solely because it is large, white, or "
    "visually prominent. Clouds, fog, haze, rain, snow, and cloud shadows are "
    "weather effects, not industrial smoke; a clip whose source is too obscured "
    "by weather to judge is outside this task's usable scope. If any industrial "
    "smoke appears at any time, including smoke mixed with steam, add a persistent "
    "red SMOKE EMISSION panel. If no industrial smoke appears, including when "
    "the clip contains only steam or weather effects, add a persistent green "
    "NO SMOKE panel. Preserve every source frame, camera view, timing, and every "
    "scene pixel outside the approved upper-left status panel.\n"
)
EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def probe(path: Path) -> dict[str, object]:
    raw = json.loads(run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)]))
    videos = [x for x in raw["streams"] if x["codec_type"] == "video"]
    audios = [x for x in raw["streams"] if x["codec_type"] == "audio"]
    if len(videos) != 1 or audios:
        raise ValueError(f"{path}: expected one video stream and no audio")
    v = videos[0]
    num, den = map(int, v["avg_frame_rate"].split("/"))
    return {"width": int(v["width"]), "height": int(v["height"]), "fps": num / den, "num_frames": int(v.get("nb_read_frames") or v["nb_frames"]), "pix_fmt": v["pix_fmt"], "duration": float(raw["format"]["duration"])}


def require_source_media(path: Path) -> dict[str, object]:
    facts = probe(path)
    if (facts["width"], facts["height"], facts["num_frames"]) != (320, 320, 36):
        raise ValueError(f"{path}: expected 320x320 and 36 frames, observed {facts}")
    if abs(float(facts["fps"]) - 12.0) > 1e-6 or abs(float(facts["duration"]) - 3.0) > 0.02:
        raise ValueError(f"{path}: expected 12 fps / 3 seconds, observed {facts}")
    return facts


def font_path() -> Path:
    candidates = [Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
    for item in candidates:
        if item.is_file():
            return item
    raise FileNotFoundError("Arial Bold or DejaVu Sans Bold is required")


def render_hud(label: int, output: Path) -> dict[str, object]:
    text = "SMOKE EMISSION" if label == 1 else "NO SMOKE"
    fill = "#D32F2F" if label == 1 else "#2E7D32"
    image = Image.new("RGB", (308, 58), fill)
    draw = ImageDraw.Draw(image)
    draw.rectangle((1, 1, 306, 56), outline="white", width=2)
    font = ImageFont.truetype(str(font_path()), 27)
    box = draw.textbbox((0, 0), text, font=font, stroke_width=2)
    x = (308 - (box[2] - box[0])) // 2
    y = (58 - (box[3] - box[1])) // 2 - box[1]
    draw.text((x, y), text, font=font, fill="white", stroke_width=2, stroke_fill=(0, 0, 0))
    image.save(output, format="PNG", optimize=False)
    return {"x": 6, "y": 6, "width": 308, "height": 58, "text": text, "fill": fill}


def render_target(source: Path, label: int, target: Path, scratch: Path) -> dict[str, object]:
    hud_path = scratch / f"hud-{label}.png"
    hud = render_hud(label, hud_path)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-loop", "1", "-framerate", "12", "-i", str(hud_path),
        "-filter_complex", "[0:v][1:v]overlay=x=6:y=6:shortest=1:format=auto,format=yuv420p[v]",
        "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "medium", "-qp", "0",
        "-pix_fmt", "yuv420p", "-threads", "1", "-g", "36", "-keyint_min", "36",
        "-sc_threshold", "0", "-movflags", "+faststart", "-map_metadata", "-1", str(target),
    ])
    require_source_media(target)
    return hud


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require_source_media(path)
        return
    request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task338/1.0"})
    error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                if response.status != 200:
                    raise ValueError(f"unexpected HTTP status {response.status}: {url}")
                shutil.copyfileobj(response, temp)
                temp_path = Path(temp.name)
            break
        except Exception as exc:
            error = exc
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"unreachable download failure: {url}") from error
    try:
        require_source_media(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def source_split(row: dict[str, object]) -> str:
    """Return the frozen source partition for Validation or Full generation."""
    value = str(row.get("split", "gate-b-risk"))
    if value not in {"gate-b-risk", "train", "validation", "test"}:
        raise ValueError(f"unsupported source split: {value}")
    return value


def validate_existing(directory: Path, expected_commit: str) -> None:
    if {x.name for x in directory.iterdir()} != EXPECTED_FILES:
        raise ValueError(f"partial or extra files in existing sample: {directory}")
    metadata = json.loads((directory / "metadata.json").read_text())
    validate_metadata(metadata, sample_id=directory.name, expected_commit=expected_commit, require_1_2=True)
    if (directory / "prompt.txt").read_text() != PROMPT:
        raise ValueError(f"prompt mismatch: {directory}")
    require_source_media(directory / "input_video.mp4")
    require_source_media(directory / "target_video.mp4")
    optional = metadata["optional"]
    for role in ("input", "target"):
        if sha256(directory / f"{role}_video.mp4") != optional[f"{role}_sha256"]:
            raise ValueError(f"{role} hash mismatch: {directory}")


def generate_one(row: dict[str, object], output_root: Path, cache_root: Path, source_s3_prefix: str, commit: str) -> str:
    sid = sample_id(int(row["ordinal"]))
    destination = output_root / sid
    if destination.exists():
        validate_existing(destination, commit)
        return "skipped"
    source_name = Path(str(row["source_url"])).name
    source = cache_root / source_name
    download(str(row["source_url"]), source)
    source_facts = require_source_media(source)
    staging = output_root / f".{sid}.partial"
    if staging.exists():
        raise ValueError(f"partial staging directory exists: {staging}")
    staging.mkdir(parents=True)
    try:
        shutil.copyfile(source, staging / "input_video.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            hud = render_target(source, int(row["label"]), staging / "target_video.mp4", Path(tmp))
        (staging / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sid,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": "Project RISE 2020", "split": source_split(row), "sample_id": str(row["upstream_id"]), "uri": source_s3_prefix.rstrip("/") + "/" + source_name},
            "media": {
                "input": {"file": "input_video.mp4", "width": 320, "height": 320, "fps": 12.0, "num_frames": 36},
                "target": {"file": "target_video.mp4", "width": 320, "height": 320, "fps": 12.0, "num_frames": 36},
            },
            "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": {
                "upstream_repository_commit": "47f85fc50f9ccd3cbd44a0d3f9462c0984760b89",
                "official_url": row["source_url"], "camera_id": row["camera_id"], "view_id": row["view_id"], "date": row["date"], "start_time": row["start_time"],
                "label_state": row["label_state"], "label_state_admin": row["label_state_admin"], "clip_label": row["label"],
                "label_scope": "clip-level only; no frame onset, bounding box, or segmentation mask",
                "hud": hud, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                "input_sha256": sha256(staging / "input_video.mp4"), "target_sha256": sha256(staging / "target_video.mp4"),
                "source_media": source_facts,
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sid, expected_commit=commit, require_1_2=True)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if {x.name for x in staging.iterdir()} != EXPECTED_FILES:
            raise ValueError("four-file contract failure")
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return "generated"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--source-s3-prefix", required=True)
    parser.add_argument("--selection", type=Path, default=TASK_ROOT / "gate_b_selection.json")
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    args = parser.parse_args()
    commit = resolve_clean_commit(args.repository_root)
    selection = json.loads(args.selection.read_text())
    rows = sorted(selection["samples"], key=lambda x: int(x["ordinal"]))
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)
    counts = {"generated": 0, "skipped": 0}
    for row in rows:
        counts[generate_one(row, args.output_root, args.cache_root, args.source_s3_prefix, commit)] += 1
    print(json.dumps({"status": "PASS", "commit": commit, "sample_count": len(rows), **counts}, sort_keys=True))


if __name__ == "__main__":
    main()
