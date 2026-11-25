"""Deterministic same-time SHOT pose/track overlay generation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from core.base import clean_commit, fingerprint, sha256, validate_metadata
from .config import (
    COCO_EDGES,
    COLORS,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_COUNT,
    SOURCE_DATASET,
    SOURCE_INVENTORY_DIGEST,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)

ROOT = Path(__file__).resolve().parents[2]
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
HF = "https://huggingface.co/datasets/muyu111/basketball/resolve"


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True)


def inspect_video(path):
    result = json.loads(run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-of", "json", str(path),
    ]).stdout)["streams"][0]
    numerator, denominator = map(int, result["r_frame_rate"].split("/"))
    return {
        "width": int(result["width"]),
        "height": int(result["height"]),
        "fps": numerator / denominator,
        "num_frames": int(result["nb_frames"]),
    }


def load_inventory(path):
    value = json.loads(Path(path).read_text())
    if value.get("revision") != SOURCE_REVISION or value.get("eligible_sample_count") != SOURCE_COUNT:
        raise ValueError("source inventory revision/count drift")
    candidates = value.get("eligible_samples")
    encoded = json.dumps(candidates, ensure_ascii=False, separators=(",", ":")).encode()
    if not isinstance(candidates, list) or hashlib.sha256(encoded).hexdigest() != SOURCE_INVENTORY_DIGEST:
        raise ValueError("source inventory digest drift")
    if candidates != sorted(candidates) or len(candidates) != len(set(candidates)):
        raise ValueError("source inventory must be sorted and unique")
    return ordered_candidates(candidates)


def ordered_candidates(candidates):
    """Risk-spread groups first, then round-robin within each view/tactic group."""
    groups = defaultdict(list)
    for path in candidates:
        view, tactic, _ = path.split("/", 2)
        groups[(view, tactic)].append(path)
    keys = sorted(groups, key=lambda key: hashlib.sha256((TASK_ID + "/" + "/".join(key)).encode()).hexdigest())
    ordered = []
    index = 0
    while len(ordered) < len(candidates):
        for key in keys:
            if index < len(groups[key]):
                ordered.append(groups[key][index])
        index += 1
    return ordered


def source_paths(source_id):
    stem = source_id.rsplit("/", 1)[-1]
    return {
        "video": f"{source_id}/{stem}.mp4",
        "pose": f"{source_id}/{stem}-pose.json",
        "track": f"{source_id}/{stem}-track_with_gt.txt",
    }


def fetch(relative_path, cache):
    destination = cache / relative_path
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF}/{SOURCE_REVISION}/{urllib.parse.quote(relative_path, safe='/')}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Task_743/0.1.0"}), timeout=120) as response:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            shutil.copyfileobj(response, stream)
    try:
        if temporary.stat().st_size <= 0:
            raise ValueError("empty source download")
        os.link(temporary, destination)
    except FileExistsError:
        if destination.stat().st_size <= 0:
            raise
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def read_tracks(path):
    result = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            frame, player = int(row[0]), int(row[1])
            left, top, width, height = map(float, row[2:6])
            result[frame - 1].append((player, left, top, left + width, top + height))
    return result


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1.0)


def pose_box(instance):
    box = instance.get("bbox", [[0, 0, 0, 0]])[0]
    return tuple(map(float, box))


def draw_frame(source, destination, frame_pose, tracks):
    image = Image.open(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    assigned = set()
    for instance in frame_pose.get("instances", []):
        points = instance.get("keypoints", [])
        scores = instance.get("keypoint_scores", [])
        if len(points) != 17 or len(scores) != 17:
            continue
        best = None
        for track in tracks:
            if track[0] in assigned:
                continue
            score = box_iou(pose_box(instance), track[1:])
            if best is None or score > best[0]:
                best = (score, track)
        player = best[1][0] if best and best[0] > 0.05 else 0
        if player:
            assigned.add(player)
        color = COLORS[player % len(COLORS)] if player else (255, 255, 255)
        for first, second in COCO_EDGES:
            if scores[first] >= 0.35 and scores[second] >= 0.35:
                draw.line([tuple(points[first]), tuple(points[second])], fill=color, width=4)
        for point, confidence in zip(points, scores):
            if confidence >= 0.35:
                x, y = point
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=(0, 0, 0), width=1)
    for player, left, top, right, bottom in tracks:
        color = COLORS[player % len(COLORS)]
        draw.rectangle((left, top, right, bottom), outline=color, width=4)
        draw.rectangle((left, max(0, top - 23), left + 58, top), fill=(0, 0, 0))
        draw.text((left + 4, max(0, top - 21)), f"ID {player}", font=font, fill=color)
    draw.rectangle((8, 8, 348, 36), fill=(0, 0, 0))
    draw.text((14, 12), "SHOT pose (>=0.35) + identity track", font=font, fill=(255, 255, 255))
    image.save(destination, compress_level=1)


def encode_frames(directory, output, fps, frames):
    run(["ffmpeg", "-v", "error", "-framerate", f"{fps:.8f}", "-start_number", "1",
         "-i", str(directory / "%06d.png"), "-frames:v", str(frames), "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-y", str(output)])


def render(video, pose_path, track_path, destination):
    pose = json.loads(Path(pose_path).read_text())
    frames_pose = pose.get("instance_info", [])
    tracks = read_tracks(track_path)
    with tempfile.TemporaryDirectory(prefix="task743-render-") as temp:
        temp = Path(temp)
        decoded, overlay = temp / "decoded", temp / "overlay"
        decoded.mkdir(); overlay.mkdir()
        run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-fps_mode", "passthrough", str(decoded / "%06d.png")])
        decoded_frames = sorted(decoded.glob("*.png"))
        track_frames = max(tracks, default=-1) + 1
        usable = min(len(decoded_frames), len(frames_pose), track_frames)
        if usable < 10:
            raise ValueError("fewer than ten aligned source frames")
        source_media = inspect_video(video)
        fps = source_media["fps"]
        for index in range(usable):
            draw_frame(decoded_frames[index], overlay / f"{index + 1:06d}.png", frames_pose[index], tracks[index])
        encode_frames(decoded, destination / "input_video.mp4", fps, usable)
        encode_frames(overlay, destination / "target_video.mp4", fps, usable)
    input_media, target_media = inspect_video(destination / "input_video.mp4"), inspect_video(destination / "target_video.mp4")
    if input_media != target_media or input_media["num_frames"] != usable:
        raise ValueError("frame-aligned output invariant failed")
    return input_media, {
        "source_decoded_frames": len(decoded_frames),
        "source_pose_frames": len(frames_pose),
        "source_track_frames": track_frames,
        "aligned_prefix_frames": usable,
        "trimmed_tail_frames": {"video": len(decoded_frames) - usable, "pose": len(frames_pose) - usable, "track": track_frames - usable},
    }


def build_metadata(source_id, paths, sample_id, commit, media, alignment):
    source_root = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/{source_id}"
    value = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": SOURCE_DATASET, "split": source_id.split("/", 1)[0], "sample_id": source_id, "uri": source_root + "/" + Path(paths["video"]).name},
        "media": {role: {"file": f"{role}_video.mp4", **media} for role in ("input", "target")},
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "source_revision": SOURCE_REVISION,
            "source_inventory_digest": SOURCE_INVENTORY_DIGEST,
            "source_pose_uri": source_root + "/" + Path(paths["pose"]).name,
            "source_track_uri": source_root + "/" + Path(paths["track"]).name,
            "annotations": {"pose_type": "publisher-released COCO-17 estimates", "track_type": "publisher identity-aligned MOT rows", "pose_confidence_threshold": 0.35},
            "alignment": alignment,
        },
        "identity": {},
    }
    value["identity"]["sample_fingerprint"] = fingerprint(value)
    validate_metadata(value, sample_id, commit)
    return value


def validate_sample(path, commit):
    if {item.name for item in path.iterdir()} != FILES or any((path / name).stat().st_size <= 0 for name in FILES):
        raise ValueError("sample does not contain exactly four non-empty files")
    metadata = json.loads((path / "metadata.json").read_text())
    validate_metadata(metadata, path.name, commit)
    if (path / "prompt.txt").read_text() != PROMPT + "\n":
        raise ValueError("prompt drift")
    if {"file": "input_video.mp4", **inspect_video(path / "input_video.mp4")} != metadata["media"]["input"]:
        raise ValueError("input metadata drift")
    if {"file": "target_video.mp4", **inspect_video(path / "target_video.mp4")} != metadata["media"]["target"]:
        raise ValueError("target metadata drift")
    if sha256(path / "input_video.mp4") == sha256(path / "target_video.mp4"):
        raise ValueError("target unexpectedly equals input")
    return metadata


def generate(args):
    repository = Path(run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"]).stdout.strip())
    commit = clean_commit(repository)
    candidates = load_inventory(args.source_inventory)
    if args.num_samples is not None:
        if args.num_samples < 1 or args.num_samples > len(candidates):
            raise ValueError("num-samples must be inside the complete candidate count")
        candidates = candidates[:args.num_samples]
    output = args.output.resolve()
    if repository.resolve() in output.parents:
        raise ValueError("formal output must be outside the repository")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for ordinal, source_id in enumerate(candidates, 1):
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:06d}"
        paths = source_paths(source_id)
        source = {role: fetch(relative, args.source_cache.resolve()) for role, relative in paths.items()}
        destination = output / sample_id
        if destination.exists():
            validate_sample(destination, commit)
            status = "skipped-valid"
        else:
            staging = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output.parent))
            try:
                media, alignment = render(source["video"], source["pose"], source["track"], staging)
                (staging / "prompt.txt").write_text(PROMPT + "\n")
                metadata = build_metadata(source_id, paths, sample_id, commit, media, alignment)
                (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
                checked = output.parent / (staging.name + "-checked")
                checked.mkdir(); staged = checked / sample_id; staging.rename(staged)
                validate_sample(staged, commit)
                if destination.exists():
                    raise FileExistsError(destination)
                staged.rename(destination); checked.rmdir()
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            status = "generated"
        reports.append({
            "sample_id": sample_id,
            "source_id": source_id,
            "status": status,
            "files": {name: {"bytes": (destination / name).stat().st_size, "sha256": sha256(destination / name)} for name in sorted(FILES)},
        })
    return {"schema_version": "task743-generation-report/1", "commit": commit, "candidate_count": SOURCE_COUNT, "selected_count": len(candidates), "samples": reports}
