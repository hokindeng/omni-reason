"""Deterministic AVA-Kinetics action-continuation renderer for Task 649."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_ID = "649"
TASK_NAME = "ava_kinetics_action_continuation"
TASK_PREFIX = f"Task_{TASK_ID}_{TASK_NAME}"
FPS = 16
WIDTH = 640
INPUT_SECONDS = 8
TARGET_SECONDS = 3
PIPELINE_VERSION = "3.7.0"
KINETICS_ANNOTATION_FILE = "kinetics700_train.csv"
KINETICS_ANNOTATION_SHA256 = "45b4b9afcb6a184c6f9de7ad3dfdc0526327dbd516122bc177b30d7ae4fd49f1"
KINETICS_ANNOTATION_URI = "https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv"
EXPECTED = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
ACTION_NAMES = {
    3: "crouch/kneel", 11: "sit", 12: "stand", 14: "walk",
    17: "carry/hold (an object)", 37: "listen (e.g. to music)",
    51: "sail boat", 54: "smoke", 57: "text on/look at a cellphone",
    79: "talk to (e.g. self, a person, a group)", 80: "watch (a person)",
    16: "brush teeth", 41: "play musical instrument",
    77: "sing to (e.g. self, a person, a group)",
}
KINETICS_ACTIONS = {
    "smoking hookah": "smoking a hookah",
    "dyeing hair": "applying hair dye",
    "parasailing": "parasailing",
    "falling off chair": "falling off a chair",
    "tying knot (not on a tie)": "tying a knot",
    "brushing teeth": "brushing their teeth",
    "playing guitar": "playing a guitar",
    "walking the dog": "walking a dog",
}


def run(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"command failed: {' '.join(args)}\n{result.stderr[-2000:]}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
         "-of", "json", str(path)], capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    stream = json.loads(result.stdout)["streams"][0]
    n, d = map(int, stream["r_frame_rate"].split("/"))
    return {"codec": stream["codec_name"], "pix_fmt": stream["pix_fmt"],
            "width": int(stream["width"]), "height": int(stream["height"]),
            "fps": n / d, "num_frames": int(stream["nb_read_frames"])}


def encode(source: Path, start: float, duration: float, output: Path) -> dict:
    frames = round(duration * FPS)
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.6f}", "-i", str(source),
         "-t", f"{duration:.6f}", "-vf", f"fps={FPS},scale={WIDTH}:-2:flags=lanczos",
         "-frames:v", str(frames), "-an", "-r", str(FPS), "-fps_mode", "cfr",
         "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
         "-preset", "medium", "-crf", "18", "-movflags", "+faststart", str(output)])
    info = probe(output)
    if (info["codec"], info["pix_fmt"], info["fps"], info["num_frames"]) != ("h264", "yuv420p", float(FPS), frames):
        raise RuntimeError(f"media contract mismatch: {info}; expected {frames} frames")
    return info


def fingerprint(value: dict) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def load_kinetics_annotations(path: Path) -> dict[str, dict]:
    if sha256(path) != KINETICS_ANNOTATION_SHA256:
        raise ValueError(f"{path}: official Kinetics train.csv SHA-256 mismatch")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"label", "youtube_id", "time_start", "time_end", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Kinetics annotations must use the official train.csv header")
    return {row["youtube_id"]: row for row in rows}


def load_manifest(path: Path, kinetics_annotations: dict[str, dict]) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = set()
    seen_videos = set()
    seen_windows = set()
    for row in rows:
        uid = row.get("clip_uid")
        if not uid or uid in seen:
            raise ValueError(f"missing or duplicate clip_uid: {uid!r}")
        seen.add(uid)
        window_key = (
            row.get("video_id"),
            row.get("source_sha256"),
            round(float(row.get("target_start_seconds", -1)), 6),
            round(float(row.get("target_duration_seconds", -1)), 6),
        )
        if None in window_key[:2] or window_key in seen_windows:
            raise ValueError(
                f"{uid}: duplicate or incomplete AVA source target window; "
                "each formal sample must use a distinct video/time window"
            )
        seen_windows.add(window_key)
        if row["video_id"] in seen_videos:
            raise ValueError(f"{uid}: each formal sample must use a distinct source video")
        seen_videos.add(row["video_id"])
        if row.get("input_start_seconds", 0) < 0 or row.get("target_duration_seconds") != TARGET_SECONDS:
            raise ValueError(f"{uid}: invalid source windows")
        action_ids = row.get("prompt_action_ids", [row.get("action_id")])
        if row.get("action_id") not in ACTION_NAMES or not action_ids:
            raise ValueError(f"{uid}: action id is not in the task label map")
        if any(action_id not in ACTION_NAMES for action_id in action_ids):
            raise ValueError(f"{uid}: prompt action id is not in the task label map")
        if action_ids != sorted(set(action_ids)):
            raise ValueError(f"{uid}: prompt action ids must be unique and sorted")
        if row.get("action_id") not in action_ids:
            raise ValueError(f"{uid}: primary action id is absent from prompt_action_ids")
        kinetics = kinetics_annotations.get(row.get("video_id"))
        if not kinetics:
            raise ValueError(f"{uid}: source video is absent from official Kinetics train.csv")
        if (row.get("kinetics_label") != kinetics["label"]
                or row.get("kinetics_split") != kinetics["split"]
                or abs(float(row.get("kinetics_start_seconds", -1)) - float(kinetics["time_start"])) > 1e-6
                or abs(float(row.get("kinetics_end_seconds", -1)) - float(kinetics["time_end"])) > 1e-6):
            raise ValueError(f"{uid}: Kinetics class or interval differs from official train.csv")
        if row.get("kinetics_label") not in KINETICS_ACTIONS:
            raise ValueError(f"{uid}: Kinetics class lacks an explicit target-action phrase")
        target_start = float(row["target_start_seconds"])
        target_end = target_start + float(row["target_duration_seconds"])
        kinetics_start = float(kinetics["time_start"])
        kinetics_end = float(kinetics["time_end"])
        if target_start < kinetics_start or target_end > kinetics_end:
            raise ValueError(f"{uid}: Target must stay inside the official Kinetics clip interval")
        if not (row["input_start_seconds"] <= row["annotation_timestamp_seconds"] <= target_end):
            raise ValueError(f"{uid}: AVA person annotation must fall within Input or Target")
        expected_input_start = max(0.0, target_start - INPUT_SECONDS)
        expected_input_duration = target_start - expected_input_start
        if (abs(row["input_start_seconds"] - expected_input_start) > 1e-6
                or abs(row["input_duration_seconds"] - expected_input_duration) > 1e-6):
            raise ValueError(f"{uid}: Input must be the available prefix of the eight seconds immediately before Target")
        if abs(row["input_start_seconds"] + row["input_duration_seconds"] - target_start) > 1e-6:
            raise ValueError(f"{uid}: Input and Target windows are not contiguous")
    return rows


def build_prompt(row: dict) -> str:
    action = KINETICS_ACTIONS.get(row.get("kinetics_label"))
    if not action:
        raise ValueError(f"unsupported Kinetics class: {row.get('kinetics_label')!r}")
    return (f"Continue the Input scene for the next {TARGET_SECONDS} seconds. "
            f"In the Target, show the same person {action}. "
            "Keep the person's identity and the surrounding scene continuous with the Input.")


def render(row: dict, index: int, raw_root: Path, output: Path, commit: str) -> str:
    sample_id = f"{TASK_PREFIX}_{index:09d}"
    destination = output / sample_id
    if destination.exists():
        if destination.is_dir() and {p.name for p in destination.iterdir()} == EXPECTED:
            existing = json.loads((destination / "metadata.json").read_text())
            if existing.get("source", {}).get("sample_id") == row["clip_uid"] and existing.get("pipeline", {}).get("commit") == commit:
                return sample_id
        raise FileExistsError(f"refusing to overwrite {destination}")
    source = raw_root / row["source_file"]
    if not source.is_file():
        raise FileNotFoundError(source)
    source_digest = sha256(source)
    if source_digest != row["source_sha256"]:
        raise RuntimeError(f"{row['clip_uid']}: source SHA-256 mismatch")
    input_start = float(row["input_start_seconds"])
    input_duration = float(row["input_duration_seconds"])
    target_start = float(row["target_start_seconds"])
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        input_info = encode(source, input_start, input_duration, staging / "input_video.mp4")
        target_info = encode(source, target_start, TARGET_SECONDS, staging / "target_video.mp4")
        action = ACTION_NAMES[row["action_id"]]
        kinetics_action = KINETICS_ACTIONS[row["kinetics_label"]]
        prompt = build_prompt(row)
        task = {"id": f"Task_{TASK_ID}", "name": TASK_NAME, "modality": "v2v"}
        source_meta = {"dataset": "AVA-Kinetics v1.0 + Kinetics-700 (2020)", "split": row["split"], "sample_id": row["clip_uid"],
                       "uri": row["source_uri"]}
        optional = {"source_video_id": row["video_id"], "annotation_file": row["annotation_file"],
                    "annotation_timestamp_seconds": row["annotation_timestamp_seconds"],
                    "action_id": row["action_id"], "action_name": action,
                    "prompt_action_ids": row.get("prompt_action_ids", [row["action_id"]]),
                    "prompt_action_names": [ACTION_NAMES[action_id] for action_id in row.get("prompt_action_ids", [row["action_id"]])],
                    "kinetics_label": row["kinetics_label"], "kinetics_split": row["kinetics_split"],
                    "kinetics_annotation_file": KINETICS_ANNOTATION_FILE,
                    "kinetics_annotation_uri": KINETICS_ANNOTATION_URI,
                    "kinetics_annotation_sha256": KINETICS_ANNOTATION_SHA256,
                    "kinetics_start_seconds": row["kinetics_start_seconds"],
                    "kinetics_end_seconds": row["kinetics_end_seconds"], "target_action": kinetics_action,
                    "person_box": row["person_box"], "source_sha256": source_digest,
                    "input_start_seconds": input_start, "input_duration_seconds": input_duration,
                    "target_start_seconds": target_start, "target_duration_seconds": TARGET_SECONDS}
        logical = {"task": task, "source": source_meta, "optional": optional}
        metadata = {"schema_version": "1.2", "sample_id": sample_id, "task": task,
                    "source": source_meta,
                    "media": {"input": {"file": "input_video.mp4", **{k: input_info[k] for k in ("width", "height", "fps", "num_frames")} },
                              "target": {"file": "target_video.mp4", **{k: target_info[k] for k in ("width", "height", "fps", "num_frames")} }},
                    "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    "optional": optional, "identity": {"sample_fingerprint": fingerprint(logical)}}
        (staging / "prompt.txt").write_text(prompt + "\n")
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        staging.replace(destination)
    return sample_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--kinetics-annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        parser.error("--pipeline-commit must be a full lowercase 40-character SHA")
    for command in ("ffmpeg", "ffprobe"):
        if not shutil.which(command):
            parser.error(f"{command} is required")
    kinetics_annotations = load_kinetics_annotations(args.kinetics_annotations)
    rows = load_manifest(args.manifest, kinetics_annotations)
    if args.num_samples is not None:
        rows = rows[:args.num_samples]
    args.output.mkdir(parents=True, exist_ok=True)
    complete = [render(row, i, args.raw_root, args.output, args.pipeline_commit) for i, row in enumerate(rows)]
    seen_media = {"input_video.mp4": set(), "target_video.mp4": set()}
    for sample_id in complete:
        sample_dir = args.output / sample_id
        for filename, digests in seen_media.items():
            digest = sha256(sample_dir / filename)
            if digest in digests:
                raise RuntimeError(
                    f"duplicate rendered {filename} content detected in {sample_id}"
                )
            digests.add(digest)
    print(json.dumps({"completed": complete, "count": len(complete)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
