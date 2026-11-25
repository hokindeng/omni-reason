from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2

from core import compute_sample_fingerprint, validate_metadata
from .config import PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_URI, TASK_ID, TASK_NAME, WINDOW_FRAMES


PALETTE_BGR = ((71,99,255),(225,105,65),(50,205,50),(0,165,255),(211,85,186),(209,206,0),(0,215,255),(180,105,255))

def local_track_map(candidate: dict[str, Any], annotations: dict[str, Any]) -> dict[str, int]:
    first: dict[str, tuple[int, tuple[float, float, float, float], str]] = {}
    video_id = candidate["source_video_id"]
    for offset, frame_id in enumerate(range(candidate["start_frame"], candidate["end_frame"] + 1)):
        for label in (annotations[video_id].get(str(frame_id)) or {}).get("labels") or []:
            box = label.get("box2d")
            if box is None: continue
            key = json.dumps(label["id"], sort_keys=True)
            spatial = (float(box["y1"]), float(box["x1"]), float(box["y2"]), float(box["x2"]))
            first.setdefault(key, (offset, spatial, key))
    return {key: index + 1 for index, (key, _) in enumerate(sorted(first.items(), key=lambda item: item[1]))}

def local_color(local_index: int) -> tuple[int, int, int]:
    return PALETTE_BGR[(local_index - 1) % len(PALETTE_BGR)]


def _probe(path: Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"unreadable video: {path}")
    result = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": float(cap.get(cv2.CAP_PROP_FPS)), "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return result


def _tool(name: str) -> str:
    value = os.environ.get(f"TASK411_{name.upper()}") or shutil.which(name)
    if not value:
        raise RuntimeError(f"{name} is required for browser-compatible H.264 output")
    return value


def _encoder(path: Path, fps: float, width: int, height: int) -> subprocess.Popen[bytes]:
    command = [
        _tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
        "-framerate", f"{fps:.12g}", "-i", "pipe:0", "-an", "-frames:v", str(WINDOW_FRAMES),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def validate_codec(path: Path, expected_fps: float) -> dict[str, Any]:
    command = [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames:format=nb_streams",
               "-of", "json", str(path)]
    value = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    if value.get("format", {}).get("nb_streams") != 1 or len(value.get("streams", [])) != 1:
        raise ValueError(f"{path}: expected exactly one video stream and no audio")
    stream = value["streams"][0]; numerator, denominator = map(int, stream["r_frame_rate"].split("/")); fps = numerator / denominator
    if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
        raise ValueError(f"{path}: expected H.264/yuv420p, got {stream.get('codec_name')}/{stream.get('pix_fmt')}")
    if int(stream.get("nb_frames", -1)) != WINDOW_FRAMES or abs(fps - expected_fps) > 1e-6:
        raise ValueError(f"{path}: strict frame/FPS contract failed")
    return {"codec": "h264", "pixel_format": "yuv420p", "fps": fps, "num_frames": WINDOW_FRAMES}


class RoadTextPipeline:
    def __init__(self, videos: Path, annotations: dict[str, Any], output: Path, commit: str):
        self.videos, self.annotations, self.output, self.commit = videos, annotations, output, commit

    def generate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{int(candidate['candidate_ordinal']):09d}"
        destination = self.output / sample_id
        required = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        if destination.exists():
            if {p.name for p in destination.iterdir()} == required:
                metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
                validate_codec(destination / "input_video.mp4", float(metadata["media"]["input"]["fps"]))
                validate_codec(destination / "target_video.mp4", float(metadata["media"]["target"]["fps"]))
                return {"sample_id": sample_id, "status": "skipped-valid-existing"}
            raise ValueError(f"refusing to overwrite incomplete sample {sample_id}")
        destination.mkdir(parents=True)
        source = self.videos / f'{candidate["source_video_id"]}.mp4'
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError(f"unreadable source {source}")
        fps = float(cap.get(cv2.CAP_PROP_FPS)); width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, candidate["start_frame"] - 1)
        input_writer = _encoder(destination / "input_video.mp4", fps, width, height)
        target_writer = _encoder(destination / "target_video.mp4", fps, width, height)
        track_map = local_track_map(candidate, self.annotations)
        drawn = transcribed = overlay_frames = 0
        try:
            for frame_id in range(candidate["start_frame"], candidate["end_frame"] + 1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"decode stopped at frame {frame_id}")
                assert input_writer.stdin is not None and target_writer.stdin is not None
                input_writer.stdin.write(frame.tobytes())
                target = frame.copy()
                labels = (self.annotations[candidate["source_video_id"]].get(str(frame_id)) or {}).get("labels") or []
                overlay_frames += bool(labels)
                for label in labels:
                    box = label.get("box2d")
                    if box is None:
                        continue
                    local_index = track_map[json.dumps(label["id"], sort_keys=True)]; color = local_color(local_index)
                    x1 = max(0, min(width - 1, round(box["x1"]))); x2 = max(0, min(width - 1, round(box["x2"])))
                    y1 = max(0, min(height - 1, round(box["y1"]))); y2 = max(0, min(height - 1, round(box["y2"])))
                    cv2.rectangle(target, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                    ocr = label.get("ocr")
                    text = f"TXT-{local_index:02d}" + (f" | {ocr}" if ocr is not None and str(ocr).strip() else "")
                    transcribed += bool(ocr is not None and str(ocr).strip())
                    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .42, 1); ty = max(th + 3, y1 - 3)
                    cv2.rectangle(target, (x1, max(0, ty - th - 3)), (min(width - 1, x1 + tw + 4), min(height - 1, ty + base + 2)), color, -1)
                    cv2.putText(target, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
                    drawn += 1
                target_writer.stdin.write(target.tobytes())
        finally:
            cap.release()
            for writer in (input_writer, target_writer):
                if writer.stdin: writer.stdin.close()
            for writer in (input_writer, target_writer):
                stderr = writer.stderr.read().decode("utf-8", "replace") if writer.stderr else ""
                if writer.wait() != 0: raise RuntimeError(f"H.264 encoder failed: {stderr}")
        (destination / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        input_media = _probe(destination / "input_video.mp4"); target_media = _probe(destination / "target_video.mp4")
        validate_codec(destination / "input_video.mp4", fps); validate_codec(destination / "target_video.mp4", fps)
        if input_media["num_frames"] != WINDOW_FRAMES or target_media["num_frames"] != WINDOW_FRAMES or input_media != target_media:
            raise ValueError("strict aligned 81-frame contract failed")
        optional = {"window": {"start_frame": candidate["start_frame"], "end_frame": candidate["end_frame"], "num_frames": 81}, "candidate_ordinal": candidate["candidate_ordinal"], "display_identity_rule": "clip-local first appearance then spatial order; TXT-01..; fixed palette", "hidden_gt_policy": "construction and evaluation only; no external OCR, interpolation, fill, or track merge"}
        metadata = {"schema_version": "1.2", "sample_id": sample_id, "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}, "source": {"dataset": "RoadText-1K", "split": candidate["split"], "sample_id": candidate["source_video_id"], "uri": RAW_URI + f'shards/{(int(candidate["source_video_id"])-1)//100*100}.tar.gz'}, "media": {"input": {"file": "input_video.mp4", **input_media}, "target": {"file": "target_video.mp4", **target_media}}, "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.commit}, "optional": optional, "identity": {"sample_fingerprint": ""}}
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit=self.commit)
        (destination / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"sample_id": sample_id, "status": "generated", "drawn_boxes": drawn, "transcribed_labels": transcribed, "overlay_frames": overlay_frames}
