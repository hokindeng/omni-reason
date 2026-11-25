from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from core.base import validate_metadata

TASK_ID = "Task_541"
TASK_NAME = "analog_scanline_dropout_repair"
WIDTH, HEIGHT, FPS, FRAMES = 256, 256, 12.0, 48
PROMPT = (
    "Repair the analog tape scanline dropout in this video while preserving "
    "the original scene content, motion, colors, framing, and timing."
)


def _clean_frame(index: int, seed: int, scene_id: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scene_rng = np.random.default_rng(541000 + scene_id)
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Rotate through distinct scene layouts so training pairs vary in content,
    # not just in the location or strength of the same test-card geometry.
    if scene_id % 6 == 0:  # geometric test card
        cx = int(scene_rng.integers(50, 95))
        cy = int(scene_rng.integers(82, 143))
        radius = int(scene_rng.integers(20, 39))
        rect_x = int(scene_rng.integers(125, 155))
        rect_y = int(scene_rng.integers(58, 92))
        frame[:] = (28, 34, 48)
        cv2.rectangle(frame, (18, 24), (238, 220), (54, 76, 104), -1)
        cv2.circle(frame, (cx + index * 2, cy), radius, (70, 175, 214), -1)
        cv2.rectangle(frame, (rect_x, rect_y + index),
                      (min(230, rect_x + 66), min(208, rect_y + 70 + index)), (214, 154, 66), -1)
        cv2.line(frame, (24, 190), (230, 190), (144, 174, 196), 2)
    elif scene_id % 6 == 1:  # sunset over layered hills
        sun_x = int(scene_rng.integers(45, 111))
        sun_y = int(scene_rng.integers(56, 92))
        sun_r = int(scene_rng.integers(24, 42))
        peak_shift = int(scene_rng.integers(-22, 23))
        frame[:] = (178, 112, 68)
        cv2.circle(frame, (sun_x, sun_y + (index // 3) % 7), sun_r, (75, 196, 240), -1)
        for j, color in enumerate(((62, 92, 116), (42, 66, 91), (28, 49, 70))):
            pts = np.array([[0, 150 + 18*j], [48 + peak_shift, 92 + 12*j],
                            [112, 158 + 10*j], [178 - peak_shift, 104 + 15*j],
                            [255, 164 + 8*j], [255, 256], [0, 256]], np.int32)
            cv2.fillPoly(frame, [pts], color)
    elif scene_id % 6 == 2:  # indoor window and moving plant
        plant_x = int(scene_rng.integers(61, 161))
        window_tint = int(scene_rng.integers(-20, 21))
        frame[:] = (52, 43, 37)
        cv2.rectangle(frame, (28, 24), (225, 170), (32, 31, 29), -1)
        cv2.rectangle(frame, (40, 36), (213, 158),
                      (186, 143, 86 + window_tint), -1)
        cv2.line(frame, (126, 36), (126, 158), (235, 216, 178), 5)
        cv2.line(frame, (40, 98), (213, 98), (235, 216, 178), 5)
        cv2.rectangle(frame, (0, 183), (255, 255), (91, 66, 53), -1)
        x = plant_x + (index * 2) % 42
        cv2.rectangle(frame, (x, 162), (x + 30, 196), (61, 104, 134), -1)
        for k in range(4):
            cv2.ellipse(frame, (x + 14 + (k % 2) * 15, 143 - k * 8), (8, 19),
                        -30 + 60*k, 0, 360, (74, 151, 86), -1)
    elif scene_id % 6 == 3:  # street facade with passing vehicle
        facade_shift = int(scene_rng.integers(-12, 13))
        car_y = int(scene_rng.integers(181, 199))
        frame[:] = (145, 179, 194)
        cv2.rectangle(frame, (0, 142), (255, 255), (55, 58, 61), -1)
        for x, w, h, color in ((18, 62, 112, (88, 114, 139)), (91, 73, 145, (118, 102, 83)), (177, 58, 96, (79, 126, 119))):
            x = max(0, min(255-w, x + facade_shift))
            cv2.rectangle(frame, (x, 142-h), (x+w, 142), color, -1)
            for wx in range(x+10, x+w-5, 22):
                cv2.rectangle(frame, (wx, 142-h+18), (wx+9, 142-h+36), (205, 195, 156), -1)
        cx = (index * 5) % 310 - 35
        cv2.rectangle(frame, (cx, car_y), (cx+72, car_y+34), (54, 82, 191), -1)
        cv2.circle(frame, (cx+15, car_y+36), 8, (25, 27, 29), -1)
        cv2.circle(frame, (cx+58, car_y+36), 8, (25, 27, 29), -1)
    elif scene_id % 6 == 4:  # underwater reef
        reef_shift = int(scene_rng.integers(-20, 21))
        water_tint = int(scene_rng.integers(-14, 15))
        frame[:] = (119, 79, 35)
        for x, y, radius in ((35, 45, 3), (91, 77, 5), (189, 38, 4), (220, 110, 3)):
            cv2.circle(frame, (x, max(8, y-index//4)), radius, (205, 194, 157), -1)
        cv2.ellipse(frame, (125, 232), (150, 52), 0, 180, 360, (44, 86, 66), -1)
        for x, color in ((36+reef_shift, (41, 124, 175)), (82, (54, 151, 144)), (191, (77, 124, 191)), (224-reef_shift, (56, 153, 103))):
            color = (color[0], color[1], max(0, min(255, color[2] + water_tint)))
            cv2.line(frame, (x, 235), (x + (index % 5 - 2)*3, 170), color, 5)
            for dy in (0, 15, 30):
                cv2.ellipse(frame, (x, 190+dy), (12, 5), 0, 0, 360, color, -1)
    else:  # orchard with repeated trees and a moving focal object
        orchard_shift = int(scene_rng.integers(-8, 9))
        fruit_y = int(scene_rng.integers(194, 225))
        frame[:] = (185, 205, 220)
        cv2.rectangle(frame, (0, 157), (255, 255), (77, 126, 73), -1)
        for x in (32+orchard_shift, 94-orchard_shift, 162+orchard_shift, 224-orchard_shift):
            cv2.rectangle(frame, (x-4, 110), (x+4, 189), (74, 69, 51), -1)
            for dx, dy, radius in ((0, 0, 27), (-16, 18, 20), (16, 19, 21)):
                cv2.circle(frame, (x+dx, 100+dy), radius, (61, 135, 71), -1)
        cv2.circle(frame, (25 + (index*4)%210, fruit_y), 12, (68, 106, 214), -1)
    cv2.putText(frame, f"S{scene_id % 6 + 1}  {index:02d}", (12, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (245, 245, 238), 1, cv2.LINE_AA)
    noise = rng.normal(0, 1.2, frame.shape).astype(np.float32)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _degrade(
    frame: np.ndarray, index: int, seed: int
) -> tuple[np.ndarray, str, int, int]:
    rng = np.random.default_rng(seed)
    family = ["white_scanline", "black_scanline", "chroma_dropout", "luminance_saturation", "noise", "horizontal_shift"][seed % 6]
    span = int(seed % 8) + 1
    start = 12 + int(seed % 16)
    out = frame.copy()
    if not start <= index < start + span:
        return out, family, span, start
    phase = index - start
    if family in {"white_scanline", "black_scanline"}:
        y = 24 + ((seed + phase * 3) % 190)
        value = 255 if family == "white_scanline" else 0
        out[y:min(y + 5, HEIGHT)] = value
    elif family == "chroma_dropout":
        y = 24 + ((seed + phase * 2) % 170)
        row = out[y:min(y + 18, HEIGHT)].astype(np.float32)
        gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY)
        out[y:min(y + 18, HEIGHT)] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif family == "luminance_saturation":
        y = 24 + ((seed + phase * 2) % 170)
        out[y:min(y + 12, HEIGHT)] = np.clip(
            out[y:min(y + 12, HEIGHT)].astype(np.int16) + 110, 0, 255
        ).astype(np.uint8)
    elif family == "noise":
        y = 24 + ((seed + phase * 2) % 170)
        noise = rng.normal(0, 75, (min(16, HEIGHT - y), WIDTH, 3))
        out[y:y + noise.shape[0]] = np.clip(out[y:y + noise.shape[0]].astype(np.float32) + noise, 0, 255).astype(np.uint8)
    else:
        y = 24 + ((seed + phase * 2) % 170)
        shift = -32 if seed % 2 else 32
        band = np.roll(out[y:min(y + 16, HEIGHT)], shift, axis=1)
        if shift < 0:
            band[:, shift:] = 0
        else:
            band[:, :shift] = 0
        out[y:min(y + 16, HEIGHT)] = band
    return out, family, span, start


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}: {path}")


def generate_sample(root: Path, index: int, commit: str) -> None:
    sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
    out = root / sample_id
    if len(commit) != 40 or any(value not in "0123456789abcdef" for value in commit):
        raise ValueError("pipeline commit must be a full lowercase Git SHA")
    if index < 0:
        raise ValueError("sample index must be nonnegative")
    if out.exists():
        required = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
        if out.is_symlink() or any(not (out / name).is_file() or (out / name).is_symlink() for name in required):
            raise ValueError(f"existing sample is incomplete or contains symlinks: {out}")
        metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
        if (metadata.get("sample_id") != sample_id
                or metadata.get("pipeline", {}).get("commit") != commit
                or metadata.get("task", {}).get("id") != TASK_ID
                or metadata.get("source", {}).get("sample_id") != f"candidate-{index:09d}"
                or metadata.get("optional", {}).get("seed") != 541000 + index
                or (out / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n"):
            raise ValueError("existing sample identity or prompt differs")
        logical = {name: metadata[name] for name in ("task", "source", "optional")}
        fingerprint = hashlib.sha256(json.dumps(logical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if metadata.get("identity", {}).get("sample_fingerprint") != fingerprint:
            raise ValueError("existing sample fingerprint differs")
        for role in ("input", "target"):
            expected = metadata.get("optional", {}).get("media_sha256", {}).get(role)
            if (not isinstance(expected, str) or len(expected) != 64
                    or hashlib.sha256((out / f"{role}_video.mp4").read_bytes()).hexdigest() != expected):
                raise ValueError("existing sample media lacks matching integrity proof")
        return
    out.mkdir(parents=True)
    seed = 541000 + index
    clean = [_clean_frame(i, seed + i, index) for i in range(FRAMES)]
    degraded, family, span, start = [], "", 0, 0
    for i, frame in enumerate(clean):
        item, family, span, start = _degrade(frame, i, seed)
        degraded.append(item)
    _write_video(out / "input_video.mp4", degraded)
    _write_video(out / "target_video.mp4", clean)
    (out / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": f"{TASK_NAME}_procedural", "split": "generated", "sample_id": f"candidate-{index:09d}", "uri": f"generator://{TASK_ID}/candidate-{index:09d}"},
        "media": {"input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAMES}, "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAMES}},
        "pipeline": {"name": TASK_NAME, "version": "0.3.0", "commit": commit},
        "optional": {"seed": seed, "scene_family": ["test_card", "sunset_hills", "indoor_plant", "city_street", "underwater_reef", "orchard"][index % 6], "degradation_family": family, "degradation_start_frame": start, "degradation_span_frames": span, "tape_reference_used": False},
        "identity": {"sample_fingerprint": ""},
    }
    for role in ("input", "target"):
        metadata["optional"].setdefault("media_sha256", {})[role] = hashlib.sha256((out / f"{role}_video.mp4").read_bytes()).hexdigest()
    logical = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    metadata["identity"]["sample_fingerprint"] = hashlib.sha256(json.dumps(logical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
