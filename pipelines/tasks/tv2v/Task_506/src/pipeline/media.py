"""Pinned rendering and complete-frame pair audit."""

import hashlib
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise RuntimeError(r.stderr.decode())
    return r.stdout


def read_frame(handle, n):
    chunks = []
    remaining = n
    while remaining:
        b = handle.read(remaining)
        if not b:
            break
        chunks.append(b)
        remaining -= len(b)
    data = b"".join(chunks)
    if data and len(data) != n:
        raise ValueError("partial decoded frame")
    return data


def render(source, roi, answer, out, ffmpeg, ffprobe, font_path):
    out.mkdir(parents=True, exist_ok=False)
    source_facts = json.loads(
        run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                str(source),
            ]
        )
    )["streams"][0]
    fps = source_facts["avg_frame_rate"]
    width, height = 960, 640
    top = 544
    font = ImageFont.truetype(str(font_path), 36)
    banner = Image.new("RGB", (width, height - top), "black")
    draw = ImageDraw.Draw(banner)
    lines = [""]
    for word in answer.split():
        trial = (lines[-1] + " " + word).strip()
        if draw.textlength(trial, font=font) > width - 64:
            lines.append(word)
        else:
            lines[-1] = trial
    if len(lines) > 2 or any(
        draw.textlength(line, font=font) > width - 64 for line in lines
    ):
        raise ValueError("answer does not fit fixed banner")
    for i, line in enumerate(lines):
        draw.text(
            (width / 2, (height - top) / 2 + (i - (len(lines) - 1) / 2) * 42),
            line,
            fill="white",
            font=font,
            anchor="mm",
        )
    banner.save(out / "banner.png")
    x, y, w, h = roi
    if (
        any(v % 2 for v in roi)
        or min(w, h) <= 0
        or x < 0
        or y < 0
        or x + w > source_facts["width"]
        or y + h > source_facts["height"]
    ):
        raise ValueError("invalid even crop")
    base = f"crop={w}:{h}:{x}:{y},scale=960:544:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=960:640:(ow-iw)/2:(544-ih)/2:black,setsar=1"
    enc = [
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-qp",
        "18",
        "-x264-params",
        "keyint=1:min-keyint=1:scenecut=0:aq-mode=0:mbtree=0:psy=0:no-deblock=1:slice-max-mbs=2040:threads=1",
        "-fps_mode",
        "passthrough",
        "-movflags",
        "+faststart",
    ]
    run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-vf", base]
        + enc
        + [str(out / "input_video.mp4")]
    )
    run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-i",
            str(out / "banner.png"),
            "-filter_complex",
            f"[0:v]{base}[b];[b][1:v]overlay=x=0:y=544:format=yuv420[v]",
            "-map",
            "[v]",
        ]
        + enc
        + [str(out / "target_video.mp4")]
    )
    procs = [
        subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(out / f),
                "-map",
                "0:v:0",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for f in ["input_video.mp4", "target_video.mp4"]
    ]
    count = 0
    outside_changed = 0
    outside_max = 0
    inside_changed_frames = 0
    banner_hashes = set()
    frame_bytes = width * height * 3
    while True:
        a, b = [read_frame(p.stdout, frame_bytes) for p in procs]
        if not a and not b:
            break
        if not a or not b:
            raise ValueError("unequal frame counts")
        aa = np.frombuffer(a, dtype=np.uint8).reshape(height, width, 3)
        bb = np.frombuffer(b, dtype=np.uint8).reshape(height, width, 3)
        delta = np.abs(aa[:top].astype(np.int16) - bb[:top].astype(np.int16))
        outside_changed += int(np.count_nonzero(delta))
        outside_max = max(outside_max, int(delta.max()))
        inside_changed_frames += int(np.any(aa[top:] != bb[top:]))
        banner_hashes.add(hashlib.sha256(bb[top:].tobytes()).hexdigest())
        count += 1
    for p in procs:
        if p.wait() != 0:
            raise ValueError(p.stderr.read().decode())
    report = {
        "status": "PASS",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "roi": roi,
        "output": [width, height],
        "fps": fps,
        "decoded_frames": count,
        "source_frames": int(source_facts["nb_frames"]),
        "banner_top": top,
        "answer": answer,
        "outside_banner_changed_channels": outside_changed,
        "outside_banner_max_error": outside_max,
        "inside_changed_frames": inside_changed_frames,
        "target_unique_banner_hashes": len(banner_hashes),
        "encoding": enc,
        "font_sha256": hashlib.sha256(font_path.read_bytes()).hexdigest(),
        "files": {
            f: {
                "bytes": (out / f).stat().st_size,
                "sha256": hashlib.sha256((out / f).read_bytes()).hexdigest(),
            }
            for f in ["input_video.mp4", "target_video.mp4"]
        },
    }
    (out / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
    if (
        outside_changed
        or inside_changed_frames != count
        or count != int(source_facts["nb_frames"])
        or len(banner_hashes) != 1
    ):
        raise ValueError(
            "development media invariant failed; inspect retained probe.json"
        )
    print(json.dumps(report), flush=True)
    return report
