"""Shared scene drawing; the Target changes only interiors of newly lit bulbs."""

import hashlib
import math
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

BACKGROUND = (244, 247, 251)
INK = (35, 48, 67)
OFF = (223, 229, 237)
ON = (255, 201, 54)
FFMPEG_SHA256 = "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"


def ffmpeg():
    binary = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if hashlib.sha256(binary.read_bytes()).hexdigest() != FFMPEG_SHA256:
        raise ValueError("FFmpeg binary differs from pinned linux/amd64 runtime")
    return str(binary)


def drawing(scene, frame, target):
    image = Image.new("RGB", (config.WIDTH, config.HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    title = ImageFont.load_default(size=32)
    draw.text((30, 20), "CIRCUIT CONNECTIVITY", font=title, fill=INK)
    draw.text((30, 54), "One switch closes. Follow the wires from + to -.", font=font, fill=INK)
    bounds = scene["netlist"]["bounds"]
    scale = min(830 / (bounds[2] - bounds[0]), 418 / max(64, bounds[3] - bounds[1]))
    label_font = ImageFont.load_default(size=24)
    xoffset = (config.WIDTH - (bounds[2] - bounds[0]) * scale) / 2 + scene["diagram_shift"][0]
    yoffset = 115 + (418 - (bounds[3] - bounds[1]) * scale) / 2 + scene["diagram_shift"][1]

    def point(node):
        x, y = scene["netlist"]["nodes"][node]
        return round(xoffset + (x - bounds[0]) * scale), round(yoffset + (y - bounds[1]) * scale)

    bulb_regions = {}
    degree = {node: 0 for node in scene["netlist"]["nodes"]}
    for edge in scene["netlist"]["edges"]:
        degree[edge["u"]] += 1
        degree[edge["v"]] += 1
        if edge["kind"] == "wire":
            draw.line([point(edge["u"]), point(edge["v"])], fill=INK, width=2)
    for node, count in degree.items():
        if count >= 3:
            x, y = point(node)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=INK)
    positive, negative = point(scene["netlist"]["positive"]), point(scene["netlist"]["negative"])
    bx, middle = positive[0], (positive[1] + negative[1]) // 2
    draw.line([positive, (bx, middle - 7)], fill=INK, width=2)
    draw.line([(bx, middle + 7), negative], fill=INK, width=2)
    draw.line([(bx - 14, middle - 7), (bx + 14, middle - 7)], fill=INK, width=3)
    draw.line([(bx - 7, middle + 7), (bx + 7, middle + 7)], fill=INK, width=3)
    draw.text((bx - 32, middle - 21), "+", font=font, fill=INK)
    draw.text((bx - 30, middle + 2), "-", font=font, fill=INK)
    for edge in scene["netlist"]["edges"]:
        if edge["kind"] == "wire":
            continue
        a, b = point(edge["u"]), point(edge["v"])
        cx, cy = (a[0] + b[0]) // 2, a[1]
        if edge["kind"] == "bulb":
            radius = max(8, min(13, (b[0] - a[0]) // 2 - 1))
            draw.line([a, b], fill=INK, width=2)
            lit = edge["id"] in scene["initial_lit_bulbs"] or (target and frame >= scene["activation_frames"].get(edge["id"], config.FRAMES + 1))
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=ON if lit else OFF, outline=INK, width=2)
            arm = max(4, radius - 5)
            draw.line([(cx - arm, cy - arm), (cx + arm, cy + arm)], fill=INK, width=2)
            draw.line([(cx - arm, cy + arm), (cx + arm, cy - arm)], fill=INK, width=2)
            bulb_regions[edge["id"]] = (cx - radius, cy - radius, cx + radius, cy + radius)
        else:
            closed = edge["id"] in scene["initial_closed_switches"]
            progress = min(1, max(0, (frame - config.CLOSE_START) / (config.CLOSE_END - config.CLOSE_START))) if edge["id"] == scene["action_switch"] else 0
            angle = 0 if closed else math.radians(-38 * (1 - progress))
            length = b[0] - a[0]
            tip = (a[0] + round(length * math.cos(angle)), a[1] + round(length * math.sin(angle)))
            draw.line([a, tip], fill=INK, width=3)
            for x, y in (a, b):
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=INK)
        draw.text((cx, cy + max(12, round(16 * min(1, scale)))), edge["id"], font=label_font, fill=INK, anchor="mt")
    draw.line((30, 568, 930, 568), fill=(211, 218, 229), width=1)
    draw.ellipse((33, 588, 55, 610), fill=OFF, outline=INK, width=2)
    draw.text((64, 586), "bulb off", font=font, fill=INK)
    draw.ellipse((176, 588, 198, 610), fill=ON, outline=INK, width=2)
    draw.text((207, 586), "bulb on", font=font, fill=INK)
    draw.line((333, 602, 359, 585), fill=INK, width=3)
    draw.text((369, 586), "open switch", font=font, fill=INK)
    draw.line((518, 599, 544, 599), fill=INK, width=3)
    draw.text((554, 586), "closed switch", font=font, fill=INK)
    draw.ellipse((736, 596, 742, 602), fill=INK)
    draw.text((752, 586), "joined wires", font=font, fill=INK)
    return np.asarray(image), bulb_regions


def encode(scene, role, destination):
    command = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-cpuflags", "0",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{config.WIDTH}x{config.HEIGHT}",
               "-r", str(config.FPS), "-i", "pipe:0", "-an", "-map_metadata", "-1",
               "-c:v", "libx264", "-preset", "medium", "-qp", "18", "-pix_fmt", "yuv420p",
               "-threads", "1", "-x264-params", "threads=1:lookahead_threads=1:asm=0:keyint=1:min-keyint=1:scenecut=0:aq-mode=0:mbtree=0",
               "-fflags", "+bitexact", "-flags:v", "+bitexact", "-sws_flags", "accurate_rnd+bitexact",
               "-movflags", "+faststart", "-video_track_timescale", "10000", str(destination)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_hash = hashlib.sha256()
    cache = {}
    try:
        for frame in range(config.FRAMES):
            # Reuse exactly identical static scene states; no stochastic rendering.
            key = (min(config.CLOSE_END, max(config.CLOSE_START, frame)),
                   tuple(b for b, f in scene["activation_frames"].items() if role == "target" and frame >= f))
            if key not in cache:
                cache[key] = drawing(scene, frame, role == "target")[0].tobytes()
            data = cache[key]
            raw_hash.update(data)
            process.stdin.write(data)
        process.stdin.close()
        error = process.stderr.read().decode()
        if process.wait() != 0:
            raise ValueError(f"FFmpeg encoding failed: {error}")
    except BaseException:
        process.kill()
        process.wait()
        raise
    return raw_hash.hexdigest()


def decoded_frames(path):
    command = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-an",
               "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = config.WIDTH * config.HEIGHT * 3
    try:
        while True:
            raw = process.stdout.read(frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                raise ValueError("partial decoded frame")
            yield np.frombuffer(raw, dtype=np.uint8).reshape(config.HEIGHT, config.WIDTH, 3)
        error = process.stderr.read().decode()
        if process.wait() != 0:
            raise ValueError(f"full decode failed: {error}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
