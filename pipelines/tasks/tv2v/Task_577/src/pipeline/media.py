from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
import OpenEXR

from .config import CONFIG


def run(args):
    return subprocess.run(args, check=True, capture_output=True, timeout=300)


def probe(path: Path):
    result = json.loads(run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,codec_name,pix_fmt:frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]).stdout)
    stream = result["streams"][0]
    rate = Fraction(stream["avg_frame_rate"])
    pts = np.array([float(f["best_effort_timestamp_time"]) for f in result["frames"]])
    if rate <= 0 or len(pts) < CONFIG["min_frames"]:
        raise ValueError("Insufficient real decoded frames or invalid frame rate")
    expected = np.arange(len(pts)) / float(rate)
    if not np.all(np.isfinite(pts)) or not np.allclose(pts - pts[0], expected, rtol=0, atol=CONFIG["pts_tolerance_seconds"]):
        raise ValueError("Unsupported irregular or reordered source timeline")
    if len(pts) / float(rate) < CONFIG["min_seconds"]:
        raise ValueError("Source duration below minimum")
    if stream["width"] * stream["height"] > CONFIG["max_pixels"]:
        raise ValueError("Source exceeds pixel resource bound")
    run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"])
    return {"width": stream["width"], "height": stream["height"], "fps": float(rate),
            "num_frames": len(pts), "rate": str(rate), "codec": stream["codec_name"],
            "pixel_format": stream["pix_fmt"], "start_pts": float(pts[0])}


def depth_frames(path: Path, expected_count: int):
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(prefix="task577-exr-") as tmp:
        entries = z.infolist()
        names = [e.filename for e in entries]
        expected = [f"{i:05d}.exr" for i in range(expected_count)]
        if len(set(names)) != len(names) or sorted(names) != expected:
            raise ValueError("Missing, duplicate, unexpected or reordered depth indices")
        for name in expected:
            item = z.getinfo(name)
            if item.flag_bits & 1 or item.file_size > CONFIG["max_exr_bytes"]:
                raise ValueError("Encrypted or oversized EXR")
            # Write only a known constant temporary name; never extract archive paths.
            target = Path(tmp) / "frame.exr"
            target.write_bytes(z.read(item))
            with OpenEXR.File(str(target), header_only=True) as header:
                if len(header.parts) != 1:
                    raise ValueError("Multipart EXR is outside the publisher contract")
                low, high = header.header()["dataWindow"]
                width, height = (high - low + 1).tolist()
                if min(width, height) < 1 or width * height > CONFIG["max_pixels"]:
                    raise ValueError("EXR dimensions exceed resource bound")
                if header.header()["type"] != OpenEXR.scanlineimage:
                    raise ValueError("Unexpected EXR storage type")
            with OpenEXR.File(str(target), separate_channels=True) as exr:
                channels = exr.channels()
                if set(channels) != {"Z"}:
                    raise ValueError("Expected only publisher depth channel Z")
                depth = channels["Z"].pixels
                if depth.ndim != 2 or depth.dtype != np.float16:
                    raise ValueError("Expected a half-float depth plane")
                yield depth.astype(np.float32)


def measure_depth(path, frame_count):
    samples, valid_fractions, medians = [], [], []
    shape = None
    sample_count = 0
    for depth in depth_frames(path, frame_count):
        if shape is None:
            shape = depth.shape
        if depth.shape != shape:
            raise ValueError("Depth geometry changes within sequence")
        mask = np.isfinite(depth) & (depth > 0)
        fraction = float(mask.mean())
        if fraction < CONFIG["minimum_frame_valid_fraction"]:
            raise ValueError("Depth valid fraction below declared threshold")
        values = depth[mask]
        sample = values[::CONFIG["scale_sample_stride"]]
        sample_count += len(sample)
        if sample_count > CONFIG["max_scale_samples"]:
            raise ValueError("Sequence scale sample budget exceeded")
        samples.append(sample)
        valid_fractions.append(fraction)
        medians.append(float(np.median(values)))
    lower, upper = np.quantile(np.concatenate(samples), CONFIG["scale_quantiles"]).tolist()
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 < lower < upper):
        raise ValueError("Degenerate sequence depth scale")
    return {"lower": lower, "upper": upper, "height": shape[0], "width": shape[1],
            "valid_fraction_min": min(valid_fractions), "frame_depth_medians": medians}


def render_frame(depth, lower, upper):
    valid = np.isfinite(depth) & (depth > 0)
    result = np.zeros(depth.shape, dtype=np.uint8)
    result[valid] = np.rint(254 - 253 * np.clip((depth[valid] - lower) / (upper - lower), 0, 1)).astype(np.uint8)
    return result


def encode_depth(path, output, frame_count, rate, scale):
    width, height = scale["width"], scale["height"]
    if width % 2 or height % 2:
        raise ValueError("Odd depth dimensions require an explicitly reviewed padding contract")
    args = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "gray",
            "-s", f"{width}x{height}", "-r", rate, "-i", "pipe:0", "-an", "-c:v", CONFIG["codec"],
            "-crf", str(CONFIG["crf"]), "-preset", CONFIG["preset"], "-pix_fmt", CONFIG["pixel_format"],
            "-threads", str(CONFIG["encoder_threads"]), "-movflags", "+faststart", str(output)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for depth in depth_frames(path, frame_count):
                process.stdin.write(render_frame(depth, scale["lower"], scale["upper"]).tobytes())
            process.stdin.close()
            if process.wait(timeout=300):
                errors.seek(0)
                raise ValueError("Depth encoder failed: " + errors.read(2000).decode(errors="replace"))
        except BaseException:
            process.kill()
            process.wait()
            raise
    observed = probe(output)
    if observed["num_frames"] != frame_count or observed["rate"] != rate:
        raise ValueError("Encoded depth timeline differs")
    return observed
