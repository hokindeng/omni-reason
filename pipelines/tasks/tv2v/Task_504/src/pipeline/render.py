"""Deterministic compositing and fully decoded codec-error audit."""
import hashlib
import json
import math
import subprocess

import numpy as np

def overlay(bgr, attention, config):
    if bgr.dtype != np.uint8 or attention.dtype != np.uint8 or bgr.shape[:2] != attention.shape:
        raise ValueError("invalid render input")
    # Integer LUT/composite: 0 alpha is bit-exact source; high attention is red.
    h = attention.astype(np.uint32)
    color = np.stack((np.zeros_like(h), 255 - h, np.full_like(h, 255)), axis=-1)
    weight = config.alpha_numerator * h
    denominator = config.alpha_denominator * 255
    result = ((bgr.astype(np.uint32) * (denominator - weight[..., None])
               + color * weight[..., None] + denominator // 2) // denominator).astype(np.uint8)
    if not np.array_equal(result[attention == 0], bgr[attention == 0]):
        raise ValueError("zero-alpha background changed")
    return result

def encode(path, frames, config, ffmpeg):
    command = [ffmpeg, "-v", "error", "-nostdin", "-n",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
               f"{config.width}x{config.height}", "-r", str(config.fps),
               "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", config.preset, "-crf", str(config.crf),
               "-pix_fmt", "yuv420p", "-threads", str(config.threads),
               "-g", str(config.fps), "-map_metadata", "-1",
               "-movflags", "+faststart", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        error = process.stderr.read().decode(errors="replace")
        if process.wait():
            raise RuntimeError("encoder failed: " + error)
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stderr.close()

def probe(path, ffprobe):
    value = subprocess.run([ffprobe, "-v", "error", "-count_frames",
        "-show_streams", "-show_format", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(value.stdout)


def validate_timestamps(records, count, fps):
    if len(records) != count:
        raise ValueError("timestamp/frame-count mismatch")
    observed = []
    for i, record in enumerate(records):
        try:
            timestamp = float(record["best_effort_timestamp_time"])
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError("missing or invalid frame timestamp") from error
        if not math.isfinite(timestamp) or abs(timestamp - i / fps) > 0.000002:
            raise ValueError(f"unexpected frame timestamp at frame {i}: {timestamp}")
        observed.append(record["best_effort_timestamp_time"])
    return hashlib.sha256(json.dumps(observed, separators=(",", ":")).encode()).hexdigest()


def audit(path, expected_frames, config, ffmpeg, ffprobe):
    info = probe(path, ffprobe)
    streams = info["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError("unexpected stream inventory")
    stream = streams[0]
    if stream["codec_name"] != "h264":
        raise ValueError("unexpected video codec")
    if (stream["width"], stream["height"], stream["pix_fmt"]) != (config.width, config.height, "yuv420p"):
        raise ValueError("encoded media properties mismatch")
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    if denominator <= 0 or numerator != config.fps * denominator:
        raise ValueError("unexpected frame rate")
    timestamp_digest = validate_timestamps(info["frames"], int(stream["nb_read_frames"]), config.fps)
    process = subprocess.Popen([ffmpeg, "-v", "error", "-nostdin", "-threads", "1",
        "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = config.width * config.height * 3
    digest = hashlib.sha256()
    frame_count, consecutive, max_consecutive = 0, 0, 0
    previous = None
    max_mae, min_psnr, min_spatial_std = 0.0, 1000.0, 1000.0
    try:
        for expected in expected_frames:
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = process.stdout.read(frame_bytes - len(buf))
                if not chunk:
                    raise ValueError("truncated decoded video")
                buf.extend(chunk)
            decoded = np.frombuffer(buf, np.uint8).reshape(expected.shape)
            spatial_std = float(decoded[::4, ::4].astype(np.float32).std(axis=(0, 1)).max())
            if spatial_std <= config.blank_frame_std_threshold:
                raise ValueError(f"blank/flat decoded frame: {frame_count}")
            min_spatial_std = min(min_spatial_std, spatial_std)
            frame_hash = hashlib.sha256(buf).digest()
            consecutive = consecutive + 1 if frame_hash == previous else 1
            max_consecutive = max(max_consecutive, consecutive)
            if consecutive >= config.frozen_frame_limit:
                raise ValueError(f"frozen decoded run ending at frame {frame_count}")
            previous = frame_hash
            delta = decoded.astype(np.float32) - expected.astype(np.float32)
            mae = float(np.abs(delta).mean())
            mse = float(np.square(delta).mean())
            psnr = 1000.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
            if mae > config.max_frame_mean_error or psnr < config.min_frame_psnr:
                raise ValueError(f"codec distortion exceeds contract: MAE={mae}, PSNR={psnr}")
            max_mae, min_psnr = max(max_mae, mae), min(min_psnr, psnr)
            digest.update(buf)
            frame_count += 1
        if process.stdout.read(1):
            raise ValueError("unexpected extra decoded frame")
        error = process.stderr.read()
        if process.wait():
            raise ValueError("decode failed: " + error.decode(errors="replace"))
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stdout.close()
        process.stderr.close()
    if frame_count != int(stream["nb_read_frames"]) or frame_count == 0:
        raise ValueError("probe and decode frame counts disagree")
    if frame_count > 1 and max_consecutive == frame_count:
        raise ValueError("entire decoded window is frozen")
    if abs(float(stream["duration"]) - frame_count / config.fps) > 0.000002:
        raise ValueError("duration mismatch")
    return {"frames": frame_count, "decoded_sha256": digest.hexdigest(),
            "max_frame_mae": max_mae, "min_frame_psnr": min_psnr,
            "codec": stream["codec_name"], "pixel_format": stream["pix_fmt"],
            "timestamp_sha256": timestamp_digest, "timestamps": "PASS",
            "min_spatial_std": min_spatial_std, "max_identical_frame_run": max_consecutive,
            "blank_and_frozen": "PASS", "full_decode": "PASS"}
