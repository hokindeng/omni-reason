#!/usr/bin/env python3
"""Compare a Task 256 video frame with its Raw reference in Chromium canvas."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.render import _video_writer, load_input_frame  # noqa: E402
from src.pipeline.sample_io import probe_video  # noqa: E402


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        return None


def _page(width: int, height: int) -> str:
    return f"""<!doctype html>
<meta charset=\"utf-8\"><title>Task 256 browser color canary</title>
<style>html,body{{margin:0;width:{width}px;height:{height}px;overflow:hidden;background:#000}}video{{display:block;width:{width}px;height:{height}px}}</style>
<video width=\"{width}\" height=\"{height}\" src=\"video.mp4\" muted autoplay preload=\"auto\" playsinline></video>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", type=Path, required=True)
    parser.add_argument("--raw-frame", type=Path, required=True)
    parser.add_argument("--max-error", type=int, default=8)
    parser.add_argument("--max-mean-error", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.chrome.is_file():
        raise FileNotFoundError(f"Chrome executable is missing: {args.chrome}")
    config = DEFAULT_CONFIG
    reference, _scale = load_input_frame(args.raw_frame, config=config)

    with tempfile.TemporaryDirectory(prefix="task256-browser-color-") as temporary:
        root = Path(temporary)
        writer = _video_writer(root / "video.mp4", config.input_video_codec, config)
        try:
            for _index in range(10):
                writer.append_data(reference)
        finally:
            writer.close()
        probe = probe_video(root / "video.mp4")
        if (
            probe.pixel_format != config.decoded_pixel_format
            or probe.color_range != config.video_color_range
            or probe.color_space != config.video_color_space
            or probe.color_transfer != config.video_color_transfer
            or probe.color_primaries != config.video_color_primaries
        ):
            raise ValueError(
                f"video does not use frozen browser-safe packaging: {probe}"
            )
        Image.fromarray(reference).save(root / "reference.png")
        (root / "index.html").write_text(
            _page(probe.width, probe.height), encoding="utf-8"
        )
        def handler(*values: object) -> _QuietHandler:
            return _QuietHandler(*values, directory=str(root))

        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        chrome = subprocess.Popen(
            [
                str(args.chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--autoplay-policy=no-user-gesture-required",
                "--disable-background-media-suspend",
                "--disable-renderer-backgrounding",
                "--disable-background-timer-throttling",
                f"--user-data-dir={root / 'chrome-profile'}",
                "--hide-scrollbars",
                f"--window-size={probe.width},{probe.height}",
                "--virtual-time-budget=7000",
                f"--screenshot={root / 'observed.png'}",
                f"http://127.0.0.1:{server.server_port}/",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            screenshot = root / "observed.png"
            deadline = time.monotonic() + 60
            previous_size = -1
            stable_observations = 0
            while time.monotonic() < deadline:
                if chrome.poll() not in (None, 0):
                    raise RuntimeError(f"Chrome exited with status {chrome.returncode}")
                size = screenshot.stat().st_size if screenshot.is_file() else 0
                if size > 0 and size == previous_size:
                    stable_observations += 1
                    if stable_observations >= 2:
                        break
                else:
                    stable_observations = 0
                previous_size = size
                time.sleep(0.25)
            else:
                raise TimeoutError("Chrome did not produce a stable screenshot in 60s")
        finally:
            if chrome.poll() is None:
                chrome.terminate()
                try:
                    chrome.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    chrome.kill()
                    chrome.wait(timeout=5)
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()
        observed = np.asarray(Image.open(root / "observed.png").convert("RGB"))
        expected = np.asarray(Image.open(root / "reference.png").convert("RGB"))
        if observed.shape != expected.shape:
            raise ValueError(
                f"Chromium screenshot shape differs: {observed.shape} != {expected.shape}"
            )
        difference = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
        over_limit = int(np.count_nonzero(difference > args.max_error))
        mean_error = float(difference.mean())
        report = {
            "status": (
                "PASS"
                if over_limit == 0 and mean_error <= args.max_mean_error
                else "FAIL"
            ),
            "width": probe.width,
            "height": probe.height,
            "max_abs_channel_error_limit": args.max_error,
            "mean_abs_channel_error_limit": args.max_mean_error,
            "max_abs_channel_error": int(difference.max()),
            "mean_abs_channel_error": mean_error,
            "channel_error_over_limit_count": over_limit,
        }
        report.update(
            {
                "schema": "task256-browser-color-canary/1",
                "video": "generated-browser-color-canary.mp4",
                "raw_frame": args.raw_frame.name,
                "codec": probe.codec_name,
                "profile": probe.profile,
                "pixel_format": probe.pixel_format,
                "color_range": probe.color_range,
                "color_space": probe.color_space,
                "color_transfer": probe.color_transfer,
                "color_primaries": probe.color_primaries,
            }
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report.get("status") != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
