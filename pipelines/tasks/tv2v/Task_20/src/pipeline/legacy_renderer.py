#!/usr/bin/env python3
"""
Task 20 — Crowd Flow Direction Prediction Pipeline (Method B)

Reads VSCrowd JPEG frame folders + head-point annotation txts,
renders overlay (green head dots, displacement arrows colored by speed,
JET density heatmap), outputs H.264 mp4 per video.
"""

import os
import sys
import glob
import re
import multiprocessing as mp
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np


# ── Parameters (from validated scratchpad prototype) ──────────────────────
ARROW_SCALE = 3.0
ARROW_TIP_LENGTH = 0.3
DOT_RADIUS = 4
TRAIL_LENGTH = 5
GAUSSIAN_SIGMA = 30
HEATMAP_ALPHA = 0.30
OVERLAY_ALPHA = 0.40
FPS = 10


def parse_annotation(txt_path):
    """Parse a VSCrowd annotation file.

    Returns dict: frame_idx (0-based) -> list of (person_id, cx, cy)
    """
    frames = {}
    with open(txt_path) as f:
        for line_idx, line in enumerate(f):
            tokens = line.strip().split()
            if len(tokens) < 1:
                continue
            # first token is frame_id (4-digit train / 6-digit test) — use line index
            persons = []
            i = 1
            while i + 6 <= len(tokens):
                pid = int(tokens[i])
                cx = float(tokens[i + 5])
                cy = float(tokens[i + 6])
                persons.append((pid, cx, cy))
                i += 7
            frames[line_idx] = persons
    return frames


def speed_to_color(speed, max_speed=30.0):
    """Map speed to BGR color: blue (slow) -> green -> red (fast)."""
    t = min(speed / max_speed, 1.0)
    r = int(255 * min(2 * t, 1.0))
    g = int(255 * min(2 * (1 - t), 1.0))
    b = 0
    return (b, g, r)


def process_video(args):
    video_dir, anno_path, output_path = args
    name = os.path.basename(video_dir)

    frames_data = parse_annotation(anno_path)
    frame_files = sorted(glob.glob(os.path.join(video_dir, "*.jpg")))
    if not frame_files:
        print(f"  SKIP {name}: no JPEG frames")
        return name, False

    n_frames = len(frame_files)
    first = cv2.imread(frame_files[0])
    if first is None:
        print(f"  SKIP {name}: cannot read first frame")
        return name, False
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (w, h))

    # track history for trails: person_id -> deque of (cx, cy)
    history = defaultdict(list)

    for fidx in range(n_frames):
        frame = cv2.imread(frame_files[fidx])
        if frame is None:
            continue

        persons = frames_data.get(fidx, [])
        overlay = frame.copy()

        # ── density heatmap ──
        if persons:
            density = np.zeros((h, w), dtype=np.float32)
            for _, cx, cy in persons:
                ix, iy = int(round(cx)), int(round(cy))
                if 0 <= ix < w and 0 <= iy < h:
                    # stamp gaussian
                    r = GAUSSIAN_SIGMA * 3
                    x0, x1 = max(ix - r, 0), min(ix + r + 1, w)
                    y0, y1 = max(iy - r, 0), min(iy + r + 1, h)
                    yy, xx = np.mgrid[y0:y1, x0:x1]
                    g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * GAUSSIAN_SIGMA ** 2))
                    density[y0:y1, x0:x1] += g

            if density.max() > 0:
                density = (density / density.max() * 255).astype(np.uint8)
                heatmap = cv2.applyColorMap(density, cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(overlay, 1 - HEATMAP_ALPHA, heatmap, HEATMAP_ALPHA, 0)

        # ── head dots + displacement arrows + trails ──
        for pid, cx, cy in persons:
            pt = (int(round(cx)), int(round(cy)))

            # green dot
            cv2.circle(overlay, pt, DOT_RADIUS, (0, 255, 0), -1)

            # update history
            history[pid].append((cx, cy))
            if len(history[pid]) > TRAIL_LENGTH:
                history[pid] = history[pid][-TRAIL_LENGTH:]

            trail = history[pid]

            # trail line
            if len(trail) >= 2:
                for ti in range(len(trail) - 1):
                    p1 = (int(round(trail[ti][0])), int(round(trail[ti][1])))
                    p2 = (int(round(trail[ti + 1][0])), int(round(trail[ti + 1][1])))
                    alpha_t = (ti + 1) / len(trail)
                    color = (0, int(200 * alpha_t), 0)
                    cv2.line(overlay, p1, p2, color, 1, cv2.LINE_AA)

            # displacement arrow (from previous frame)
            if len(trail) >= 2:
                dx = cx - trail[-2][0]
                dy = cy - trail[-2][1]
                speed = (dx ** 2 + dy ** 2) ** 0.5
                if speed > 0.5:
                    end_pt = (int(round(cx + dx * ARROW_SCALE)),
                              int(round(cy + dy * ARROW_SCALE)))
                    color = speed_to_color(speed)
                    cv2.arrowedLine(overlay, pt, end_pt, color, 2,
                                   cv2.LINE_AA, tipLength=ARROW_TIP_LENGTH)

        # blend overlay onto frame
        result = cv2.addWeighted(frame, 1 - OVERLAY_ALPHA, overlay, OVERLAY_ALPHA, 0)
        writer.write(result)

    writer.release()

    # remux to H.264 (mp4v -> libx264) for browser compatibility
    tmp_path = output_path + ".tmp.mp4"
    os.rename(output_path, tmp_path)
    ret = os.system(
        f'ffmpeg -y -loglevel error -i "{tmp_path}" '
        f'-c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p '
        f'"{output_path}"'
    )
    if ret == 0:
        os.remove(tmp_path)
    else:
        os.rename(tmp_path, output_path)
        print(f"  WARN {name}: ffmpeg remux failed, keeping mp4v")

    return name, True


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "__OMNI_DATA_ROOT__"
    output_dir = os.path.join(data_dir, "output")
    videos_dir = os.path.join(data_dir, "videos")
    annos_dir = os.path.join(data_dir, "annotations")

    os.makedirs(output_dir, exist_ok=True)

    video_folders = sorted(glob.glob(os.path.join(videos_dir, "*")))
    video_folders = [v for v in video_folders if os.path.isdir(v)]

    tasks = []
    for vdir in video_folders:
        name = os.path.basename(vdir)
        anno = os.path.join(annos_dir, name + ".txt")
        if not os.path.exists(anno):
            print(f"SKIP {name}: no annotation file")
            continue
        out = os.path.join(output_dir, name + ".mp4")
        if os.path.exists(out):
            print(f"SKIP {name}: output already exists")
            continue
        tasks.append((vdir, anno, out))

    print(f"=== Processing {len(tasks)} videos ({len(video_folders)} total, "
          f"{len(video_folders) - len(tasks)} skipped) ===")

    workers = max(1, mp.cpu_count() - 1)
    print(f"Using {workers} workers")

    done = 0
    failed = 0
    with mp.Pool(workers) as pool:
        for name, ok in pool.imap_unordered(process_video, tasks):
            if ok:
                done += 1
            else:
                failed += 1
            total = done + failed
            if total % 20 == 0 or total == len(tasks):
                print(f"  Progress: {total}/{len(tasks)} "
                      f"(done={done}, failed={failed})")

    print(f"=== Complete: {done} succeeded, {failed} failed ===")


if __name__ == "__main__":
    main()
