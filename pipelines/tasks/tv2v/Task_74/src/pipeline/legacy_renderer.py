#!/usr/bin/env python
"""Task_74 time-lapse prediction: raw -> final V2V four-file renderer.

Transformation follows the Task_12 precedent (object-motion future-frame
prediction): a temporal split, NOT an overlay.

    window (<=12.8 s @ 10 fps = 128 frames)
      |-- input_video.mp4  : first 40%  (observed past)
      '-- target_video.mp4 : last  60%  (future to predict)

Target frames are REAL time-lapse footage from the source clip. They are never
model output: targets are ground truth for the model team, so generating them
with DTVNet would cap quality at a 2020 GAN and bake in its artefacts.

Source modes
------------
  --from-youtube : reconstruct a clip from its YouTube source using the
                   recovered QST manifest (Baidu-free). Produces re-encoded
                   video that is NOT byte-identical to the canonical QST clip;
                   metadata records this under source.reconstruction.
  --from-clip    : render directly from a canonical QST clips.zip member
                   (preferred once the Baidu set is in the lake).

Usage
-----
  python render_task74.py --from-youtube --manifest ../2026-07-15_qst-clip-manifest.tsv \
      --pick kjjvE3w9pBQ:00:06:58 --out ./out --start-index 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

TASK_ID = "Task_74_timelapse_prediction"
FPS = 10
WIDTH = 640
WINDOW_FRAMES = 128           # <=128 per TAXONOMY_WORKFLOW section 0
INPUT_FRAC = 0.40             # Task_12 precedent: 40% observed -> 60% predicted
ENGINE_VERSION = "1.0.0"
PIPELINE_VERSION = "v1.0.0"

WINDOW_S = WINDOW_FRAMES / FPS                    # 12.8
SPLIT_FRAME = int(WINDOW_FRAMES * INPUT_FRAC)     # 51
INPUT_S = SPLIT_FRAME / FPS                       # 5.1
TARGET_FRAMES = WINDOW_FRAMES - SPLIT_FRAME       # 77
TARGET_S = TARGET_FRAMES / FPS                    # 7.7


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        sys.stderr.write(f"$ {' '.join(cmd)}\n{p.stderr[-2000:]}\n")
        raise RuntimeError(f"command failed ({p.returncode}): {cmd[0]}")
    return p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hhmmss_to_s(t: str) -> int:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def probe(path: Path) -> dict:
    """Decode the file and report real width/height/frame count.

    Uses ffmpeg rather than ffprobe: ffprobe is not always installed alongside
    ffmpeg, and decoding to null counts frames that actually decode, which is a
    stronger check than reading container metadata.
    """
    p = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-map", "0:v:0",
                        "-f", "null", "-"], capture_output=True, text=True)
    err = p.stderr
    if p.returncode != 0:
        sys.stderr.write(err[-2000:] + "\n")
        raise RuntimeError(f"ffmpeg could not decode {path}")
    m = re.search(r"Video:.*?,\s(\d+)x(\d+)[\s,\[]", err)
    if not m:
        raise RuntimeError(f"could not parse resolution for {path}")
    frames = re.findall(r"frame=\s*(\d+)", err)
    if not frames:
        raise RuntimeError(f"could not parse frame count for {path}")
    return {"width": int(m.group(1)), "height": int(m.group(2)),
            "nb_read_packets": int(frames[-1])}


def load_manifest(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 5 or parts[0] == "youtube_id":
            continue
        out.append({"youtube_id": parts[0], "start": parts[1], "end": parts[2],
                    "size_bytes": int(parts[3]), "orig_name": parts[4]})
    return out


def fetch_youtube_window(entry: dict, workdir: Path) -> tuple[Path, int]:
    """Download just the clip's time range from YouTube (no full-video pull).

    Returns the downloaded file and the second-offset in the source video that
    its frame 0 corresponds to, since the download is padded around the cut.
    """
    start_s = hhmmss_to_s(entry["start"])
    # Pad so the precise ffmpeg cut below never runs short at either edge.
    pad_in, pad_out = 2, 2
    a = max(0, start_s - pad_in)
    b = start_s + int(WINDOW_S) + pad_out
    raw = workdir / f"{entry['youtube_id']}_{a}-{b}_src.mp4"
    if raw.exists() and raw.stat().st_size > 0:
        return raw, a
    run([
        "yt-dlp",
        "--download-sections", f"*{a}-{b}",
        # Load-bearing, despite costing a re-encode: without it the section starts at the
        # nearest preceding keyframe, i.e. somewhere <= a that yt-dlp does not report, and
        # the caller's (start_s - a) offset would silently cut the wrong frames.
        "--force-keyframes-at-cuts",
        # Prefer the highest-resolution progressive/merged mp4 available.
        "-f", "bestvideo[height>=1080]+bestaudio/bestvideo+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", str(raw),
        "--no-playlist", "--quiet", "--no-warnings",
        f"https://www.youtube.com/watch?v={entry['youtube_id']}",
    ])
    if not raw.exists():
        cands = list(workdir.glob(f"{entry['youtube_id']}_src.*"))
        if not cands:
            raise RuntimeError(f"yt-dlp produced no file for {entry['youtube_id']}")
        raw = cands[0]
    return raw, a


def encode_segment(src: Path, ss: float, nframes: int, dst: Path) -> None:
    """Cut [ss, ss+nframes/FPS) and encode H.264/yuv420p, 10 fps, width 640."""
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{ss:.3f}", "-i", str(src),
        "-frames:v", str(nframes),
        "-vf", f"fps={FPS},scale={WIDTH}:-2:flags=lanczos",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "18", "-movflags", "+faststart",
        "-an", str(dst),
    ])


def build_prompt(scene: str) -> str:
    # No resolution claim here: the model sees the 640-wide delivered video, not the 4K
    # source. Source resolution is provenance and lives in metadata (Task_12 does the same).
    return (
        f"This is a fixed-camera time-lapse video of {scene}. The input video shows the "
        f"observed past: the first {INPUT_S:.1f} seconds of the time-lapse, in which the sky's "
        f"motion (cloud drift direction and speed, and any change in light) is already visible. "
        f"Predict the future: generate the next {TARGET_S:.1f} seconds of the time-lapse, "
        f"continuing that same motion: clouds keep drifting along the direction and at the pace "
        f"established in the input, and the illumination keeps evolving in the same direction. "
        f"Keep the same camera viewpoint, framing, scene and time-lapse speed-up factor; only "
        f"advance time. Do not introduce new objects, cuts, or camera movement."
    )


def render_one(entry: dict, idx: int, out_root: Path, workdir: Path,
               scene: str, mode: str) -> dict:
    sid = f"{idx:09d}"
    sdir = out_root / "samples" / sid
    sdir.mkdir(parents=True, exist_ok=True)

    src, dl_start_s = fetch_youtube_window(entry, workdir)
    clip_start_in_src = hhmmss_to_s(entry["start"]) - dl_start_s
    vsrc = probe(src)

    inp = sdir / "input_video.mp4"
    tgt = sdir / "target_video.mp4"
    encode_segment(src, clip_start_in_src, SPLIT_FRAME, inp)
    encode_segment(src, clip_start_in_src + INPUT_S, TARGET_FRAMES, tgt)

    vi, vt = probe(inp), probe(tgt)
    for name, v, want in (("input", vi, SPLIT_FRAME), ("target", vt, TARGET_FRAMES)):
        got = int(v["nb_read_packets"])
        if got != want:
            raise RuntimeError(f"{sid} {name}: got {got} frames, want {want}")

    prompt = build_prompt(scene)
    (sdir / "prompt.txt").write_text(prompt, encoding="utf-8")

    meta = {
        "schema_version": "v2v-metadata/2.0",
        "task_id": TASK_ID,
        "sample_id": sid,
        "pipeline_id": TASK_ID,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generation_mode": "video_to_video",
        "transformation": {
            "kind": "future_frame_prediction",
            "split_type": f"temporal (first {int(INPUT_FRAC*100)}% observed -> "
                          f"remaining {100-int(INPUT_FRAC*100)}% predicted)",
            "split_frame": SPLIT_FRAME,
            "input_range": f"window frame 0 -> {SPLIT_FRAME-1} (observed past)",
            "target_range": f"window frame {SPLIT_FRAME} -> {WINDOW_FRAMES-1} (future to predict)",
            "window": {
                "duration_s": WINDOW_S,
                "start_s_in_source_video": hhmmss_to_s(entry["start"]),
                "selection": "first 12.8 s of a QST clip >=13 s long, "
                             "chosen for highest source bitrate (richest sky motion)",
            },
            "determinism_note": (
                "Time-lapse continuation is only weakly determined by a single still: cloud "
                "drift direction is ambiguous. The input is therefore a multi-second clip, not "
                "a still, so that drift direction and speed are observable in the input. This "
                "mirrors how Task_12 conditions on robot actions and how DTVNet conditions on "
                "an explicit optical-flow field."
            ),
        },
        "video": {
            "num_frames_input": SPLIT_FRAME,
            "num_frames_target": TARGET_FRAMES,
            "fps": FPS,
            "resolution": [int(vi["width"]), int(vi["height"])],
            "duration_input_s": INPUT_S,
            "duration_target_s": TARGET_S,
            "source_media": "video",
            "frame_source": "video",
        },
        "prompt": {"v2v_instruction": prompt},
        "domain": {
            "field": "world_model",
            "kind": "fixed_camera_real_video",
            "attributes": {"subtype": ["future_frame_prediction", "time_lapse",
                                       "sky", "cloud_motion", "illumination_change"],
                           "scene": scene},
            "source": {"dataset": "Quick-Sky-Time (QST)",
                       "clip": entry["orig_name"],
                       "youtube_id": entry["youtube_id"],
                       "clip_range": f"{entry['start']}-{entry['end']}",
                       "source_resolution": [vsrc["width"], vsrc["height"]]},
        },
        "source_dataset": {
            "dataset": "Quick-Sky-Time (QST)",
            "origin": "Zhang et al., DTVNet, ECCV 2020",
            "paper": "Zhang et al., 'DTVNet: Dynamic Time-lapse Video Generation via "
                     "Single Still Image', ECCV 2020 (arXiv:2008.04776)",
            "canonical_distribution": "pan.baidu.com share s/1HUmSu-H1ot39ENeesVuz4Q key qst1 "
                                      "(clips.zip, 17,141,355,352 B; no non-Baidu mirror exists)",
            "size_bytes_canonical": 17141355352,
            "composition": "1,167 clips from 216 4K YouTube source videos, 285,446 frames",
        },
        "integrity": {"input_sha256": sha256(inp), "target_sha256": sha256(tgt)},
        "provenance": {"engine": "v2v_taxonomy", "engine_version": ENGINE_VERSION,
                       "pipeline_version": PIPELINE_VERSION, "render_mode": mode},
    }
    if mode == "youtube_reconstruction":
        meta["source_dataset"]["reconstruction"] = {
            "method": "yt-dlp --download-sections from the original YouTube source, "
                      "cut to the QST clip's timecodes recovered from the Baidu share listing",
            "manifest": "projects/Taxonomy/timelapse-prediction/2026-07-15_qst-clip-manifest.tsv",
            "byte_identical_to_canonical": False,
            "why": "The canonical QST clips.zip is distributed only via Baidu Pan and requires a "
                   "logged-in account for the bytes. Filenames encode <youtube_id> <start>-<end>, "
                   "so clips are reconstructable from YouTube; 1045/1167 clips (89.5%) remain "
                   "live as of 2026-07-15.",
            "caveat": "Re-encoded from the YouTube source, so pixel values differ from the "
                      "canonical clip. Re-render from clips.zip once the canonical set is in raw/.",
        }
    (sdir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=True),
                                        encoding="utf-8")
    return {"sample_id": sid, "path": f"samples/{sid}/", "youtube_id": entry["youtube_id"],
            "clip": entry["orig_name"], "scene": scene,
            "num_frames_input": SPLIT_FRAME, "num_frames_target": TARGET_FRAMES}


def build_task_json(out_root: Path, mode: str) -> None:
    task = {
        "schema_version": "v2v-task/1.0",
        "task_id": TASK_ID,
        "title": "Task_74 Time-lapse Prediction",
        "generation_mode": "video_to_video",
        "transformation": {
            "kind": "future_frame_prediction",
            "split_type": f"temporal (first {int(INPUT_FRAC*100)}% of window observed -> "
                          f"remaining {100-int(INPUT_FRAC*100)}% predicted)",
            "input": f"observed past: first ~{int(INPUT_FRAC*100)}% of a <={WINDOW_S} s "
                     f"time-lapse window",
            "target": "future continuation: remaining ~60% of the same window, real footage, "
                      "same camera and scene",
        },
        "input": {"content": "fixed-camera 4K time-lapse of sky / clouds / day-night transitions",
                  "frame_source": "video"},
        "instruction_subject": "time-lapse sky video",
        "instruction": (
            "This video is a time-lapse of the sky. Given the observed past (the input video), "
            "predict the future: generate the continuation showing how the clouds keep drifting "
            "and the light keeps changing, at the same time-lapse speed-up factor. Keep the same "
            "camera viewpoint, framing and scene; only advance time."
        ),
        "label_space": [{"phrase": "observed past"}, {"phrase": "future continuation"},
                        {"phrase": "cloud motion"}, {"phrase": "illumination change"}],
        "domain": {"field": "world_model",
                   "attributes": {"subtype": ["future_frame_prediction", "time_lapse", "sky",
                                              "cloud_motion", "illumination_change"]}},
        "note": (
            "Temporal-split task (precedent: Task_12_object_motion_future_frame_prediction). "
            "Targets are REAL time-lapse footage, never DTVNet output: DTVNet is a method that "
            "solves this task, not a source of ground truth. Input is a multi-second clip rather "
            "than a single still because time-lapse continuation is otherwise under-determined "
            "(cloud drift direction is ambiguous from one frame)."
        ),
        "sources": [{
            "dataset": "Quick-Sky-Time (QST), 1,167 clips from 216 4K sources, 285,446 frames",
            "kind": "real video (4K sky time-lapse, >1024^2)",
            "license": "see DTVNet repo (zhangzjn/DTVNet); clips sourced from YouTube",
            "paper": "Zhang et al., 'DTVNet: Dynamic Time-lapse Video Generation via Single "
                     "Still Image', ECCV 2020 (arXiv:2008.04776)",
        }],
        "raw_source": f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}/",
        "provenance": {"engine": "v2v_taxonomy", "engine_version": ENGINE_VERSION,
                       "pipeline_version": PIPELINE_VERSION, "render_mode": mode},
    }
    (out_root / "task.json").write_text(json.dumps(task, indent=2, ensure_ascii=True),
                                        encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--pick", action="append", required=True,
                    help="youtube_id:HH:MM:SS of the clip start, repeatable")
    ap.add_argument("--scene", action="append", default=[],
                    help="scene description per --pick, same order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--from-youtube", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="keep downloaded sources here instead of a temp dir")
    args = ap.parse_args()

    if not args.from_youtube:
        sys.stderr.write("only --from-youtube is implemented; --from-clip lands with the "
                         "canonical Baidu set\n")
        return 2
    for tool in ("yt-dlp", "ffmpeg"):
        if not shutil.which(tool):
            sys.stderr.write(f"missing required tool: {tool}\n")
            return 2

    entries = load_manifest(args.manifest)
    by_key = {f"{e['youtube_id']}:{e['start']}": e for e in entries}
    picks = []
    for p in args.pick:
        if p not in by_key:
            sys.stderr.write(f"no manifest entry for {p}\n")
            return 2
        picks.append(by_key[p])

    args.out.mkdir(parents=True, exist_ok=True)
    mode = "youtube_reconstruction"
    rows = []
    tmp = None
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        workdir = args.cache_dir
    else:
        tmp = tempfile.TemporaryDirectory()
        workdir = Path(tmp.name)
    try:
        for i, e in enumerate(picks):
            scene = args.scene[i] if i < len(args.scene) else "the sky with drifting clouds"
            idx = args.start_index + i
            print(f"[{i+1}/{len(picks)}] {e['orig_name']} -> samples/{idx:09d}", flush=True)
            rows.append(render_one(e, idx, args.out, workdir, scene, mode))
    finally:
        if tmp is not None:
            tmp.cleanup()

    build_task_json(args.out, mode)
    with (args.out / "index.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    print(f"\nrendered {len(rows)} samples -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
