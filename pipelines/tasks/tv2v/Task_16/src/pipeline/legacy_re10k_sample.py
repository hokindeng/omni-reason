#!/usr/bin/env python3
"""RE10K -> Task_13 four-piece, recipe A (sparse real frames -> dense camera path).

INPUT  = N sparse frames sampled along the clip's real camera path (each held 1 s).
TARGET = the dense video of the full path (model synthesizes the in-between views).
Poses are given as conditioning (recorded per target frame in metadata.camera_trajectory),
so this is pure novel-view, not motion prediction. No static/arc pairing (RE10K = single
real-frame input mode; the pairing block is GSO-only).
"""
import subprocess, json, os, hashlib, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "video.mp4")
CLIP_TXT = os.path.join(HERE, "RealEstate10K/train/53857414accb7b44.txt")
CLIP = "train/53857414accb7b44"
YT = "https://www.youtube.com/watch?v=KKhUU8czPgI"
OUT = os.path.join(HERE, "..", "samples3", "RE10K_53857414accb7b44")
FPS = 10
HOLD = 10
N_VIEWS = 4
WIDTH = 640

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

# ---- parse clip txt: ts_us, fx, fy, cx, cy, 0, 0, pose(12) ----
rows = []
for ln in open(CLIP_TXT).read().splitlines()[1:]:
    p = ln.split()
    if len(p) < 19:
        continue
    rows.append({"ts": int(p[0]), "intr": [float(x) for x in p[1:5]],
                 "pose": [float(x) for x in p[7:19]]})
t0, t1 = rows[0]["ts"] / 1e6, rows[-1]["ts"] / 1e6
dur = t1 - t0
target_n = min(len(rows), max(20, round(dur * FPS)))     # ~real speed at 10 fps
# evenly pick target_n rows across the clip
idx = [round(i * (len(rows) - 1) / (target_n - 1)) for i in range(target_n)]
tgt_rows = [rows[i] for i in idx]
# N input frames = evenly spaced subset of the target sequence
in_pos = [round(i * (target_n - 1) / (N_VIEWS - 1)) for i in range(N_VIEWS)]

os.makedirs(OUT, exist_ok=True)
frames_dir = os.path.join(HERE, "frames"); os.makedirs(frames_dir, exist_ok=True)

def grab(ts_us, out_png):
    t = ts_us / 1e6
    subprocess.run(["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", VIDEO, "-frames:v", "1",
                    "-vf", f"scale={WIDTH}:-2", out_png], check=True, capture_output=True)

# extract every target frame at its real timestamp
for k, r in enumerate(tgt_rows):
    grab(r["ts"], os.path.join(frames_dir, f"t{k:04d}.png"))

def encode(seq_dir, out_mp4):
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(seq_dir, "%04d.png"),
                    "-vf", "format=yuv420p", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", "-movflags", "+faststart", out_mp4], check=True, capture_output=True)

# TARGET = dense path (all target frames, in order)
seqt = os.path.join(HERE, "seqt"); os.makedirs(seqt, exist_ok=True)
for k in range(target_n):
    os.system(f'cp "{frames_dir}/t{k:04d}.png" "{seqt}/{k:04d}.png"')
encode(seqt, os.path.join(OUT, "target_video.mp4"))

# INPUT = N sparse frames, each held HOLD
seqi = os.path.join(HERE, "seqi"); os.makedirs(seqi, exist_ok=True)
c = 0
for pos in in_pos:
    for _ in range(HOLD):
        os.system(f'cp "{frames_dir}/t{pos:04d}.png" "{seqi}/{c:04d}.png"'); c += 1
encode(seqi, os.path.join(OUT, "input_video.mp4"))

# ---- prompt (recipe A) ----
prompt = (f"You are given {N_VIEWS} still frames captured at sparse positions along a camera's "
          f"path as it moves through a real indoor scene (a property walk-through). The camera "
          f"pose of every output frame is provided. Generate the full dense video of the camera "
          f"travelling along that path, synthesizing the in-between viewpoints so the motion is "
          f"smooth and continuous. Keep the scene geometry, layout, materials and lighting "
          f"consistent, and plausibly reveal parts of the scene not visible in the sparse inputs. "
          f"Output {target_n} frames at {FPS} fps.")
open(os.path.join(OUT, "prompt.txt"), "w").write(prompt)

# get height from encoded target
import re
pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=width,height", "-of", "csv=p=0", os.path.join(OUT, "target_video.mp4")],
                    capture_output=True, text=True).stdout.strip()
W, H = [int(x) for x in pr.split(",")]

traj = []
for k, r in enumerate(tgt_rows):
    traj.append({"index": k, "timestamp_us": r["ts"], "is_input": k in in_pos,
                 "intrinsics_fx_fy_cx_cy": r["intr"], "pose_3x4_row_major": r["pose"]})

ts_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
meta = {
    "schema_version": "v2v-metadata/2.0",
    "task_id": "Task_13_novel_view_generation",
    "sample_id": "RE10K_53857414accb7b44",
    "pipeline_id": "winnie_task13_pipeline",
    "created_at": ts_iso,
    "generation_mode": "video_to_video",
    "transformation": {
        "kind": "novel_view_synthesis",
        "source": "RE10K_scene_path",
        "input_mode": "sparse_real_frames",
        "n_views": N_VIEWS,
        "input_frame_indices": in_pos,
        "target": "dense_camera_path",
        "target_frames": target_n,
        "fps": FPS,
        "resolution": [W, H],
        "note": ("recipe A: INPUT = N sparse frames along the real camera path; TARGET = the dense "
                 "path video; model synthesizes in-between views. Poses given (camera_trajectory) => "
                 "pure novel view, not motion prediction. No static/arc pairing (GSO-only)."),
    },
    "camera_trajectory": {
        "convention": ("RealEstate10K: intrinsics [fx,fy,cx,cy] normalized by width/height; "
                       "pose = 3x4 world-to-camera, row-major"),
        "frames": traj,
    },
    "video": {
        "num_frames_input": N_VIEWS * HOLD,
        "num_frames_target": target_n,
        "fps": FPS,
        "resolution": [W, H],
        "duration_input_s": round(N_VIEWS * HOLD / FPS, 3),
        "duration_target_s": round(target_n / FPS, 3),
        "source_media": "youtube_video_frames",
        "frame_source": "yt-dlp + timestamp seek (ffmpeg)",
    },
    "prompt": {"v2v_instruction": prompt},
    "domain": {
        "field": "indoor_scene",
        "kind": "moving_camera_real_video",
        "attributes": {"subtype": ["novel_view_synthesis", "scene_walkthrough"],
                       "scene": "real_estate_interior", "youtube_id": "KKhUU8czPgI"},
        "source": {"dataset": "RealEstate10K", "clip": CLIP},
    },
    "source_dataset": {
        "dataset": "RealEstate10K",
        "license": ("research use; frames sourced from YouTube (uploader copyright) — internal use OK, "
                    "requires review before any external release"),
        "origin": "Zhou et al., Google, 2018",
        "paper": ("Zhou et al., 'Stereo Magnification: Learning View Synthesis using Multiplane "
                  "Images', SIGGRAPH 2018 (arXiv:1805.09817)"),
        "raw_uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_13_novel_view_generation/RealEstate10K/RealEstate10K.tar.gz",
        "clip_txt": f"RealEstate10K/{CLIP}.txt",
        "youtube_url": YT,
    },
    "integrity": {
        "input_sha256": sha(os.path.join(OUT, "input_video.mp4")),
        "target_sha256": sha(os.path.join(OUT, "target_video.mp4")),
    },
    "provenance": {
        "engine": "v2v_taxonomy", "engine_version": "1.0.0", "pipeline_version": "v1.0.0",
        "extraction": {"tool": "yt-dlp 2026.07.04 + ffmpeg", "video_id": "KKhUU8czPgI"},
    },
}
json.dump(meta, open(os.path.join(OUT, "metadata.json"), "w"), indent=2)
print("RE10K sample built:", OUT)
print(f"  target_frames={target_n} ({dur:.2f}s real), N_input={N_VIEWS}, res={W}x{H}, input_idx={in_pos}")
