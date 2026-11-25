#!/usr/bin/env python3
"""RE10K streaming batch -> local staging (final ids assigned later, after GSO).

Per clip: yt-dlp download -> extract frames at real timestamps -> build four-piece
(recipe A: sparse frames -> dense path) -> DELETE the video. Peak disk = 1 video
(~50MB) + staged samples (~1MB each). Resumable (skips DONE/FAILED). Deterministic
clip selection + N distribution (25:40:20:15), matching GSO.

Run:  nohup python3 re10k_batch.py > re10k_batch.log 2>&1 &
"""
import subprocess, json, os, hashlib, datetime, tarfile, shutil, time, collections

HERE = os.path.dirname(os.path.abspath(__file__))
TAR = os.path.join(HERE, "RE10K.tar.gz")
STAGING = os.path.join(HERE, "staging_re10k")
WORK = os.path.join(HERE, "work_re10k")
N_TARGET_CLIPS = 150            # ~1/3 dead -> aim ~100 successes
FPS, HOLD, WIDTH = 10, 10, 640
N_WEIGHTS = [(2, 0.25), (3, 0.40), (4, 0.20), (5, 0.15)]
os.makedirs(STAGING, exist_ok=True); os.makedirs(WORK, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pick_clips():
    with tarfile.open(TAR) as t:
        names = sorted(n for n in t.getnames()
                       if n.startswith("RealEstate10K/train/") and n.endswith(".txt"))
    return names[:N_TARGET_CLIPS]


def assign_n(clip_ids):
    ids = sorted(clip_ids); total = len(ids)
    counts = [round(total * w) for _, w in N_WEIGHTS]
    while sum(counts) < total: counts[1] += 1
    while sum(counts) > total: counts[1] -= 1
    nmap, i = {}, 0
    for (n, _), c in zip(N_WEIGHTS, counts):
        for cid in ids[i:i + c]: nmap[cid] = n
        i += c
    return nmap


def grab(video, ts_us, out_png):
    subprocess.run(["ffmpeg", "-y", "-ss", f"{ts_us/1e6:.3f}", "-i", video, "-frames:v", "1",
                    "-vf", f"scale={WIDTH}:-2", out_png], check=True, capture_output=True)


def encode(seq_dir, out_mp4):
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(seq_dir, "%04d.png"),
                    "-vf", "format=yuv420p", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", "-movflags", "+faststart", out_mp4], check=True, capture_output=True)


PROMPT = ("You are given {n} still frames captured at sparse positions along a camera's path "
          "as it moves through a real indoor scene (a property walk-through). The camera pose of "
          "every output frame is provided. Generate the full dense video of the camera travelling "
          "along that path, synthesizing the in-between viewpoints so the motion is smooth and "
          "continuous. Keep the scene geometry, layout, materials and lighting consistent, and "
          "plausibly reveal parts of the scene not visible in the sparse inputs. Output {tf} "
          "frames at {fps} fps.")


def build_clip(clip_txt, clip_id, youtube_url, n_views, out_dir):
    rows = []
    for ln in open(clip_txt).read().splitlines()[1:]:
        p = ln.split()
        if len(p) >= 19:
            rows.append({"ts": int(p[0]), "intr": [float(x) for x in p[1:5]],
                         "pose": [float(x) for x in p[7:19]]})
    if len(rows) < 12:
        raise RuntimeError("too few pose rows")
    t0, t1 = rows[0]["ts"] / 1e6, rows[-1]["ts"] / 1e6
    dur = t1 - t0
    target_n = min(len(rows), max(20, round(dur * FPS)))
    idx = [round(i * (len(rows) - 1) / (target_n - 1)) for i in range(target_n)]
    tgt_rows = [rows[i] for i in idx]
    in_pos = [round(i * (target_n - 1) / (n_views - 1)) for i in range(n_views)]

    vid = os.path.join(WORK, "vid.mp4")
    if os.path.exists(vid):
        os.remove(vid)
    subprocess.run(["yt-dlp", "--no-warnings", "-q", "-f", "bv[height<=720][ext=mp4]/bv[height<=720]",
                    "-o", vid, youtube_url], check=True, capture_output=True, timeout=180)

    fr = os.path.join(WORK, "fr"); shutil.rmtree(fr, ignore_errors=True); os.makedirs(fr)
    for k, r in enumerate(tgt_rows):
        grab(vid, r["ts"], os.path.join(fr, f"t{k:04d}.png"))

    os.makedirs(out_dir, exist_ok=True)
    seqt = os.path.join(WORK, "seqt"); shutil.rmtree(seqt, ignore_errors=True); os.makedirs(seqt)
    for k in range(target_n):
        os.link(os.path.join(fr, f"t{k:04d}.png"), os.path.join(seqt, f"{k:04d}.png"))
    encode(seqt, os.path.join(out_dir, "target_video.mp4"))
    seqi = os.path.join(WORK, "seqi"); shutil.rmtree(seqi, ignore_errors=True); os.makedirs(seqi)
    c = 0
    for pos in in_pos:
        for _ in range(HOLD):
            os.link(os.path.join(fr, f"t{pos:04d}.png"), os.path.join(seqi, f"{c:04d}.png")); c += 1
    encode(seqi, os.path.join(out_dir, "input_video.mp4"))

    prompt = PROMPT.format(n=n_views, tf=target_n, fps=FPS)
    open(os.path.join(out_dir, "prompt.txt"), "w").write(prompt)
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height", "-of", "csv=p=0", os.path.join(out_dir, "target_video.mp4")],
                        capture_output=True, text=True).stdout.strip()
    W, H = [int(x) for x in pr.split(",")]
    traj = [{"index": k, "timestamp_us": r["ts"], "is_input": k in in_pos,
             "intrinsics_fx_fy_cx_cy": r["intr"], "pose_3x4_row_major": r["pose"]}
            for k, r in enumerate(tgt_rows)]
    meta = {
        "schema_version": "v2v-metadata/2.0", "task_id": "Task_13_novel_view_generation",
        "sample_id": f"RE10K_{clip_id}", "pipeline_id": "winnie_task13_pipeline",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "generation_mode": "video_to_video",
        "transformation": {"kind": "novel_view_synthesis", "source": "RE10K_scene_path",
            "input_mode": "sparse_real_frames", "n_views": n_views, "input_frame_indices": in_pos,
            "target": "dense_camera_path", "target_frames": target_n, "fps": FPS, "resolution": [W, H],
            "note": "recipe A: sparse frames -> dense path; poses given (camera_trajectory) => novel view, not prediction."},
        "camera_trajectory": {"convention": "RealEstate10K: intrinsics [fx,fy,cx,cy] normalized; pose 3x4 world-to-camera row-major",
                              "frames": traj},
        "video": {"num_frames_input": n_views * HOLD, "num_frames_target": target_n, "fps": FPS,
                  "resolution": [W, H], "duration_input_s": round(n_views * HOLD / FPS, 3),
                  "duration_target_s": round(target_n / FPS, 3), "source_media": "youtube_video_frames",
                  "frame_source": "yt-dlp + timestamp seek (ffmpeg)"},
        "prompt": {"v2v_instruction": prompt},
        "domain": {"field": "indoor_scene", "kind": "moving_camera_real_video",
                   "attributes": {"subtype": ["novel_view_synthesis", "scene_walkthrough"],
                                  "youtube_id": youtube_url.split("=")[-1]},
                   "source": {"dataset": "RealEstate10K", "clip": f"train/{clip_id}"}},
        "source_dataset": {"dataset": "RealEstate10K",
            "license": "research use; YouTube-sourced frames (uploader copyright) -> internal only, requires review before external release",
            "origin": "Zhou et al., Google, 2018",
            "paper": "Zhou et al., 'Stereo Magnification', SIGGRAPH 2018 (arXiv:1805.09817)",
            "raw_uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_13_novel_view_generation/RealEstate10K/RealEstate10K.tar.gz",
            "clip_txt": f"RealEstate10K/train/{clip_id}.txt", "youtube_url": youtube_url},
        "integrity": {"input_sha256": sha(os.path.join(out_dir, "input_video.mp4")),
                      "target_sha256": sha(os.path.join(out_dir, "target_video.mp4"))},
        "provenance": {"engine": "v2v_taxonomy", "engine_version": "1.0.0", "pipeline_version": "v1.0.0",
                       "extraction": {"tool": "yt-dlp + ffmpeg", "video_id": youtube_url.split("=")[-1]}},
    }
    json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w"), indent=2)
    os.remove(vid)                      # stream-delete the video immediately


def main():
    members = pick_clips()
    clip_ids = [m.split("/")[-1][:-4] for m in members]
    nmap = assign_n(clip_ids)
    with tarfile.open(TAR) as t:        # extract just the chosen txts, one pass
        t.extractall(WORK, members=[t.getmember(m) for m in members])
    ok = fail = 0
    print(f"RE10K batch: {len(members)} clips selected, N dist {dict(sorted(collections.Counter(nmap.values()).items()))}", flush=True)
    for i, m in enumerate(members):
        cid = m.split("/")[-1][:-4]
        out = os.path.join(STAGING, cid)
        if os.path.exists(os.path.join(out, "metadata.json")) or os.path.exists(out + ".FAILED"):
            continue
        txt = os.path.join(WORK, m)
        url = open(txt).readline().strip()
        try:
            build_clip(txt, cid, url, nmap[cid], out)
            ok += 1
            if ok % 10 == 0:
                print(f"[{i+1}/{len(members)}] ok={ok} fail={fail} (last {cid} N={nmap[cid]})", flush=True)
        except Exception as e:
            shutil.rmtree(out, ignore_errors=True)
            open(out + ".FAILED", "w").write(str(e)[:300])
            fail += 1
            print(f"[{i+1}/{len(members)}] FAIL {cid}: {str(e)[:90]}", flush=True)
        time.sleep(2)                   # be gentle with YouTube
    print(f"RE10K_BATCH_DONE ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
