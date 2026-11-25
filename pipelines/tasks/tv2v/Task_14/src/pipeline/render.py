#!/usr/bin/env python3
"""
Task_14 Ball Tracking — raw -> final V2V renderer (OpenTTGames).

叠加型(overlay,先例 Task_6)。一个 sample = 一个回合(rally)。
  INPUT  = 原始比赛视频片段(几秒)。
  TARGET = 同一片段,每帧把球用红圈标出;球被遮挡/未标注的帧不画圈。
模型学:在画面里找到并标出那颗球(定位/追踪)。逐帧球坐标来自 OTTG ball_markup.json。

用法:
  render_task14.py rallies <markup.zip>                                  # dry-run:打印检测到的回合
  render_task14.py sample  <video.mp4> <markup.zip> <outdir> [--n N]     # 渲前 N 个回合到 outdir
需在本目录 .venv(含 Pillow):  .venv/bin/python render_task14.py ...
"""
import sys, os, json, zipfile, subprocess, hashlib, tempfile, shutil, argparse, glob
from PIL import Image, ImageDraw

OUT_FPS   = int(os.environ.get("OUT_FPS", 30))   # 追踪看清球即可;30fps 一个回合 ~几秒,正常长度
OUT_W     = 640
SRC_FPS   = 120
RALLY_GAP = 150         # 原生帧;相邻球标注间隔 < 此值视为同一回合(~1.25s)
MIN_RALLY_FRAMES = 40   # 原生帧;太短的回合(<0.33s)丢弃
MAX_OUT_FRAMES  = 128    # 输出帧上限(指南约定 <=128);超长回合截断到此
CIRCLE_R  = 14          # 640 宽画面里的圈半径(px)
CIRCLE_W  = 3

def load_markup(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        ball = json.loads(z.read('ball_markup.json'))
        ev   = json.loads(z.read('events_markup.json')) if 'events_markup.json' in z.namelist() else {}
    pts = {int(k): (v['x'], v['y']) for k, v in ball.items() if v.get('x', -1) >= 0 and v.get('y', -1) >= 0}
    return pts, {int(k): v for k, v in ev.items()}

def find_rallies(pts):
    """把稀疏的球标注帧聚成回合 [(f0,f1)];回合内含多杆来回。"""
    frames = sorted(pts)
    if not frames: return []
    rallies, start, prev = [], frames[0], frames[0]
    for f in frames[1:]:
        if f - prev > RALLY_GAP:
            if prev - start + 1 >= MIN_RALLY_FRAMES: rallies.append((start, prev))
            start = f
        prev = f
    if prev - start + 1 >= MIN_RALLY_FRAMES: rallies.append((start, prev))
    return rallies

def extract_frames(video, f0, f1, tmpdir):
    """抽原生帧 [f0..f1] 为 PNG(宽 OUT_W)。返回按原生顺序排序的 PNG 路径列表
    (第 j 个 = 原生帧 f0+j)。"""
    t0, t1 = f0 / SRC_FPS, (f1 + 1) / SRC_FPS
    seek, end = max(0.0, t0 - 1.0), t1 + 0.3
    vf = f"select='between(t,{t0:.6f},{t1:.6f})',scale={OUT_W}:-2"
    subprocess.run(["ffmpeg","-y","-loglevel","error","-copyts","-ss",f"{seek:.4f}",
        "-to",f"{end:.4f}","-i",video,"-vf",vf,"-fps_mode","passthrough",
        os.path.join(tmpdir,"f%06d.png")], check=True)
    return sorted(glob.glob(os.path.join(tmpdir,"f*.png")))

def encode(seq_dir, pattern, out_mp4):
    subprocess.run(["ffmpeg","-y","-loglevel","error","-framerate",str(OUT_FPS),
        "-i",os.path.join(seq_dir,pattern),"-c:v","libx264","-pix_fmt","yuv420p",out_mp4], check=True)

def nframes(mp4):
    out = subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",mp4],capture_output=True,text=True).stdout.strip()
    return int(out) if out.isdigit() else 0

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def render_rally(video, src_name, pts, events, f0, f1, sample_id, outdir):
    os.makedirs(outdir, exist_ok=True)
    tmp = tempfile.mkdtemp()
    try:
        step = max(1, round(SRC_FPS / OUT_FPS))
        f1_cap = min(f1, f0 + MAX_OUT_FRAMES*step - 1)     # 只抽会用到的原生帧
        pngs = extract_frames(video, f0, f1_cap, tmp)      # pngs[j] <-> 原生帧 f0+j
        scale = OUT_W / 1920.0
        sel = list(range(0, len(pngs), step))[:MAX_OUT_FRAMES]  # 选中的相对帧号 j
        indir = os.path.join(tmp,"in"); tgdir = os.path.join(tmp,"tg")
        os.makedirs(indir); os.makedirs(tgdir)
        track = []
        for oi, j in enumerate(sel):
            src_png = pngs[j]
            # INPUT: 原样
            shutil.copy(src_png, os.path.join(indir, f"i{oi:06d}.png"))
            # TARGET: 有标注则画圈
            native = f0 + j
            im = Image.open(src_png).convert("RGB"); dr = ImageDraw.Draw(im)
            if native in pts:
                x, y = pts[native]; cx, cy = x*scale, y*scale
                dr.ellipse([cx-CIRCLE_R, cy-CIRCLE_R, cx+CIRCLE_R, cy+CIRCLE_R],
                           outline=(237,28,36), width=CIRCLE_W)
                track.append([x, y])
            else:
                track.append(None)
            im.save(os.path.join(tgdir, f"t{oi:06d}.png"))
        inp = os.path.join(outdir,"input_video.mp4"); tgt = os.path.join(outdir,"target_video.mp4")
        encode(indir,"i%06d.png",inp); encode(tgdir,"t%06d.png",tgt)
        ni, nt = nframes(inp), nframes(tgt)
        n_marked = sum(1 for t in track if t)
        prompt = (
            "This is a fixed-camera video of a table-tennis rally. Track the ball: produce a copy of the "
            "video in which the ball is marked in every frame with a red circle drawn at its current "
            "position. When the ball is occluded, off-screen, or otherwise not visible, draw no circle. "
            "Keep everything else in the frame identical to the input — same camera, scene, players and "
            "timing — and add only the ball marker."
        )
        open(os.path.join(outdir,"prompt.txt"),"w").write(prompt)
        meta = {
            "schema_version":"v2v-metadata/2.0",
            "task_id":"Task_14_ball_tracking",
            "sample_id": sample_id,
            "pipeline_id":"Task_14_ball_tracking",
            "created_at": None,
            "generation_mode":"video_to_video",
            "transformation":{
                "kind":"ball_localization_overlay",
                "overlay":"target = input video with the ball circled each frame (no time shift; frame-aligned)",
                "marker":{"shape":"circle","color_rgb":[237,28,36],"radius_px":CIRCLE_R,"stroke_px":CIRCLE_W,
                          "drawn_when":"ball annotated/visible","absent_when":"occluded or unlabeled -> no circle"},
                "rally":{"native_frame_start":f0,"native_frame_end":f1,
                    "frames_marked":n_marked,"frames_total":ni,
                    "note":"one rally = ball-annotation frames grouped with gap < %d native frames" % RALLY_GAP},
                "ball_track":{
                    "note":"per output-frame ball pixel (x,y) ground truth from OTTG ball_markup.json; null = no circle drawn (occluded/unlabeled)",
                    "coord_space":"pixels in source 1920x1080 (marker rescaled to 640-wide output)",
                    "per_frame": track
                }
            },
            "video":{"num_frames_input":ni,"num_frames_target":nt,"fps":OUT_FPS,
                "resolution":[OUT_W, round(OUT_W*1080/1920)],
                "duration_s":round(ni/OUT_FPS,3),"source_media":"video","frame_source":"video"},
            "prompt":{"v2v_instruction":prompt},
            "label_space":[{"phrase":"ball","marker":"red circle"}],
            "domain":{"field":"video_understanding","kind":"fixed_camera_real_video",
                "attributes":{"subtype":["ball_tracking","object_localization","table_tennis"],"sport":"table_tennis"},
                "source":{"dataset":"OpenTTGames","clip":src_name}},
            "source_dataset":{"dataset":"OpenTTGames (OSAI TTNet)","license":"CC BY-NC-SA 4.0",
                "origin":"Voeikov et al., 'TTNet: Real-time temporal and spatial video analysis of table tennis', CVPRW 2020",
                "url":"https://lab.osai.ai/"},
            "integrity":{"input_sha256":sha256(inp),"target_sha256":sha256(tgt)},
            "provenance":{"engine":"v2v_taxonomy","engine_version":"1.0.0","pipeline_version":"v0.1.0-sample"}
        }
        json.dump(meta, open(os.path.join(outdir,"metadata.json"),"w"), indent=2, ensure_ascii=False)
        return {"sample_id":sample_id,"rally":[f0,f1],"frames":ni,"marked":n_marked,"dur_s":round(ni/OUT_FPS,2)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

# ---------- TrackNet (网球:jpg 图序列 + Label.csv) ----------
TN_FPS = 25    # 广播抽帧,按常见帧率组装(整段即真实,不降采样)
TN_W   = 1280  # TrackNet 原始宽

def load_tracknet(clip_dir):
    """读一个 clip:返回 [(jpg_path, (x,y) or None)],按帧顺序;vis=0 或无坐标 -> None。"""
    import csv
    rows = list(csv.reader(open(os.path.join(clip_dir,'Label.csv'))))
    frames = []
    for r in rows[1:]:
        if len(r) < 4: continue
        fn, vis, x, y = r[0], r[1], r[2], r[3]
        p = os.path.join(clip_dir, fn)
        if not os.path.exists(p): continue
        xy = None
        if vis == '1' and x not in ('','-1') and int(x) >= 0:
            xy = (int(x), int(y))
        frames.append((p, xy))
    return frames

def render_tracknet(clip_dir, clip_name, sample_id, outdir, start=0):
    os.makedirs(outdir, exist_ok=True)
    tmp = tempfile.mkdtemp()
    try:
        frames = load_tracknet(clip_dir)[start:start+MAX_OUT_FRAMES]
        scale = OUT_W / TN_W
        indir = os.path.join(tmp,"in"); tgdir = os.path.join(tmp,"tg")
        os.makedirs(indir); os.makedirs(tgdir)
        track = []
        for oi,(jpg,xy) in enumerate(frames):
            im = Image.open(jpg).convert("RGB")
            im = im.resize((OUT_W, round(OUT_W*im.height/im.width)))
            im.save(os.path.join(indir, f"i{oi:06d}.png"))            # INPUT 原样(缩到 640)
            dr = ImageDraw.Draw(im)
            if xy:
                cx, cy = xy[0]*scale, xy[1]*scale
                dr.ellipse([cx-CIRCLE_R,cy-CIRCLE_R,cx+CIRCLE_R,cy+CIRCLE_R],
                           outline=(237,28,36), width=CIRCLE_W)
                track.append(list(xy))
            else:
                track.append(None)
            im.save(os.path.join(tgdir, f"t{oi:06d}.png"))
        inp = os.path.join(outdir,"input_video.mp4"); tgt = os.path.join(outdir,"target_video.mp4")
        global OUT_FPS; _save=OUT_FPS; OUT_FPS=TN_FPS
        encode(indir,"i%06d.png",inp); encode(tgdir,"t%06d.png",tgt); OUT_FPS=_save
        ni, nt = nframes(inp), nframes(tgt); n_marked = sum(1 for t in track if t)
        prompt = (
            "This is a broadcast video of a tennis rally. Track the ball: produce a copy of the video in "
            "which the ball is marked in every frame with a red circle drawn at its current position. When "
            "the ball is occluded, off-screen, or not visible, draw no circle. Keep everything else in the "
            "frame identical to the input, and add only the ball marker."
        )
        open(os.path.join(outdir,"prompt.txt"),"w").write(prompt)
        meta = {
            "schema_version":"v2v-metadata/2.0","task_id":"Task_14_ball_tracking","sample_id":sample_id,
            "pipeline_id":"Task_14_ball_tracking","created_at":None,"generation_mode":"video_to_video",
            "transformation":{"kind":"ball_localization_overlay",
                "overlay":"target = input video with the ball circled each frame (frame-aligned)",
                "marker":{"shape":"circle","color_rgb":[237,28,36],"radius_px":CIRCLE_R,"stroke_px":CIRCLE_W,
                          "drawn_when":"ball visible (Label.csv visibility=1)","absent_when":"occluded/not visible -> no circle"},
                "clip":{"name":clip_name,"frames_marked":n_marked,"frames_total":ni,
                        "note":"one TrackNet clip = one continuous broadcast rally shot"},
                "ball_track":{"note":"per output-frame ball pixel (x,y) from TrackNet Label.csv; null = not visible",
                    "coord_space":"pixels in source 1280x720 (marker rescaled to 640-wide output)","per_frame":track}},
            "video":{"num_frames_input":ni,"num_frames_target":nt,"fps":TN_FPS,
                "resolution":[OUT_W, round(OUT_W*720/1280)],"duration_s":round(ni/TN_FPS,3),
                "source_media":"image_sequence","frame_source":"video_frames"},
            "prompt":{"v2v_instruction":prompt},
            "label_space":[{"phrase":"ball","marker":"red circle"}],
            "domain":{"field":"video_understanding","kind":"broadcast_video",
                "attributes":{"subtype":["ball_tracking","object_localization","tennis"],"sport":"tennis"},
                "source":{"dataset":"TrackNet","clip":clip_name}},
            "source_dataset":{"dataset":"TrackNet (tennis)","license":"unspecified (requires review)",
                "origin":"Huang et al., 'TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports', 2019",
                "url":"https://nol.cs.nctu.edu.tw:234/open-source/TrackNet"},
            "integrity":{"input_sha256":sha256(inp),"target_sha256":sha256(tgt)},
            "provenance":{"engine":"v2v_taxonomy","engine_version":"1.0.0","pipeline_version":"v0.1.0-sample"}
        }
        json.dump(meta, open(os.path.join(outdir,"metadata.json"),"w"), indent=2, ensure_ascii=False)
        return {"sample_id":sample_id,"clip":clip_name,"frames":ni,"marked":n_marked,"dur_s":round(ni/TN_FPS,2)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rallies","sample","tennis"])
    ap.add_argument("a"); ap.add_argument("b", nargs="?"); ap.add_argument("c", nargs="?")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.mode == "rallies":
        pts, ev = load_markup(args.a)
        rl = find_rallies(pts)
        print(f"tracked pts={len(pts)}  rallies>= {MIN_RALLY_FRAMES}f: {len(rl)}")
        for i,(f0,f1) in enumerate(rl):
            marked = sum(1 for f in range(f0,f1+1) if f in pts)
            print(f"  [{i}] {f0}..{f1}  {f1-f0+1}f ({(f1-f0+1)/SRC_FPS:.1f}s)  ball-marked frames={marked}")
        return
    if args.mode == "tennis":
        # a = Dataset 根(含 gameN/ClipM), b = outbase ; 取前 --n 个 clip
        root, outbase = args.a, args.b
        clips = sorted(glob.glob(os.path.join(root,"game*","Clip*")))
        clips = [c for c in clips if os.path.exists(os.path.join(c,"Label.csv"))][:args.n]
        print("picked tennis clips:", [os.path.relpath(c,root) for c in clips])
        for i,c in enumerate(clips):
            r = render_tracknet(c, os.path.relpath(c,root), f"{i:09d}", os.path.join(outbase,f"{i:09d}"))
            print("  rendered", r)
        return
    video, markup, outbase = args.a, args.b, args.c
    pts, events = load_markup(markup)
    rl = find_rallies(pts)
    # 选球标注最密的回合做样品(看着最饱满)
    scored = sorted(rl, key=lambda fr: -sum(1 for f in range(fr[0],fr[1]+1) if f in pts))
    picks = scored[:args.n]
    print("picked rallies:", picks)
    for i,(f0,f1) in enumerate(picks):
        r = render_rally(video, os.path.basename(video), pts, events, f0, f1, f"{i:09d}",
                         os.path.join(outbase, f"{i:09d}"))
        print("  rendered", r)

if __name__ == "__main__":
    main()
