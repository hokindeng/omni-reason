#!/usr/bin/env python3
"""
Task_14 球追踪 · 批量 raw -> final_v1(两源:OTTG 乒乓 + TrackNet 网球)。

- 确定性 worklist:OTTG 各视频各回合切 ≤128 帧窗口,然后 TrackNet 各 clip 切 ≤128 帧窗口;
  worklist 顺序固定 -> sample_id = 全局序号(9 位,无空洞)。
- 渲一个传一个,断点续跑(已存在的 sample_id 跳过)。
- finalize:从 S3 已传的 metadata 重建 index.jsonl + 写 task.json。

用法(EC2, us-east-2):
  batch_task14.py run  <ottg_video_dir> <ottg_markup_dir> <tracknet_root> <s3_prefix> [--local DIR] [--limit N]
  batch_task14.py finalize <s3_prefix> [--local DIR]
  # s3_prefix 例:s3://__OMNI_TV2V_BUCKET__/final_v1/New_Tasks/Task_14_ball_tracking
需 .venv(Pillow)与 aws cli(S3 模式)。
"""
import sys, os, json, glob, argparse, subprocess, tempfile, shutil
from multiprocessing import Pool
from . import render as R

_MC = {}   # per-process markup cache

TASK_ID = "Task_14_ball_tracking"
MIN_WIN_OTTG = 60   # 原生帧(~0.5s @120fps)
MIN_WIN_TN   = 30   # 帧

def build_worklist(ottg_video_dir, ottg_markup_dir, tracknet_root):
    """返回 [job];job=('ottg',video,markup,f0,f1) 或 ('tracknet',clip_dir,start)。顺序确定。"""
    work = []
    step = round(R.SRC_FPS / R.OUT_FPS); W = R.MAX_OUT_FRAMES * step   # 512 原生帧/窗
    for markup in sorted(glob.glob(os.path.join(ottg_markup_dir, "*.zip"))):
        name = os.path.splitext(os.path.basename(markup))[0]
        video = os.path.join(ottg_video_dir, name + ".mp4")
        if not os.path.exists(video): continue
        pts, _ = R.load_markup(markup)
        for f0, f1 in R.find_rallies(pts):
            n = f0
            while n <= f1:
                e = min(f1, n + W - 1)
                if e - n + 1 >= MIN_WIN_OTTG: work.append(("ottg", video, markup, n, e))
                n = e + 1
    for clip in sorted(glob.glob(os.path.join(tracknet_root, "game*", "Clip*"))):
        if not os.path.exists(os.path.join(clip, "Label.csv")): continue
        nfr = len(R.load_tracknet(clip))
        s = 0
        while s < nfr:
            if nfr - s >= MIN_WIN_TN or s == 0: work.append(("tracknet", clip, s))
            s += R.MAX_OUT_FRAMES
    return work

def dst_exists(s3_prefix, local, sid):
    key = f"samples/{sid}/metadata.json"
    if local:
        return os.path.exists(os.path.join(local, key))
    r = subprocess.run(["aws","s3api","head-object","--bucket",_bkt(s3_prefix),
        "--key",f"{_pre(s3_prefix)}/{key}","--region","us-east-2"], capture_output=True)
    return r.returncode == 0

def put(s3_prefix, local, sid, outdir):
    if local:
        d = os.path.join(local, "samples", sid); os.makedirs(d, exist_ok=True)
        for f in os.listdir(outdir): shutil.copy(os.path.join(outdir,f), os.path.join(d,f))
    else:
        subprocess.run(["aws","s3","cp",outdir,f"{s3_prefix}/samples/{sid}/",
            "--recursive","--region","us-east-2","--only-show-errors"], check=True)

def _bkt(p): return p.split("/")[2]
def _pre(p): return "/".join(p.split("/")[3:])

def render_job(job, sid, outdir, mcache):
    kind = job[0]
    if kind == "ottg":
        _, video, markup, f0, f1 = job
        if markup not in mcache: mcache[markup] = R.load_markup(markup)
        pts, ev = mcache[markup]
        return R.render_rally(video, os.path.basename(video), pts, ev, f0, f1, sid, outdir)
    else:
        _, clip, start = job
        name = "/".join(clip.replace("\\","/").split("/")[-2:])
        return R.render_tracknet(clip, name, sid, outdir, start=start)

_CFG = {}
def _init(s3, local):
    _CFG["s3"] = s3; _CFG["local"] = local
def _worker(t):
    i, job = t
    sid = f"{i:09d}"
    if dst_exists(_CFG["s3"], _CFG["local"], sid):
        return ("skip", sid)
    tmp = tempfile.mkdtemp()
    try:
        render_job(job, sid, tmp, _MC)
        put(_CFG["s3"], _CFG["local"], sid, tmp)
        return ("ok", sid)
    except Exception as e:
        return ("fail", f"{sid} {job[:2]}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def run(a):
    work = build_worklist(a.ottg_video_dir, a.ottg_markup_dir, a.tracknet_root)
    if a.limit: work = work[:a.limit]
    print(f"worklist: {len(work)} samples "
          f"(ottg={sum(1 for w in work if w[0]=='ottg')}, tracknet={sum(1 for w in work if w[0]=='tracknet')})",
          flush=True)
    _CFG["s3"] = a.s3_prefix; _CFG["local"] = a.local
    tasks = list(enumerate(work)); ok=skip=fail=0
    with Pool(a.workers, initializer=_init, initargs=(a.s3_prefix, a.local)) as pool:
        for n,(st,msg) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
            if st=="ok": ok+=1
            elif st=="skip": skip+=1
            else: fail+=1; print(f"  !! {msg}", flush=True)
            if n % 25 == 0 or n == len(tasks):
                print(f"  [{n}/{len(tasks)}] ok={ok} skip={skip} fail={fail}", flush=True)
    print(f"RENDER DONE: ok={ok} skip={skip} fail={fail} / {len(work)}", flush=True)
    finalize(a)

def finalize(a):
    """从已传 metadata 重建 index.jsonl + 写 task.json。"""
    # 收集所有 sample metadata
    if a.local:
        metas = sorted(glob.glob(os.path.join(a.local,"samples","*","metadata.json")))
        read = lambda p: json.load(open(p))
    else:
        out = subprocess.run(["aws","s3api","list-objects-v2","--bucket",_bkt(a.s3_prefix),
            "--prefix",f"{_pre(a.s3_prefix)}/samples/","--region","us-east-2",
            "--query","Contents[?ends_with(Key,`metadata.json`)].Key","--output","text"],
            capture_output=True, text=True)
        metas = sorted(out.stdout.split())
        def read(k):
            r = subprocess.run(["aws","s3","cp",f"s3://{_bkt(a.s3_prefix)}/{k}","-","--region","us-east-2"],
                capture_output=True, text=True); return json.loads(r.stdout)
    lines = []
    for m in metas:
        md = read(m); sid = md["sample_id"]; sport = md["domain"]["attributes"]["sport"]
        ds = md["domain"]["source"]["dataset"]
        lines.append(json.dumps({
            "task_id": TASK_ID, "sample_id": sid,
            "input":  f"{TASK_ID}/samples/{sid}/input_video.mp4",
            "target": f"{TASK_ID}/samples/{sid}/target_video.mp4",
            "annotation_type": "ball_localization_overlay", "source_media": "video",
            "domain": f"video_understanding/ball_tracking/{ds}/{sport}",
            "instruction": md["prompt"]["v2v_instruction"],
        }, ensure_ascii=False))
    task = {
        "schema_version":"v2v-task/1.0","task_id":TASK_ID,
        "title":"Task_14 Ball Tracking",
        "generation_mode":"video_to_video",
        "transformation":{"kind":"ball_localization_overlay",
            "overlay":"target = input video with the ball marked each frame by a red circle at its position; no circle when the ball is occluded/not visible",
            "input":"a fixed/broadcast-camera sports video clip","target":"same clip, ball circled per frame"},
        "input":{"content":"table-tennis (OTTG, fixed camera) or tennis (TrackNet, broadcast) rally video","frame_source":"video"},
        "instruction_subject":"sports ball tracking",
        "instruction":"Track the ball: produce a copy of the video in which the ball is marked in every frame with a red circle at its current position; draw no circle when the ball is occluded or not visible; keep everything else identical.",
        "label_space":[{"phrase":"ball","marker":"red circle"}],
        "domain":{"field":"video_understanding","attributes":{"subtype":["ball_tracking","object_localization"],"sports":["table_tennis","tennis"]}},
        "note":"Overlay task (precedent: Task_6). Per-frame ball (x,y) ground truth in each sample's metadata.transformation.ball_track. Ball annotations are sparse where the ball is occluded (OTTG ~56% frames marked, TrackNet ~89%); those frames carry no circle. SportVU dropped (non-video coordinate logs).",
        "sources":[
            {"dataset":"OpenTTGames (OSAI TTNet)","kind":"table tennis, fixed camera 1920x1080@120fps, ball_markup.json","license":"CC BY-NC-SA 4.0",
             "paper":"Voeikov et al., 'TTNet', CVPRW 2020"},
            {"dataset":"TrackNet (tennis)","kind":"tennis broadcast, 1280x720 image sequences + Label.csv","license":"unspecified (requires review)",
             "paper":"Huang et al., 'TrackNet', 2019"}],
        "raw_source":"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_14_ball_tracking/",
        "report":"__OMNI_REPORT_BASE_URL__/Task_14_ball_tracking_dataset_report.html",
        "provenance":{"engine":"v2v_taxonomy","engine_version":"1.0.0","pipeline_version":"v1.0.0"},
        "sample_count": len(lines),
    }
    tmp = tempfile.mkdtemp()
    ij = os.path.join(tmp,"index.jsonl"); tj = os.path.join(tmp,"task.json")
    open(ij,"w").write("\n".join(lines)+"\n"); json.dump(task, open(tj,"w"), indent=2, ensure_ascii=False)
    if a.local:
        shutil.copy(ij, os.path.join(a.local,"index.jsonl")); shutil.copy(tj, os.path.join(a.local,"task.json"))
    else:
        subprocess.run(["aws","s3","cp",ij,f"{a.s3_prefix}/index.jsonl","--region","us-east-2","--only-show-errors"],check=True)
        subprocess.run(["aws","s3","cp",tj,f"{a.s3_prefix}/task.json","--region","us-east-2","--only-show-errors"],check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"FINALIZE DONE: {len(lines)} samples -> index.jsonl + task.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("ottg_video_dir"); r.add_argument("ottg_markup_dir")
    r.add_argument("tracknet_root"); r.add_argument("s3_prefix")
    r.add_argument("--local", default=None); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("finalize")
    f.add_argument("s3_prefix"); f.add_argument("--local", default=None)
    a = ap.parse_args()
    if a.cmd == "run": run(a)
    else: finalize(a)
