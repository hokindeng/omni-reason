#!/usr/bin/env python3
"""Assign final ids to the staged RE10K samples (continuing GSO's counter),
upload to S3, and emit the RE10K index lines. Idempotent: sorted clips ->
deterministic ids from START_ID, so re-running re-produces the same mapping."""
import os, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
STAGING = os.path.join(HERE, "re10k", "staging_re10k")
FINAL = "s3://__OMNI_TV2V_BUCKET__/final_v1/New_Tasks/Task_13_novel_view_generation/"
REGION = "us-east-2"
START_ID = 2060                      # GSO used 0..2059
OUT_INDEX = os.path.join(HERE, "index_re10k.jsonl")

clips = sorted(d for d in os.listdir(STAGING)
               if os.path.isdir(os.path.join(STAGING, d))
               and os.path.exists(os.path.join(STAGING, d, "metadata.json")))
print(f"RE10K finalize: {len(clips)} staged samples -> ids {START_ID}..{START_ID+len(clips)-1}", flush=True)

lines, counter = [], START_ID
for clip in clips:
    sdir = os.path.join(STAGING, clip)
    sid = f"{counter:09d}"
    mp = os.path.join(sdir, "metadata.json")
    m = json.load(open(mp)); m["sample_id"] = sid; json.dump(m, open(mp, "w"), indent=2)
    for fn in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
        subprocess.run(["aws", "s3", "cp", os.path.join(sdir, fn),
                        f"{FINAL}samples/{sid}/{fn}", "--region", REGION],
                       check=True, capture_output=True)
    lines.append(json.dumps({"sample_id": sid, "source": "RE10K", "clip": f"train/{clip}",
                             "input_mode": "sparse_real_frames", "n_views": m["transformation"]["n_views"]}))
    counter += 1
    if (counter - START_ID) % 20 == 0:
        print(f"  uploaded {counter-START_ID}/{len(clips)} (id up to {counter-1})", flush=True)
open(OUT_INDEX, "w").write("\n".join(lines) + "\n")
print(f"RE10K_FINALIZE_DONE uploaded={len(clips)} next_id={counter}", flush=True)
