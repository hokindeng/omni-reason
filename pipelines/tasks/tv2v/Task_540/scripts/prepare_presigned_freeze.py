#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, sys, subprocess
import boto3

REVISION = "d8a63bd22989c80b5734ec2bb989f4e1b61a5807"
BASE = f"https://huggingface.co/datasets/nkp37/OpenVid-1M/resolve/{REVISION}"

def split_for(name):
    bucket = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % 1000
    return "train" if bucket < 800 else "validation" if bucket < 900 else "test"

index = json.loads(subprocess.check_output(["curl", "-L", "--fail", "--silent", f"{BASE}/OpenVidHD/OpenVidHD.json"]))
selected, counts = [], {"train": 0, "validation": 0, "test": 0}
for group in index:
    for part, names in group.items():
        for name in names:
            split = split_for(name)
            if counts[split] >= 4:
                continue
            selected.append({"video": name, "part": part, "split": split,
                             "filename_sha256": hashlib.sha256(name.encode()).hexdigest()})
            counts[split] += 1
            if all(v == 4 for v in counts.values()):
                break
        if all(v == 4 for v in counts.values()):
            break
    if all(v == 4 for v in counts.values()):
        break
if len(selected) != 12:
    raise SystemExit(f"selection failed: {counts}")

bucket, prefix, region = "__OMNI_TV2V_BUCKET__", "_staging/task540-source-freeze-20260921", "us-east-2"
s3 = boto3.client("s3", region_name=region)
upload = {"source-freeze.json": s3.generate_presigned_url("put_object", Params={"Bucket": bucket, "Key": f"{prefix}/source-freeze.json", "ContentType": "application/json"}, ExpiresIn=86400)}
for item in selected:
    rel = f"sources/{item['split']}/{item['video']}"
    upload[rel] = s3.generate_presigned_url("put_object", Params={"Bucket": bucket, "Key": f"{prefix}/{rel}", "ContentType": "video/mp4"}, ExpiresIn=86400)
print(json.dumps({"selected": selected, "upload_map": upload}, indent=2))
