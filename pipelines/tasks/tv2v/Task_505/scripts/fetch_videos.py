#!/usr/bin/env python3
import argparse,hashlib,json,pathlib,sys,zipfile
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline.http_source import RemoteZip
p=argparse.ArgumentParser()
p.add_argument("--selection",type=pathlib.Path,required=True)
p.add_argument("--output",type=pathlib.Path,required=True)
args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
ids=json.loads(args.selection.read_text())["scene_ids"]
if len(ids)!=len(set(ids)) or not all(type(i)is int and 0<=i<15000 for i in ids):raise ValueError("invalid scene IDs")
archives={};records=[]
for sid in ids:
    split="train" if sid<10000 else "validation"
    if split not in archives:
        url=f"https://data.csail.mit.edu/clevrer/videos/{split}/video_{split}.zip"
        remote=RemoteZip(url);z=zipfile.ZipFile(remote);archives[split]=(remote,z)
    remote,z=archives[split];base=f"video_{sid:05d}.mp4"
    names=[n for n in z.namelist() if pathlib.PurePosixPath(n).name==base]
    if len(names)!=1:raise ValueError("video member pairing")
    data=z.read(names[0]);dest=args.output/base
    if dest.exists():
        if dest.read_bytes()!=data:raise ValueError("existing source differs")
    else:
        with dest.open("xb") as f:f.write(data)
    record={"scene_id":sid,"url":remote.url,"member":names[0],"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
    records.append(record);print(json.dumps(record),flush=True)
dest=args.output/"source-video-members.json";blob=json.dumps(records,indent=2)+"\n"
if dest.exists():
    if dest.read_text()!=blob:raise ValueError("source manifest collision")
else:
    with dest.open("x") as f:f.write(blob)
print("RANGE_BYTES",{k:v[0].transferred for k,v in archives.items()},flush=True)
