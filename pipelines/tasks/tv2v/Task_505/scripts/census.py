#!/usr/bin/env python3
import argparse,collections,hashlib,json,pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline.source import Sources,inspect_scene
from src.pipeline import config as C

p=argparse.ArgumentParser()
p.add_argument("--source-root",type=pathlib.Path,required=True)
p.add_argument("--output",type=pathlib.Path,required=True)
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
final=args.output/"census.jsonl";partial=args.output/"census.jsonl.partial"
if final.exists() or partial.exists():raise SystemExit("preserve existing census; use a new output directory")
sources=Sources(args.source_root)
reasons=collections.Counter();accepted=[];counts=collections.Counter()
with partial.open("x") as f:
 for sid in range(15000):
  a,b,identity=sources.scene(sid)
  row,_=inspect_scene(a,b)
  row["source_members"]=identity
  f.write(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n")
  counts["seen"]+=1
  if row["accepted"]:accepted.append(sid);counts["accepted"]+=1
  else:
   counts["excluded"]+=1
   for reason in row["reasons"]:reasons[reason.split(":")[0]]+=1
  if (sid+1)%1000==0:
   f.flush();print(json.dumps(dict(counts)),flush=True)
partial.rename(final)
summary={"schema":"task505-source-census/1","scope":"all 15000 official label-bearing scenes; videos not yet all decoded",
"config":{"pre_frames":C.PRE_FRAMES,"minimum_score":C.MIN_SCORE,"minimum_mask_area":C.MIN_MASK_AREA},
"counts":dict(counts),"exclusion_reasons":dict(reasons),
"accepted_scene_ids":accepted,"census_sha256":hashlib.sha256(final.read_bytes()).hexdigest(),
"source_inventory_sha256":hashlib.sha256((args.source_root/"2026-09-08_archive-inventory.json").read_bytes()).hexdigest(),
"formal_or_human_gate_pass":False}
(args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps({k:v for k,v in summary.items() if k!="accepted_scene_ids"}),flush=True)
