#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
TASK_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TASK_ROOT))
from src.pipeline.pipeline import load_inventory, validate_packet

def main():
 p=argparse.ArgumentParser(); p.add_argument("--candidate-inventory",type=Path,required=True); p.add_argument("--gaze-root",type=Path,required=True); p.add_argument("--sample-root",type=Path,required=True); p.add_argument("--expected-commit"); p.add_argument("--output",type=Path); a=p.parse_args()
 commit=a.expected_commit or subprocess.run(["git","rev-parse","HEAD"],cwd=TASK_ROOT.parents[2],check=True,capture_output=True,text=True).stdout.strip()
 _,cs=load_inventory(a.candidate_inventory,a.gaze_root); by={c.sample_id:c for c in cs}; rows=[]
 for d in sorted(a.sample_root.iterdir()):
  if d.is_dir(): rows.append(validate_packet(d,by[d.name],commit))
 r={"schema_version":"task695-sample-audit/1","sample_count":len(rows),"results":rows,"status":"PASS"}
 if a.output: a.output.write_text(json.dumps(r,indent=2)+"\n")
 print(json.dumps(r,indent=2))
if __name__=="__main__": main()
