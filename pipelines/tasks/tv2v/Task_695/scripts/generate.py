#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

TASK_ROOT=Path(__file__).resolve().parents[1]
REPO=TASK_ROOT.parents[2]
sys.path.insert(0,str(TASK_ROOT))
from src.pipeline.pipeline import generate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate-inventory",type=Path,required=True)
    p.add_argument("--gaze-root",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--sample-index",type=int,action="append")
    g=p.add_mutually_exclusive_group(required=True); g.add_argument("--formal",action="store_true"); g.add_argument("--allow-dirty-local",action="store_true")
    p.add_argument("--audit-output",type=Path)
    a=p.parse_args(); r=generate(REPO,a.candidate_inventory,a.gaze_root,a.output_root,a.sample_index,a.formal)
    if a.audit_output: a.audit_output.parent.mkdir(parents=True,exist_ok=True); a.audit_output.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))
if __name__=="__main__": main()
