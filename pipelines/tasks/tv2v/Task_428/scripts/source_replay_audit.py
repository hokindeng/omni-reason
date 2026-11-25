#!/usr/bin/env python3
"""Run in a separately installed UNPATCHED pinned engine and compare source pixels."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from procgen import ProcgenGym3Env
from pilot import action_program
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    commit=subprocess.check_output(['git','-C',str(a.source_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(a.source_root),'status','--porcelain'],text=True).strip()
    if commit!='37b521dbb530f0734fd82f72d921f5e0e715c0d1' or dirty:raise ValueError('Baseline engine must be a clean pinned source checkout')
    selected=json.loads((ROOT/'configs/2026-09-11_review-candidates.json').read_text())['selected'];results=[]
    for item in selected:
        key=item['candidate_id'];native=json.loads((a.candidate_root/key/'pilot.json').read_text());game=native['game'];level=native['level_seed'];seed=native['action_seed'];start=native['start']
        actions=action_program(seed^0x428A,23,game)+action_program(seed^0x428B,300,game)
        env=ProcgenGym3Env(num=1,env_name=game,num_levels=1,start_level=level,rand_seed=level^0x15555,num_threads=0,distribution_mode='hard',use_backgrounds=True,center_agent=True,render_mode='rgb_array')
        hashes=[]
        try:
            for index in range(start+81):
                if index:env.act(np.array([actions[index-1]],dtype=np.int32))
                _,_,first=env.observe()
                if index>start and bool(first[0]):raise ValueError('Unexpected reset inside the baseline window')
                if index<start:continue
                pixels=np.asarray(env.get_info()[0]['rgb'],dtype=np.uint8)
                h=hashlib.sha256(pixels.tobytes()).hexdigest();s=hashlib.sha256(env.get_state()[0]).hexdigest()
                expected=native['records'][index-start]
                if h!=expected['source_frame_sha256'] or s!=expected['state_sha256']:raise ValueError('Unpatched source mismatch: '+key+' frame '+str(index))
                hashes.append(h)
        finally:env.close()
        results.append({'candidate_id':key,'status':'PASS','frames':len(hashes),'native_source_pixel_sha256':hashes});print(json.dumps({'candidate_id':key,'frames':len(hashes),'status':'PASS'}),flush=True)
    a.output.write_text(json.dumps({'schema':'task428-unpatched-source-replay/1','upstream_revision':commit,'clean_upstream_source':True,'formal_gate_b':False,'results':results},indent=2)+'\n')

if __name__=='__main__':main()
