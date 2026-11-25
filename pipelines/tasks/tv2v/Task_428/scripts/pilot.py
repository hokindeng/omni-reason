#!/usr/bin/env python3
"""Bounded native-render diagnostics, never formal Gate B evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from window_policy import reset_inside_window
sys.path.insert(0,str(ROOT/'archive/2026-09/continuation-v0.4'))
from src.generator.rle import action_program
from src.generator.config import candidate_for_index, validation_candidate_indices, GAMES

def encode(frames,path):
    subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','512x512','-framerate','15','-i','-','-an','-c:v','libx264','-preset','medium','-crf','10','-pix_fmt','yuv420p','-g','1','-bf','0','-threads','1','-map_metadata','-1','-movflags','+faststart','-n',str(path)],input=np.stack(frames).tobytes(),check=True)

def obs(env):
    reward,_,first=env.observe();info=dict(env.get_info()[0]);frame=np.asarray(info.pop('rgb'),dtype=np.uint8).copy()
    assert frame.shape==(512,512,3)
    return frame,float(reward[0]),bool(first[0]),json.dumps(info,sort_keys=True,default=lambda v:v.tolist())

def render(game,trial,domain,output,start=0):
    from procgen import ProcgenGym3Env
    if output.exists(): raise FileExistsError(output)
    gi=GAMES.index(game);candidate=candidate_for_index(validation_candidate_indices()[gi])
    level=candidate.level_seed_base+trial*97;seed=candidate.action_seed_base+trial*193
    actions=action_program(seed^0x428A,23,game)+action_program(seed^0x428B,300,game)
    def make(d,audit=False):
        return ProcgenGym3Env(num=1,env_name=game,num_levels=1,start_level=level,rand_seed=level^0x15555,num_threads=0,distribution_mode='hard',use_backgrounds=True,center_agent=True,render_mode='rgb_array',render_domain=d,entity_audit=audit)
    source,target,sa,ta=make(0),make(domain),make(0,True),make(domain,True)
    sources=[];targets=[];records=[];began=time.monotonic();episode_start=0;window_info=None
    try:
        for index in range(start+81):
            if index:
                vector=np.array([actions[index-1]],dtype=np.int32);source.act(vector);target.act(vector)
            sf,sr,sd,si=obs(source);tf,tr,td,ti=obs(target)
            state=source.get_state()[0]
            assert state==target.get_state()[0] and (sr,sd,si)==(tr,td,ti),'state/reward/reset/info drift'
            if sd: episode_start=index
            # A reset BEFORE the selected clip is not a reset IN that clip.
            # Keep the original trial/action program, but bind the actual episode.
            if reset_inside_window(index,start,sd): raise ValueError(f'reset inside window at {index}')
            if index<start: continue
            if index==start: window_info=json.loads(si)
            sa.set_state([state]);ta.set_state([state]);sg=obs(sa)[0];tg=obs(ta)[0]
            assert np.array_equal(sg,tg),'entity audit drift'
            assert state==source.get_state()[0]==target.get_state()[0],'render state mutation'
            assert np.any(sg),'empty entity audit'
            sl=sf.astype(np.float32)@np.array([.2126,.7152,.0722])/255;tl=tf.astype(np.float32)@np.array([.2126,.7152,.0722])/255
            records.append({'frame':index,'state_sha256':hashlib.sha256(state).hexdigest(),'entity_sha256':hashlib.sha256(sg.tobytes()).hexdigest(),'source_frame_sha256':hashlib.sha256(sf.tobytes()).hexdigest(),'target_frame_sha256':hashlib.sha256(tf.tobytes()).hexdigest(),'source_luma':[float(sl.mean()),float(np.percentile(sl,95)),float(np.percentile(sl,95)-np.percentile(sl,5))],'target_luma':[float(tl.mean()),float(np.percentile(tl,95)),float(np.percentile(tl,95)-np.percentile(tl,5))],'changed_fraction':float(np.any(np.abs(sf.astype(np.int16)-tf.astype(np.int16))>=16,axis=2).mean())})
            sources.append(sf);targets.append(tf)
        output.mkdir(parents=True,exist_ok=False)
        encode(sources,output/'input_video.mp4');encode(targets,output/'target_video.mp4')
        for name,frames in [('source',sources),('target',targets)]:
            Image.fromarray(frames[0]).save(output/(name+'-0.png'))
            Image.fromarray(frames[40]).save(output/(name+'-40.png'))
            Image.fromarray(frames[80]).save(output/(name+'-80.png'))
        report={'formal_gate_b':False,'game':game,'trial':trial,'domain':domain,'start':start,'level_seed':level,'action_seed':seed,'episode_start_global_frame':episode_start,'window_start_episode_offset':start-episode_start,'actual_window_start_info':window_info,'reset_policy':'reject only a reset transition inside the selected 81-frame window','frames_per_side':81,'fps':15,'side':512,'seconds':time.monotonic()-began,'records':records}
        (output/'pilot.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
        return report
    finally:
        for env in (source,target,sa,ta):env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--game',choices=GAMES,default='bigfish');p.add_argument('--trial',type=int,default=0);p.add_argument('--domain',type=int,choices=range(1,5),default=1);p.add_argument('--start',type=int,choices=(0,81,162,243),default=0);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if sys.platform!='linux':raise RuntimeError('Payload generation is authorized-cloud only')
    render(a.game,a.trial,a.domain,a.output,a.start)
