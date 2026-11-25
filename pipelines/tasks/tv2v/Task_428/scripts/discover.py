#!/usr/bin/env python3
"""Finite bounded candidate discovery. Outputs are diagnostics, not formal samples."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pilot import render, GAMES
from source_selection import validate_source_selection

def job(item):
    game,trial,domain,start,root=item
    key=f'{game}-t{trial:02d}-f{start:03d}-d{domain}'
    output=Path(root)/key
    try:
        if (output/'pilot.json').exists():report=json.loads((output/'pilot.json').read_text())
        else:report=render(game,trial,domain,output,start)
        reasons=[]
        if len(report['records'])!=81:reasons.append('frame-count')
        for role in ('source','target'):
            values=[r[role+'_luma'] for r in report['records']]
            if min(r[0] for r in values)<.12 or min(r[1] for r in values)<.20 or min(r[2] for r in values)<.02:reasons.append(role+'-readability')
        if min(r['changed_fraction'] for r in report['records'])<.08 or sum(r['changed_fraction'] for r in report['records'])/81<.20:reasons.append('weak-change')
        if len({r['source_frame_sha256'] for r in report['records']})<20:reasons.append('insufficient-visible-motion')
        return {'candidate_id':key,'game':game,'trial':trial,'domain':domain,'window_start':start,'status':'REJECTED' if reasons else 'MACHINE_CANDIDATE','reasons':reasons,'seconds':report['seconds'],'report_sha256':hashlib.sha256((output/'pilot.json').read_bytes()).hexdigest()}
    except Exception as exc:
        return {'candidate_id':key,'game':game,'trial':trial,'domain':domain,'window_start':start,'status':'REJECTED','reasons':[str(exc)],'seconds':None}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--workers',type=int,choices=range(1,7),default=6);a=p.parse_args()
    source_bytes=a.source_plan.read_bytes();source_plan=json.loads(source_bytes)
    selected=validate_source_selection(source_plan)
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'discovery.json').exists():raise FileExistsError('Discovery summary is immutable')
    items=[(r['game'],r['trial'],r['domain'],r['window_start'],str(a.output)) for r in selected]
    started=time.monotonic();results=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(job,item):item for item in items}
        for f in as_completed(futures):
            r=f.result();results.append(r);print(json.dumps({'complete':len(results),'total':len(items),**r}),flush=True)
    results.sort(key=lambda r:(GAMES.index(r['game']),r['trial'],r['window_start'],r['domain']))
    summary={'formal_gate_b':False,'scope':'bounded discovery, not a Full release census','source_plan_sha256':hashlib.sha256(source_bytes).hexdigest(),'reset_policy':'reject only transitions inside the selected window; record actual episode provenance','seed_trials_per_game_max':8,'observation_indices_max':324,'designs_per_window_max':1,'count':len(items),'machine_candidates':sum(r['status']=='MACHINE_CANDIDATE' for r in results),'seconds':time.monotonic()-started,'workers':a.workers,'results':results}
    (a.output/'discovery.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)

if __name__=='__main__':main()
