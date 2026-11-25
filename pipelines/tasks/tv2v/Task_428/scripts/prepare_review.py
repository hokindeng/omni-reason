#!/usr/bin/env python3
"""Prepare eight audited video/Prompt previews without inventing formal evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from scene_prompt_contract import BackgroundDescription,ScenePlan,Replacement
from gate_b_readiness import ReviewSource,check_review_sources,watch_for

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    spec=json.loads(a.plan.read_text())
    if spec.get('schema')!='task428-review-candidate-plans/2':
        raise ValueError('The legacy repeated-Input preview selection is rejected; use a new source-deduplicated v2 plan')
    discovery=json.loads((a.candidate_root/'discovery.json').read_text())
    decoded=json.loads((a.candidate_root/'complete-decode-v1.json').read_text())
    by_decode={r['candidate_id']:r for r in decoded['results']}
    # Fail before creating an output directory or copying any media.
    selected_sources=[]
    for item in spec['selected']:
        native=json.loads((a.candidate_root/item['candidate_id']/'pilot.json').read_text())
        audit=by_decode[item['candidate_id']]
        selected_sources.append(ReviewSource(
            f"{native['game']}-level{native['level_seed']}-actions{native['action_seed']}",
            tuple(f['sha256'] for f in audit['media']['input']['decoded_frames']),
            item['source_scene_group'],item['source_scene_evidence_sha256']))
    check_review_sources(tuple(selected_sources))
    # Stable diagnostic numbering from the complete ordered 1024-candidate catalog,
    # not arbitrary numbering assigned after review selection. Not a Full identity.
    order={r['candidate_id']:i for i,r in enumerate(discovery['results'])}
    design_sha=hashlib.sha256(b''.join((ROOT/'assets'/name).read_bytes() for name in ('task428_desert_background.h','task428_scenery.h'))).hexdigest()
    a.output.mkdir(parents=True,exist_ok=False);samples=[]
    for item in spec['selected']:
        key=item['candidate_id'];source=a.candidate_root/key;native=json.loads((source/'pilot.json').read_text());audit=by_decode[key]
        if audit['status']!='DECODE_VERIFIED' or digest(source/'pilot.json')!=audit['native_report_sha256']:raise ValueError('Unverified candidate '+key)
        frames=tuple(range(native['start'],native['start']+81))
        replacements=tuple(Replacement('feature-'+str(i),*change,design_sha,(0,40,80),(0,40,80)) for i,change in enumerate(item['changes']))
        plan=ScenePlan(f"{native['game']}-level{native['level_seed']}-actions{native['action_seed']}",native['start'],frames,frames,item['scene'],replacements,design_sha,background=BackgroundDescription.from_dict(item['background']))
        plan.validate();prompt=plan.prompt()+'\n';out=a.output/key;out.mkdir()
        for role in ('input','target'):
            filename=role+'_video.mp4'
            if digest(source/filename)!=audit['media'][role]['sha256']:raise ValueError('Media digest mismatch')
            shutil.copyfile(source/filename,out/filename)
        (out/'prompt.txt').write_text(prompt)
        record={'candidate_id':key,'diagnostic_catalog_ordinal':order[key],'formal_sample_id':None,'scene':item['scene'],'selection_reason':item['reason'],'prompt':prompt,'viewing_cues':list(watch_for(plan)),'window_start':native['start'],'trajectory_id':plan.trajectory_id,'scene_plan_sha256':hashlib.sha256(json.dumps(item,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'renderer_design_sha256':design_sha,'native_report_sha256':audit['native_report_sha256'],'media':{role:{k:v for k,v in audit['media'][role].items() if k!='decoded_frames'} for role in ('input','target')},'status':'PREVIEW_READY_NOT_FORMAL_GATE_B','semantic_witness_frames':[0,40,80]}
        (out/'preview_manifest.json').write_text(json.dumps(record,indent=2)+'\n');samples.append(record)
    manifest={'schema':'task428-review-preparation/1','task_id':'Task_428','task_name':'same_time_background_and_scenery_replacement','formal_gate_b':False,'full_release_units':None,'full_release_inventory_status':'NOT_FROZEN','discovery_catalog_sha256':digest(a.candidate_root/'discovery.json'),'decoded_audit_sha256':digest(a.candidate_root/'complete-decode-v1.json'),'sample_count':len(samples),'samples':samples}
    (a.output/'review-preparation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'EIGHT_PREVIEWS_PREPARED','formal_gate_b':False,'samples':len(samples)}))

if __name__=='__main__':main()
