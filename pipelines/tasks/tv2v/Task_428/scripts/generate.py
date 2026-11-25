#!/usr/bin/env python3
"""Four-file generator; a genuine frozen qualified release catalog is mandatory."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from core.base import resolve_clean_commit,compute_sample_fingerprint,validate_metadata
from release_catalog import validate_release_catalog,catalog_digest,TASK_NAME
from scene_prompt_contract import BackgroundDescription,ScenePlan,Replacement
from pilot import render
from complete_audit import decode
from gate_b_readiness import ReviewSource,check_review_sources

FILES={'input_video.mp4','target_video.mp4','prompt.txt','metadata.json'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def scene_plan(row):
    p=row['scene_plan'];start=row['source_frame_ids'][0]
    replacements=[]
    for value in p['replacements']:
        value=dict(value)
        value['source_visible_frames']=tuple(value['source_visible_frames']);value['target_visible_frames']=tuple(value['target_visible_frames'])
        replacements.append(Replacement(**value))
    return ScenePlan(row['split_group'],start,tuple(row['source_frame_ids']),tuple(row['target_frame_ids']),p['target_scene'],tuple(replacements),row['renderer_design_sha256'],background=BackgroundDescription.from_dict(p['background']))

def verify_existing(path,commit,row,release_digest):
    if {p.name for p in path.iterdir()}!=FILES:raise ValueError('Occupied or incomplete sample; no overwrite: '+str(path))
    m=json.loads((path/'metadata.json').read_text());validate_metadata(m,sample_id=path.name,expected_commit=commit,require_1_2=True)
    if m['optional']['release_catalog_sha256']!=release_digest or m['source']['sample_id']!=row['candidate_id']:raise ValueError('Existing sample has another source/catalog identity')
    if (path/'prompt.txt').read_text()!=scene_plan(row).prompt()+'\n':raise ValueError('Existing Prompt changed')
    for role in ('input','target'):
        audit=decode(path/(role+'_video.mp4'))
        if audit['sha256']!=m['optional']['encoded_sha256'][role]:raise ValueError('Existing media modified')
        if role=='input' and [f['sha256'] for f in audit['decoded_frames']]!=row['input_decoded_frame_sha256']:
            raise ValueError('Existing decoded Input identity changed')
    return {'sample_id':path.name,'status':'VERIFIED_REUSE'}

def generate_one(output,work,commit,sample_id,row,release_digest):
    target=output/sample_id
    if target.exists():return verify_existing(target,commit,row,release_digest)
    plan=scene_plan(row);plan.validate()
    scratch=Path(tempfile.mkdtemp(prefix='task428-render-',dir=work));native_dir=scratch/'native'
    native=render(row['game'],row['trial'],row['domain'],native_dir,row['source_frame_ids'][0])
    if native['level_seed']!=row['initial_level_seed'] or native['action_seed']!=row['action_seed']:raise ValueError('Frozen source seed mapping changed')
    if native['episode_start_global_frame']!=row['episode_start_global_frame']:raise ValueError('Frozen episode provenance changed')
    states=[r['state_sha256'] for r in native['records']]
    if states!=row['native_state_sha256']:raise ValueError('Frozen native trajectory changed')
    audits={role:decode(native_dir/(role+'_video.mp4')) for role in ('input','target')}
    for role in audits:
        expected=row['encoded_sha256'][role]
        if audits[role]['sha256']!=expected:raise ValueError('Frozen qualified media bytes changed')
    if [f['sha256'] for f in audits['input']['decoded_frames']]!=row['input_decoded_frame_sha256']:
        raise ValueError('Frozen decoded Input identity changed')
    metadata={'schema_version':'1.2','sample_id':sample_id,'task':{'id':'Task_428','name':TASK_NAME,'modality':'v2v'},'source':{'dataset':'Procgen Benchmark','split':row['split'],'sample_id':row['candidate_id'],'uri':'generator://Task_428/'+row['candidate_id']},'media':{role:{'file':role+'_video.mp4','width':512,'height':512,'fps':15,'num_frames':81} for role in ('input','target')},'pipeline':{'name':'task428-same-time-scenery-generator','version':'0.5.0','commit':commit},'optional':{'procgen_revision':'37b521dbb530f0734fd82f72d921f5e0e715c0d1','release_catalog_sha256':release_digest,'scene_annotation_sha256':row['scene_annotation_sha256'],'renderer_design_sha256':row['renderer_design_sha256'],'source_frame_ids':row['source_frame_ids'],'target_frame_ids':row['target_frame_ids'],'episode_start_global_frame':native['episode_start_global_frame'],'window_start_episode_offset':native['window_start_episode_offset'],'actual_window_start_info':native['actual_window_start_info'],'split_group':row['split_group'],'encoded_sha256':{role:audits[role]['sha256'] for role in audits}},'identity':{'sample_fingerprint':''}}
    metadata['identity']['sample_fingerprint']=compute_sample_fingerprint(metadata);validate_metadata(metadata,sample_id=sample_id,expected_commit=commit,require_1_2=True)
    staged=scratch/'four-file';staged.mkdir()
    for role in ('input','target'):shutil.copyfile(native_dir/(role+'_video.mp4'),staged/(role+'_video.mp4'))
    (staged/'prompt.txt').write_text(plan.prompt()+'\n');(staged/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    # Reserve the final directory exclusively; fail closed on any collision. A
    # partial reservation is preserved for inspection, never overwritten by resume.
    target.mkdir(exist_ok=False)
    for name in sorted(FILES):
        with (target/name).open('xb') as dest:dest.write((staged/name).read_bytes())
    return {'sample_id':sample_id,'status':'GENERATED','source_native_report':str(native_dir/'pilot.json'),'files':{name:{'bytes':(target/name).stat().st_size,'sha256':sha(target/name)} for name in sorted(FILES)}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--catalog',type=Path,required=True);p.add_argument('--repository',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--candidate-id',action='append');p.add_argument('--max-samples',type=int);p.add_argument('--gate-b',action='store_true');a=p.parse_args()
    if sys.platform!='linux':raise RuntimeError('Payload generation is authorized-cloud only')
    commit=resolve_clean_commit(a.repository)
    catalog=json.loads(a.catalog.read_text());qualified=validate_release_catalog(catalog);release_digest=catalog_digest(catalog)
    if a.candidate_id:
        if len(a.candidate_id)!=len(set(a.candidate_id)):raise ValueError('Duplicate requested candidate')
        known={r['candidate_id'] for _,r in qualified}
        if not set(a.candidate_id)<=known:raise ValueError('Requested candidate is not qualified')
        qualified=[(s,r) for s,r in qualified if r['candidate_id'] in a.candidate_id]
    if a.max_samples is not None:
        if a.max_samples<1:raise ValueError('max-samples must be positive')
        qualified=qualified[:a.max_samples]
    if a.gate_b:
        check_review_sources(tuple(ReviewSource(row['split_group'],tuple(row['input_decoded_frame_sha256']),
            row['source_scene_group'],row['source_scene_evidence_sha256']) for _,row in qualified))
    a.output.mkdir(parents=True,exist_ok=True);a.work.mkdir(parents=True,exist_ok=True)
    for sample_id,row in qualified:print(json.dumps(generate_one(a.output,a.work,commit,sample_id,row,release_digest)),flush=True)

if __name__=='__main__':main()
