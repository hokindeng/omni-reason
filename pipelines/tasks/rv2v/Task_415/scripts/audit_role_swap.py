#!/usr/bin/env python3
"""Prove a regenerated role swap against the unchanged prior measured source/Target."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
TASK_ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(TASK_ROOT),str(TASK_ROOT.parents[2])]
from core.base import validate_sample_directory
from src.pipeline.contract import media_role_bindings
from src.pipeline.identity import canonical_digest,sha256_file,write_json_create_only

def audit_pair(new: Path, old: Path, current_commit: str, previous_commit: str) -> dict:
    validate_sample_directory(new,expected_commit=current_commit)
    validate_sample_directory(old,expected_commit=previous_commit)
    metadata=json.loads((new/'metadata.json').read_text())
    prior=json.loads((old/'metadata.json').read_text())
    if metadata['sample_id'] != prior['sample_id'] or metadata['source'] != prior['source']:
        raise ValueError('role swap changed the selected source identity')
    for field in ('source_identity','clock_and_alignment','measured_depth','coverage'):
        if metadata['optional'][field] != prior['optional'][field]:
            raise ValueError(f'role swap changed source/Target provenance: {field}')
    for field in ('depth','event_render','event_interval','rgb_join','frame_count'):
        if metadata['optional']['render_contract'][field] != prior['optional']['render_contract'][field]:
            raise ValueError(f'role swap changed measurement/render contract: {field}')
    if metadata['optional']['media_roles'] != media_role_bindings():
        raise ValueError('role-swapped Metadata bindings differ')
    pairs=[('input_video.mp4','reference/reference_video.mp4'),
           ('reference/reference_video.mp4','input_video.mp4'),
           ('target_video.mp4','target_video.mp4')]
    checks=[]
    for current,previous in pairs:
        digest=sha256_file(new/current)
        if digest != sha256_file(old/previous):
            raise ValueError(f'role-swap byte mismatch: {new.name}/{current}')
        checks.append({'current_path':current,'previous_path':previous,'sha256':digest})
    return {'sample_id':new.name,'source_indices_timestamps_and_depth_unchanged':True,
            'media_bijection':checks,'status':'PASS'}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--validation-root',required=True,type=Path)
    p.add_argument('--previous-root',required=True,type=Path)
    p.add_argument('--expected-commit',required=True)
    p.add_argument('--previous-commit',required=True)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    current=sorted(x for x in args.validation_root.iterdir() if x.is_dir() and not x.name.startswith('.'))
    previous=sorted(x for x in args.previous_root.iterdir() if x.is_dir() and not x.name.startswith('.'))
    if not current or [x.name for x in current] != [x.name for x in previous]:
        raise ValueError('role swap changed the formal sample census')
    records=[audit_pair(new,old,args.expected_commit,args.previous_commit) for new,old in zip(current,previous)]
    report={'schema':'task415-role-swap-audit/1','status':'PASS','producing_commit':args.expected_commit,
            'previous_commit':args.previous_commit,'sample_count':len(records),'samples':records}
    report['receipt_digest']=canonical_digest(report)
    write_json_create_only(args.output,report)
    print(json.dumps({'status':'PASS','sample_count':len(records),'receipt_digest':report['receipt_digest']}))
if __name__=='__main__':main()
