#!/usr/bin/env python3
"""Retain exact pre-registered source metadata without replacing any Raw object."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import boto3

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.ingest import retain, sha


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--receipts',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args();manifest=json.loads(a.manifest.read_text())
    client=boto3.client('s3',region_name='us-east-2');receipts={}
    prefix='raw/taxonomy/Task_579_rgb_with_first_frame_object_reference_to_publisher_mask_overlay_data-pipeline/registry/'
    for relative,item in manifest['artifacts'].items():
        if time.time()>=a.deadline:raise ValueError('Registry deadline reached')
        path=(a.root/relative).resolve()
        if not path.is_relative_to(a.root.resolve()):raise ValueError('Registry path escape')
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Registry artifact identity mismatch: '+relative)
        receipts[relative]=retain(client,'__OMNI_RV2V_BUCKET__',prefix+item['sha256']+'/'+path.name,path)
    a.receipts.parent.mkdir(parents=True,exist_ok=True)
    temporary=a.receipts.with_suffix('.pending')
    temporary.write_text(json.dumps(receipts,indent=2)+'\n');os.replace(temporary,a.receipts)
    print(json.dumps({'status':'PASS','retained_objects':len(receipts),'receipt':str(a.receipts)}))


if __name__=='__main__':main()
