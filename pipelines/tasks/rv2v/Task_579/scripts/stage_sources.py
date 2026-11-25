#!/usr/bin/env python3
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import boto3

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.ingest import Budget,fetch_member,retain


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--receipts',type=Path,required=True);p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--max-download-bytes',type=int,required=True);p.add_argument('--raw-prefix',required=True)
    a=p.parse_args()
    expected='raw/taxonomy/Task_579_rgb_with_first_frame_object_reference_to_publisher_mask_overlay_data-pipeline/'
    if not a.raw_prefix.startswith(expected) or '..' in a.raw_prefix.split('/'):raise ValueError('Wrong Task Raw prefix')
    a.receipts.parent.mkdir(parents=True,exist_ok=True)
    lock=a.receipts.with_suffix('.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    budget=Budget(a.deadline,a.max_download_bytes);client=boto3.client('s3',region_name='us-east-2')
    receipts=json.loads(a.receipts.read_text()) if a.receipts.exists() else {}
    plans=[json.loads(x) for x in a.plan.read_text().splitlines() if x.strip()]
    for pair in plans:
        budget.check();mother=pair['record']['mother_id'];receipt={}
        for role in ['raw','mask']:
            item=pair[role];name=Path(item['member']['name']).name;path=a.output/mother/name
            for attempt in range(3):
                try:fetch_member(item,path,budget);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(1+attempt)
            key=a.raw_prefix.rstrip('/')+'/members/'+role+'/'+item['member']['name']
            receipt['rgb' if role=='raw' else 'mask']=retain(client,'__OMNI_RV2V_BUCKET__',key,path)
        receipts[mother]=receipt
        temporary=a.receipts.with_suffix('.pending');temporary.write_text(json.dumps(receipts,indent=2));os.replace(temporary,a.receipts)
        print(json.dumps({'mother_id':mother,'raw_readback':'PASS','downloaded_bytes':budget.transferred}),flush=True)
    fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
