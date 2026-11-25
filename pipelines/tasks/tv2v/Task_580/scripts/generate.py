#!/usr/bin/env python3
"""Deterministic first-N generation from a verified publisher-source inventory."""
import argparse
from pathlib import Path
import json
import os
import sys
import time
TASK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(TASK),str(TASK/'src')]
from pipeline.pipeline import generate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--num-samples',type=int)
    p.add_argument('--inventory',type=Path,default=Path(os.environ.get('TASK580_INVENTORY','/opt/task580/source-inventory.json')))
    p.add_argument('--archive-dir',type=Path,default=Path(os.environ.get('TASK580_ARCHIVES','/opt/task580/archives')))
    p.add_argument('--output',type=Path,default=Path(os.environ.get('TASK580_OUTPUT','/opt/task580/validation')))
    p.add_argument('--selection',type=Path,default=os.environ.get('TASK580_SELECTION'))
    p.add_argument('--report',type=Path,default=Path('/opt/task580')/f'generation-audit-{time.time_ns()}.json')
    p.add_argument('--deadline-epoch',type=float,default=os.environ.get('TASK580_DEADLINE_EPOCH'))
    p.add_argument('--full-authorized',action='store_true',help='Only after merged GateB and explicit Full authorization')
    p.add_argument('--max-output-bytes',type=int,default=int(os.environ.get('TASK580_MAX_OUTPUT_BYTES','2000000000')),
        help='Allocation-bound output cap; increase only under the corresponding Full allocation')
    args=p.parse_args()
    if args.deadline_epoch is None:
        p.error('Set TASK580_DEADLINE_EPOCH or --deadline-epoch to an approved absolute deadline')
    result=generate(args,TASK.parents[2])
    print(json.dumps({'sample_count':result['sample_count'],'commit':result['commit'],'statuses':[s['status'] for s in result['samples']]}))

if __name__=='__main__':
    main()
