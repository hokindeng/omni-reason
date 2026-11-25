#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline import TASK_ID,TASK_NAME,load_inventory,candidates,build,validate
from core.writer import clean_commit,output_lock,publish

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int)
    p.add_argument('--indices',type=int,nargs='+');p.add_argument('--resume',action='store_true')
    a=p.parse_args();commit=clean_commit(ROOT.parents[2]);inventory=load_inventory(a.inventory)
    selected=list(candidates(inventory['entries'],a.indices,a.limit))
    count=0
    with output_lock(a.output):
        for index,e,i,j in selected:
            sid=f'{TASK_ID}_{TASK_NAME}_{index:09d}'
            result=publish(a.output,sid,lambda d:build(d,a.source_root/e['member'],index,e,i,j,commit),lambda d:validate(d,commit,(sid,e['member'],i,j)),a.resume)
            count+=1
            print(json.dumps({'sample_id':sid,'status':result}),flush=True)
    print(json.dumps({'status':'PASS','sample_count':count,'commit':commit}),flush=True)
if __name__=='__main__':main()
