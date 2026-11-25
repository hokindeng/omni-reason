#!/usr/bin/env python3
"""Generate pinned native-64 candidates locally; publication is a separate Stage action."""
import argparse,json,sys,subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.pipeline.native64 import generate_sample,load_gt,sha256

_WORK = None

def initialize_worker(gt,catalog,raw_root,output_root,commit,catalog_sha):
 global _WORK
 _WORK=(gt,catalog,raw_root,output_root,commit,catalog_sha)

def produce_index(index):
 gt,catalog,raw_root,output_root,commit,catalog_sha=_WORK
 candidate=catalog['candidates'][index]
 return index,generate_sample(candidate,catalog['sources'][candidate['video']],gt,
                              raw_root,output_root,commit,catalog_sha)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--raw-root',type=Path,required=True)
 p.add_argument('--catalog',type=Path,required=True)
 p.add_argument('--catalog-sha256',required=True)
 p.add_argument('--output-dir',type=Path,required=True)
 p.add_argument('--num-samples',type=int,default=12)
 p.add_argument('--workers',type=int,default=1)
 p.add_argument('--candidate-indices',help='comma-separated zero-based catalog ordinals')
 p.add_argument('--pipeline-commit',required=True)
 args=p.parse_args()
 if len(args.pipeline_commit)!=40 or any(c not in '0123456789abcdef' for c in args.pipeline_commit):raise ValueError('exact producing commit required')
 repo=ROOT.parents[2]
 head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
 dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=all','--',str(ROOT)],text=True).strip()
 if head!=args.pipeline_commit or dirty:raise ValueError('formal generation requires the exact clean producing checkout')
 if sha256(args.catalog)!=args.catalog_sha256:raise ValueError('catalog binding drift')
 gt=load_gt(args.raw_root/'multisports_GT.pkl');catalog=json.loads(args.catalog.read_text())
 candidates=catalog['candidates']
 indices=[int(x) for x in args.candidate_indices.split(',')] if args.candidate_indices else list(range(min(args.num_samples,len(candidates))))
 if len(set(indices))!=len(indices) or any(i<0 or i>=len(candidates) for i in indices):raise ValueError('candidate ordinals invalid or duplicated')
 if args.workers<1 or args.workers>32:raise ValueError('workers must be between 1 and 32')
 outputs=[]
 worker_args=(gt,catalog,args.raw_root,args.output_dir,args.pipeline_commit,args.catalog_sha256)
 if args.workers==1:
  initialize_worker(*worker_args)
  rows=map(produce_index,indices)
  for i,sid in rows:
   outputs.append(sid);print(json.dumps({'complete':len(outputs),'selected':len(indices),'ordinal':i,'sample_id':sid}),flush=True)
 else:
  with ProcessPoolExecutor(max_workers=min(args.workers,len(indices) or 1),initializer=initialize_worker,initargs=worker_args) as pool:
   for i,sid in pool.map(produce_index,indices):
    outputs.append(sid);print(json.dumps({'complete':len(outputs),'selected':len(indices),'ordinal':i,'sample_id':sid}),flush=True)
 manifest={'schema':'task545-native64-generation/1','pipeline_commit':args.pipeline_commit,'catalog_sha256':args.catalog_sha256,'census_count':len(candidates),'selected_ordinals':indices,'selected_sample_ids':outputs,'frames':64,'fps':25}
 (args.output_dir/'generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
