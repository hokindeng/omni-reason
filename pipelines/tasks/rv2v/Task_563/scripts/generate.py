#!/usr/bin/env python3
"""EC2 CLI: deterministic list, bounded generate, and explicit full archive extraction."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.source import build_index,select

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);p.add_argument('--index',type=Path,required=True);p.add_argument('--mode',choices=['list','generate','extract'],default='list');p.add_argument('--indices');p.add_argument('--limit',type=int);p.add_argument('--native-root',type=Path);p.add_argument('--cache-manifest',type=Path);p.add_argument('--output-root',type=Path);p.add_argument('--expected-commit');p.add_argument('--report',type=Path)
 a=p.parse_args();db=build_index(a.csv,a.index);indices=[int(x) for x in a.indices.split(',')] if a.indices else None
 if a.limit is None and indices is None and a.mode=='list':result={'census':dict(db.execute('select key,value from meta')),'batches':dict(db.execute('select batch,count(*) from candidates group by batch'))}
 else:
  rows=select(db,indices,a.limit)
  if a.mode=='list':result={'candidates':rows}
  elif a.mode=='extract':
   if not a.native_root:p.error('--native-root is required')
   from src.archive import extract
   result={'cache_manifest':str(extract(rows,a.native_root))}
  else:
   if not all([a.expected_commit,a.native_root,a.cache_manifest,a.output_root]):p.error('generation requires expected commit, native root, cache manifest and output root')
   repo=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','--show-toplevel'],text=True).strip();head=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
   if head!=a.expected_commit or subprocess.check_output(['git','-C',repo,'status','--porcelain']):raise ValueError('generation requires the clean exact producing commit')
   from src.pipeline import generate
   result={'head':head,'samples':[generate(r,a.native_root,a.cache_manifest,a.output_root,head) for r in rows]}
 if a.report:a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
