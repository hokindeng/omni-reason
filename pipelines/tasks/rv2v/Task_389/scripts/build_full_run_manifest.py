from __future__ import annotations
import argparse, hashlib, json, platform, subprocess
from pathlib import Path

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--staging',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    run=json.loads((args.staging/'run.json').read_text()); audit=json.loads((args.staging/'full-audit.json').read_text()); frozen=args.staging/'frozen_full_manifest.json'
    if not audit.get('pass'): raise SystemExit('full audit is not PASS')
    result={'schema':'tv2v-generation-run-manifest/1','run_scope':'full','task_id':'Task_389','modality':'rv2v','producing_commit':run['producing_commit'],'generator_sha256':run['generator_sha256'],'generation_run_id':run.get('generation_run_id',sha(args.staging/'run.json')),'selection_manifest':{'path':'frozen_full_manifest.json','sha256':run['approved_manifest_sha256'],'count':run['completed']},'invocation':{'entrypoint':'scripts/generate_full.py','resume_safe':True,'requested':run['requested'],'completed':run['completed']},'environment':{'python':platform.python_version(),'platform':platform.platform()},'outputs':{'staging':str(args.staging),'audit_sha256':sha(args.staging/'full-audit.json'),'sample_count':audit['checked']},'reproducibility':{'audit':'PASS','media_policy':'byte-reuse; no re-encode'},'mode':'smoke' if args.smoke else 'full'}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__': main()
