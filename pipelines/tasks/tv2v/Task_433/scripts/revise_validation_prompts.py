#!/usr/bin/env python3
"""Repackage existing Validation with explicit kit prompts; preserve video bytes."""
import argparse, ctypes, errno, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import PIPELINE_VERSION
from src.pipeline.team_prompt import binding_for, render_prompt

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def identities(d): return {p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in d.iterdir() if p.is_file()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--retained-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
    if subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain']).strip(): raise ValueError('DIRTY_PRODUCING_CHECKOUT')
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    source=json.loads((ROOT/'source_manifests/retained_validation.json').read_text())
    # Validate every input and appearance binding before writing the first output.
    for row in source['samples']:
        d=a.retained_root/row['sample_id']
        if set(x.name for x in d.iterdir()) != set(row['files']) or any(x.is_symlink() for x in d.iterdir()): raise ValueError('INVALID_RETAINED_LAYOUT')
        if identities(d)!=row['files']: raise ValueError('RETAINED_BYTES_DRIFT')
        m=json.loads((d/'metadata.json').read_text())
        rec=binding_for(m['source']['sample_id'],m['optional']['label_sha256'])
        render_prompt(rec,set(row['goalkeeper_teams']))
    a.output_root.mkdir(parents=True,exist_ok=True)
    results=[]
    for row in source['samples']:
        old=a.retained_root/row['sample_id'];m=json.loads((old/'metadata.json').read_text());rec=binding_for(m['source']['sample_id'],m['optional']['label_sha256'])
        prompt=render_prompt(rec,set(row['goalkeeper_teams'])).rstrip()+'\n'
        media_commit=m['pipeline']['commit'];m['pipeline'].update(commit=commit,version=PIPELINE_VERSION)
        m['optional'].update(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),team_kit_binding=rec,retained_media={'producing_commit':media_commit,'evidence_digest':source['evidence_digest'],'files':{k:v for k,v in row['files'].items() if k.endswith('.mp4')}})
        m['identity']['sample_fingerprint']=compute_sample_fingerprint(m)
        validate_metadata(m,sample_id=m['sample_id'],expected_commit=commit,require_1_2=True)
        with tempfile.TemporaryDirectory(dir=a.output_root,prefix='.prompt-revision-') as tmp:
            d=Path(tmp)
            for name in ['input_video.mp4','target_video.mp4']:shutil.copyfile(old/name,d/name)
            (d/'prompt.txt').write_text(prompt);(d/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
            facts=identities(d);dest=a.output_root/row['sample_id']
            if dest.exists():
                if dest.is_symlink() or set(x.name for x in dest.iterdir())!=set(facts) or any(x.is_symlink() for x in dest.iterdir()) or identities(dest)!=facts:raise ValueError('EXISTING_SAMPLE_CONFLICT_RETAINED')
            else:
                # Publish a complete sample without replacing an existing directory.
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.renameat2(-100, os.fsencode(d), -100, os.fsencode(dest), 1) != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), str(dest))
            results.append({'sample_id':row['sample_id'],'files':facts})
    print(json.dumps({'status':'PROMPT_REVISION_COMPLETE','media_policy':'retained byte-identical','commit':commit,'samples':results}))
if __name__=='__main__':main()
