#!/usr/bin/env python3
"""Manifest-controlled single-writer generation; same entry point for Pilot and Full."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline import generate_one, sha256_file, REVISION


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--raw-receipts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scratch',type=Path,required=True)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--outcomes',type=Path,required=True)
    args=parser.parse_args()
    if time.time()>=args.deadline:raise ValueError('Allocation deadline already expired')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=TASK_ROOT,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain'],cwd=TASK_ROOT,text=True).strip()
    if commit!=args.commit or dirty:raise ValueError('Formal generation requires clean exact commit')
    records=[json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if len({r['mother_id'] for r in records})!=len(records):raise ValueError('Repeated mother in manifest')
    if len({r['candidate_output_ordinal'] for r in records})!=len(records):raise ValueError('Repeated output ordinal')
    if len({r['source_url'] for r in records})!=len(records):raise ValueError('Repeated source URL')
    if any(r['source_revision']!=REVISION for r in records):raise ValueError('Source revision drift')
    if records!=sorted(records,key=lambda r:r['candidate_output_ordinal']):raise ValueError('Manifest must be stable ordinal ordered')
    receipts=json.loads(args.raw_receipts.read_text())
    args.outcomes.parent.mkdir(parents=True,exist_ok=True)
    lock=args.outcomes.with_suffix('.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['TASK579_DEADLINE_EPOCH']=str(args.deadline)
    failed=0
    manifest_sha256=sha256_file(args.manifest)
    for record in records:
        if time.time()>=args.deadline:raise ValueError('Allocation deadline reached')
        if any(x in record.get('pending_reasons',[]) for x in ['held_out_source_overlap']):raise ValueError('Held-out mother is not admissible')
        mother=record['mother_id'];receipt=receipts[mother]
        for role,name in [('rgb',mother+'.0.mp4'),('mask','all_masks.npz')]:
            item=receipt[role]
            if not item.get('version_id') or not item.get('readback_verified') or not item['uri'].startswith('s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/Task_579_rgb_with_first_frame_object_reference_to_publisher_mask_overlay_data-pipeline/'):
                raise ValueError('Raw exact-version identity/readback missing')
            if sha256_file(args.source_root/mother/name)!=item['sha256']:raise ValueError('Raw bytes do not match retained receipt')
        began=datetime.now(timezone.utc).isoformat()
        try:
            result=generate_one(record,args.source_root/mother,args.output,args.scratch,args.commit,receipt['rgb']['uri'],receipt)
        except Exception as exc:
            result={'mother_id':mother,'status':'failed','error':str(exc)}
            failed+=1
        result.update(mother_id=mother,started_at=began,finished_at=datetime.now(timezone.utc).isoformat(),manifest_sha256=manifest_sha256,commit=args.commit)
        with args.outcomes.open('a') as stream:stream.write(json.dumps(result,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
        print(json.dumps(result),flush=True)
    fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    return 1 if failed else 0


if __name__=='__main__':sys.exit(main())
