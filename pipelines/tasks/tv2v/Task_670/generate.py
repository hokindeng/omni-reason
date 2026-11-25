#!/usr/bin/env python3
"""Deterministic first-N byte-preserving RGB -> skeleton generation."""
from pathlib import Path
import argparse,fcntl,json,subprocess,time
from core.base import resolve_clean_commit
from src.pipeline import generate_one,sha

def main():
    ap=argparse.ArgumentParser()
    for k in ('manifest','raw-root','receipts','output','report'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--limit',type=int)
    a=ap.parse_args()
    repo=Path(subprocess.check_output(['git','-C',str(Path(__file__).parent),'rev-parse','--show-toplevel'],text=True).strip())
    commit=resolve_clean_commit(repo)
    rows=[json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    if not rows or len({x['clip'] for x in rows})!=len(rows) or len({x['ordinal'] for x in rows})!=len(rows):raise ValueError('Empty or duplicate manifest')
    if rows!=sorted(rows,key=lambda x:x['ordinal']):raise ValueError('Manifest must be in stable census ordinal order')
    for r in rows:
        if Path(r['clip']).name!=r['clip'] or r['clip'] in ('.','..'):raise ValueError('Unsafe clip path')
    if a.limit is not None:
        if a.limit<1:raise ValueError('limit must be positive')
        rows=rows[:a.limit]
    receipts=json.loads(a.receipts.read_text());a.output.mkdir(parents=True,exist_ok=True)
    began=time.monotonic()
    # Lock outside sample payload; first-N includes existing samples and never tops up.
    with (a.output.parent/(a.output.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=[item for r in rows for item in generate_one(r,a.raw_root/r['clip'],a.output,commit,receipts[r['clip']])]
    report={'commit':commit,'manifest_sha256':sha(a.manifest),'receipts_sha256':sha(a.receipts),'limit':a.limit,'selected_source_count':len(rows),'selected_count':len(result),'results':result,'seconds':time.monotonic()-began}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
