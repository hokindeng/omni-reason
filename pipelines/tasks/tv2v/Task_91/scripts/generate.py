#!/usr/bin/env python3
"""Generate Task 91 samples from a staged JSONL source manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; REPO=ROOT.parents[2]; sys.path.insert(0,str(ROOT))
from core.base import resolve_clean_commit
from src.pipeline.pipeline import (
    generate,
    load_candidates,
    load_publish_candidates,
)


def main() -> int:
    parser=argparse.ArgumentParser(); manifests=parser.add_mutually_exclusive_group(required=True); manifests.add_argument("--manifest",type=Path); manifests.add_argument("--publish-manifest",type=Path); parser.add_argument("--source-cache",type=Path,required=True); parser.add_argument("--output-root",type=Path,required=True); parser.add_argument("--audit-output",type=Path,required=True); parser.add_argument("--num-samples",type=int); parser.add_argument("--sample-index",type=int,action="append",default=[]); parser.add_argument("--expected-commit",required=True); parser.add_argument("--formal",action="store_true"); args=parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0: raise SystemExit("--num-samples must be non-negative")
    commit=resolve_clean_commit(REPO) if args.formal else args.expected_commit
    if len(commit)!=40 or commit!=args.expected_commit: raise SystemExit("producing commit mismatch")
    if args.sample_index:
        if args.num_samples is not None: raise SystemExit("use --num-samples or --sample-index, not both")
        if len(set(args.sample_index)) != len(args.sample_index): raise SystemExit("duplicate --sample-index")
    selected_manifest=args.publish_manifest or args.manifest
    if args.publish_manifest:
        candidate_count=sum(1 for line in args.publish_manifest.read_text(encoding="utf-8").splitlines() if line.strip())
        if any(i < 0 or i >= candidate_count for i in args.sample_index): raise SystemExit("--sample-index out of range")
        selected_ranks=set(args.sample_index) if args.sample_index else (set(range(min(args.num_samples,candidate_count))) if args.num_samples is not None else None)
        candidates=load_publish_candidates(args.publish_manifest,args.source_cache,selected_ranks)
        selected=candidates
    else:
        candidates=load_candidates(args.manifest,args.source_cache)
        candidate_count=len(candidates)
        if any(i < 0 or i >= candidate_count for i in args.sample_index): raise SystemExit("--sample-index out of range")
        selected=[candidates[i] for i in args.sample_index] if args.sample_index else (candidates[:args.num_samples] if args.num_samples is not None else candidates)
    results=[]; failures=[]
    for item in selected:
        try: results.append(generate(item,args.output_root,commit))
        except Exception as exc:  # noqa: BLE001 - record each sample failure and continue the auditable run
            failures.append({"sample_id":item.sample_id,"type":type(exc).__name__,"error":str(exc)})
    manifest_sha256=hashlib.sha256(selected_manifest.read_bytes()).hexdigest()
    audit={"schema_version":"task91-generation-audit/2","pipeline_commit":commit,"manifest_mode":"publish-window-allowlist" if args.publish_manifest else "source-expansion","manifest_sha256":manifest_sha256,"candidate_count":candidate_count,"requested_count":len(selected),"completed_count":len(results),"failure_count":len(failures),"results":results,"failures":failures}
    args.audit_output.parent.mkdir(parents=True,exist_ok=True); args.audit_output.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"completed":len(results),"failed":len(failures),"audit":str(args.audit_output)},sort_keys=True)); return 1 if failures else 0


if __name__=="__main__": raise SystemExit(main())
