#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; REPOSITORY_ROOT = ROOT.parents[2]; sys.path.insert(0, str(ROOT))
from core import resolve_clean_commit
from src.pipeline import RoadTextPipeline

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--videos",type=Path,required=True); p.add_argument("--annotations",type=Path,required=True); p.add_argument("--candidate-manifest",type=Path,required=True); p.add_argument("--output-root",type=Path,required=True); p.add_argument("--num-samples",type=int); p.add_argument("--sample-ids"); p.add_argument("--formal",action="store_true"); p.add_argument("--commit",default="0"*40); p.add_argument("--report",type=Path); a=p.parse_args()
    if a.formal: a.commit=resolve_clean_commit(REPOSITORY_ROOT)
    manifest=json.loads(a.candidate_manifest.read_text(encoding="utf-8")); candidates=manifest["candidates"]
    for ordinal, candidate in enumerate(candidates): candidate["candidate_ordinal"] = ordinal
    if a.sample_ids:
        wanted=a.sample_ids.split(","); by_id={x["sample_id"]:x for x in candidates}; candidates=[by_id[x] for x in wanted]
    elif a.num_samples is not None:
        if a.num_samples<=0:p.error("--num-samples must be positive")
        candidates=candidates[:a.num_samples]
    annotations=json.loads(a.annotations.read_text(encoding="utf-8")); pipeline=RoadTextPipeline(a.videos,annotations,a.output_root,a.commit); results=[pipeline.generate(x) for x in candidates]
    report={"schema":"task411-generation-report/1","formal":a.formal,"commit":a.commit,"candidate_manifest_sha256":manifest["manifest_sha256"],"selected_count":len(candidates),"results":results}
    if a.report:a.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()

