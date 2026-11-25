#!/usr/bin/env python3
"""Inspect all pinned HeLa training source frames; no media generation/cloud IO."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from core.io import digest, dump
from src.config import ROOT, TASK_ID, TASK_NAME
from src.source import Sequence
from src.census import POLICY, enumerate_windows, assess_candidate, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-ledger', required=True, type=Path)
    p.add_argument('--source-cache', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Census reports are create-only')
    ledger = json.loads(a.source_ledger.read_text())
    if ledger['schema'] != 'task530-full-hela-source-ledger/1':
        raise ValueError('Census requires complete-source ledger, not preview-only ledger')
    keys = {r['uri'].removeprefix('s3://__OMNI_TV2V_BUCKET__/') for r in ledger['sources']}
    if len(keys) != len(ledger['sources']):
        raise ValueError('Duplicate source identity')
    all_rows, all_rejected, summaries = [], [], []
    a.output.mkdir(parents=True)
    for sequence in ('01', '02'):
        seq = Sequence(sequence, a.source_cache, ledger)
        raw = {int(m[1]) for k in keys if (m := re.fullmatch(re.escape(ROOT+sequence+'/t')+r'(\d+)\.tif',k))}
        tra = {int(m[1]) for k in keys if (m := re.fullmatch(re.escape(ROOT+sequence+'_GT/TRA/man_track')+r'(\d+)\.tif',k))}
        if raw != set(range(92)) or tra != raw:
            raise ValueError('Complete 92-frame raw/TRA sequence required')
        # Audit every source frame, even when it occurs in no selected query.
        for t in sorted(raw):
            seq.frame(t)
        print(f'SOURCE {sequence}: all 92 raw/TRA pairs decoded and label lifetimes checked', flush=True)
        candidates, rejected = enumerate_windows(sequence, seq.tracks, seq.children, raw & tra)
        rows, connectivity_cache = [], {}
        for n, candidate in enumerate(candidates, 1):
            rows.append(assess_candidate(seq, candidate, connectivity_cache))
            if n % 20 == 0 or n == len(candidates):
                print(f'QC {sequence}: {n}/{len(candidates)} pass={sum(r["accepted"] for r in rows)}', flush=True)
        summary = dict(summarize(rows, rejected), sequence=sequence,
                       audited_source_frame_pairs=len(raw), tracks=len(seq.tracks))
        dump(a.output / f'sequence-{sequence}.json', {'summary':summary, 'candidates':rows, 'annotation_rejections':rejected})
        summaries.append(summary)
        all_rows.extend(rows)
        all_rejected.extend(rejected)
        del seq
    passing = [r for r in all_rows if r['accepted']]
    # Keep all audit fields out of canonical candidate records except selection semantics.
    cases = [dict(ordinal=i, sequence=r['sequence'], mother=r['mother'], start=r['start'], end=r['end'],
                  strata=r['strata'], source_split_group=r['source_split_group']) for i,r in enumerate(passing,1)]
    selection = {'schema':'task530-candidates/1', 'task_id':TASK_ID, 'task_name':TASK_NAME,
                 'scope':'hela-two-sequences-pixel-QC-census; proposed, not Full-authorized',
                 'cases':cases}
    dump(a.output/'proposed-full-candidates.json', selection)
    repo = TASK_ROOT.parents[2]
    code_paths = ['scripts/census.py','src/census.py','src/source.py','src/config.py','core/io.py']
    report = {'schema':'task530-hela-quality-census/1', 'task_id':TASK_ID,
              'status':'SOURCE_PIXEL_CENSUS_COMPLETE_NOT_FULL_OR_GATE_PASS',
              'policy':POLICY, 'source_ledger_sha256':digest(a.source_ledger),
              'selection_sha256':digest(a.output/'proposed-full-candidates.json'),
              'code_sha256':{f:digest(TASK_ROOT/f) for f in code_paths},
              'base_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
              'working_tree_dirty':bool(subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()),
              'summary':summarize(all_rows,all_rejected), 'sequences':summaries,
              'formal_validation_samples':0, 'full_samples_generated':0, 'cloud_writes':0,
              'full_source_scope_is_proposal':True,
              'limitations':['Technical source-pixel QC only, not human acceptance.',
                             'Do not mix source sequences across downstream splits.',
                             'Two source sequences are not an independent large benchmark.',
                             'Other CTC subsets and TOIAM are not covered by this pixel census.',
                             'No rendered Full videos or encoded-video audits performed here.']}
    dump(a.output/'census.json',report)
    print(json.dumps(report['summary']),flush=True)


if __name__ == '__main__':
    main()
