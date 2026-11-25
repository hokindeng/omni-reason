from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from rv2v_metadata import find_target_only_keys, validate_task389_sample

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def expected_prompt(m):
    anns=[a for a in m.get('optional',{}).get('frame_annotations',[]) if a.get('official_keyframe_timestamp') is not None]
    frames=[int(a['frame_index']) for a in anns]; times=[round(float(a['frame_index'])/12.0,3) for a in anns]
    n=int(m.get('optional',{}).get('focal_person_count',2)); people='/'.join(f'P{i}' for i in range(1,n+1))
    return (f"For this 81-frame clip at 12 FPS, focal_identity_frame.png identifies the focal people as {people}. "
            f"action_vocabulary.txt defines the supported strong-visual action labels. output_layout_template.png defines the fixed target layout and display format. "
            f"Update frames {frames}, corresponding to local times {times} seconds.")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--staging',type=Path,required=True); ap.add_argument('--metadata-root',type=Path,required=True); ap.add_argument('--source-media-root',type=Path); ap.add_argument('--expected-count',type=int,default=2500); ap.add_argument('--producing-commit'); args=ap.parse_args()
    run=json.loads((args.staging/'run.json').read_text())
    producing_commit=args.producing_commit or run.get('producing_commit')
    if not producing_commit or run.get('producing_commit') != producing_commit:
        raise SystemExit('run producing_commit does not match audit producing commit')
    manifest_path=args.staging/'frozen_full_manifest.json'
    if sha(manifest_path) != run.get('approved_manifest_sha256'):
        raise SystemExit('approved manifest digest differs from run provenance')
    manifest=json.loads((args.staging/'frozen_full_manifest.json').read_text()); rows={x['sample_id']:x for x in manifest['samples']}; samples=args.staging/'samples'; report=[]; errors=[]; forbidden_target_field_count=0
    if args.expected_count != 2500 and (args.staging/'resume.json').exists():
        completed=set(json.loads((args.staging/'resume.json').read_text()).get('completed',[])); rows={k:v for k,v in rows.items() if k in completed}
    for sid,e in rows.items():
        d=samples/sid; md=args.metadata_root/sid/'metadata.json'
        if not md.exists(): errors.append(f'{sid}: metadata missing'); continue
        m=json.loads(md.read_text()); files=['input_video.mp4','target_video.mp4','prompt.txt','metadata.json','reference/focal_identity_frame.png','reference/output_layout_template.png','reference/action_vocabulary.txt']
        missing=[f for f in files if not (d/f).is_file()]
        if missing: errors.append(f'{sid}: missing {missing}'); continue
        try:
            output_metadata=json.loads((d/'metadata.json').read_text(encoding='utf-8'))
            forbidden_target_field_count += len(find_target_only_keys(output_metadata))
            validate_task389_sample(d,expected_commit=producing_commit)
        except Exception as exc:
            errors.append(f'{sid}: metadata contract: {exc}')
        if (d/'prompt.txt').read_text().startswith(expected_prompt(m)) is False: errors.append(f'{sid}: prompt schedule mismatch')
        out={f:sha(d/f) for f in files}
        if args.source_media_root:
            for fn in ('input_video.mp4','target_video.mp4'):
                src=args.source_media_root/sid/fn
                if src.is_file() and sha(src)!=out[fn]: errors.append(f'{sid}: {fn} is not byte-identical to immutable source')
        report.append({'sample_id':sid,'sha256':out})
    if len(report) != args.expected_count: errors.append(f'checked {len(report)} != expected {args.expected_count}')
    result={'schema':'rv2v-task389-full-audit/1','expected':args.expected_count,'checked':len(report),'producing_commit':producing_commit,'approved_manifest_sha256':sha(manifest_path),'forbidden_target_field_count':forbidden_target_field_count,'pass':not errors,'errors':errors,'samples':report}
    (args.staging/'full-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    if errors: raise SystemExit(1)
if __name__=='__main__': main()
