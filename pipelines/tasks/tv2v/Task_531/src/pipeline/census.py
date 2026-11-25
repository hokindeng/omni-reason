"""Read-only candidate QC distributions; incomplete audit never freezes an index."""
from pathlib import Path
import json,collections,base64,zlib,numpy as np
def run(root):
 global R
 R=Path(root)
 pairs=json.loads((R/'time_eligible_pairs.json').read_text())
 dense={}
 for line in (R/'dense_hand_projection_census.jsonl').open():
  x=json.loads(line)
  if x['status']=='PROJECTED':dense[(x['session'],x['sequence'])]=np.frombuffer(zlib.decompress(base64.b64decode(x['central_hand_support_zlib_b64'])),np.uint8).reshape(x['frames'],3,2)
 decode={}
 for line in (R/'eligible_decode_census.jsonl').open():
  try:x=json.loads(line)
  except json.JSONDecodeError:continue
  decode[x['member']]=x
 counts=collections.Counter();retained=[];stats=[]
 for p in pairs:
  a=decode.get(p['input_member']);b=decode.get(p['target_member']);d=dense.get((p['session'],p['sequence']));ci=1 if p['target_camera']=='brics-odroid-001_cam1' else 2
  for start,end,target in p['runs_8000us']:
   for i in range(start,end,120):
    n=min(120,end-i)
    if n<60:continue
    j=target+i-start;counts['time_windows']+=1
    if a is None or b is None:counts['audit_pending']+=1;continue
    if a['status']!='DECODE_PASS' or b['status']!='DECODE_PASS':counts['media_invalid']+=1;continue
    if d is None or i+n>len(d):counts['dense_missing_or_short']+=1;continue
    common=np.any(d[i:i+n,0,:]&d[i:i+n,ci,:],axis=1);fraction=float(common.mean());runs=[];cur=0
    for ok in common:
     cur=0 if ok else cur+1;runs.append(cur)
    color=np.max(np.abs(np.array(a['background_chroma_by_frame'][i:i+n])-np.array(b['background_chroma_by_frame'][j:j+n])),axis=1)
    med=float(np.median(color));p95=float(np.percentile(color,95));motion=min(float(np.mean(a['motion_by_frame'][i:i+n-1])),float(np.mean(b['motion_by_frame'][j:j+n-1])))
    reasons=[]
    if fraction<.95 or max(runs)>3:reasons.append('common_hand_boundary')
    if med>.025 or p95>.05:reasons.append('color_difference')
    if motion<.03:reasons.append('static_window')
    if any(i<=x['frame']<i+n for x in a['face_alerts']) or any(j<=x['frame']<j+n for x in b['face_alerts']):reasons.append('face_alert')
    if p['session'].split('-')[1] in ['boxing','massage']:reasons.append('no_explicit_manipulated_object')
    stats.append([fraction,med,p95,motion]);counts['audited_windows']+=1
    for reason in reasons:counts[reason]+=1
    if reasons:counts['excluded_windows']+=1;continue
    counts['provisionally_accepted']+=1
    retained.append({**{k:v for k,v in p.items() if not k.startswith('runs_')},'input_start':i,'target_start':j,'frames':n,'common_hand_fraction':fraction,'background_chroma_median_difference':med,'background_chroma_p95_difference':p95,'minimum_motion':motion})
 report={'scope':'source QC probe, not frozen candidate index or formal output','decode_records':len(decode),'complete_decode':(R/'eligible_decode_census_summary.json').exists(),'counts':dict(counts),'activity_counts':dict(collections.Counter(x['session'].split('-')[1] for x in retained)),'subjects':len({x['session'].split('-')[0] for x in retained}),'metric_percentiles_0_5_50_95_100':np.percentile(stats,[0,5,50,95,100],axis=0).tolist() if stats else []}
 (R/'candidate_qc_probe.json').write_text(json.dumps(report,indent=2));(R/'candidate_qc_probe_rows.json').write_text(json.dumps(retained,separators=(',',':')));print(json.dumps(report))
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--audit-root',required=True);args=ap.parse_args();run(args.audit_root)
