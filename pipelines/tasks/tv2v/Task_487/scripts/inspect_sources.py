import pathlib,json,hashlib,zipfile,subprocess,concurrent.futures,collections,threading,math
from fractions import Fraction
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--metadata-root',required=True);ap.add_argument('--archive-root',required=True);ap.add_argument('--output-root',required=True);ap.add_argument('--ffprobe',required=True);a=ap.parse_args()
R=pathlib.Path(a.output_root);R.mkdir(parents=True,exist_ok=True)
META=pathlib.Path(a.metadata_root)
FF=a.ffprobe
S=pathlib.Path(a.archive_root)
def inspect(item):
 ex,k,labels,split=item
 with zipfile.ZipFile(S/(ex+'.zip')) as z:
  data=z.read('videos/'+k+'.mp4')
 p=R/(ex+'-'+k+'.mp4');p.write_bytes(data)
 try:
  d=json.loads(subprocess.check_output([FF,'-v','error','-threads','1','-count_frames','-show_streams','-show_format','-of','json',str(p)],stderr=subprocess.PIPE))
  v=next(s for s in d['streams'] if s['codec_type']=='video')
  fps=float(Fraction(v['avg_frame_rate']));n=int(v['nb_read_frames']);dur=float(v.get('duration',d['format']['duration']))
  max_end=max([b for vv in labels.values() for a,b in vv]+[0])
  return dict(exercise=ex,key=k,labels=labels,official_split=split,group_id=ex+'/'+k.split('_')[0],bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),width=v['width'],height=v['height'],fps=fps,fps_rational=v['avg_frame_rate'],r_frame_rate=v['r_frame_rate'],frames=n,duration=dur,start_time=v.get('start_time'),max_annotation_end=max_end,annotation_excess=max(0,max_end-dur),nb_frames=v.get('nb_frames'),pixel_format=v.get('pix_fmt'),audio=any(s['codec_type']=='audio' for s in d['streams']))
 except Exception as e:return dict(exercise=ex,key=k,error=str(e)[:300])
 finally:p.unlink()
items=[];extra={}
for ex in ['OHP','Squat']:
 b=META/ex/'Labeled_Dataset';lab={p.stem:json.loads(p.read_text()) for p in sorted((b/'Labels').glob('*.json'))}
 ids=set.intersection(*(set(v) for v in lab.values()));splits={}
 for s in ['train','val','test']:
  for k in json.loads((b/'Splits'/(s+'_keys.json')).read_text()):
   assert k not in splits;splits[k]=s
 with zipfile.ZipFile(S/(ex+'.zip')) as z:
  names=set(z.namelist());missing=[k for k in ids if 'videos/'+k+'.mp4' not in names]
  assert not missing,missing
  extra[ex]=sorted(n for n in names if n not in ['videos/'+k+'.mp4' for k in ids])
 for k in sorted(ids):items.append((ex,k,{n:v[k] for n,v in lab.items()},splits[k]))
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 rows=[]
 for row in pool.map(inspect,items):
  rows.append(row)
  if len(rows)%500==0:print('CENSUS',len(rows),flush=True)
(R/'source-census.json').write_text(json.dumps(rows,indent=2))
(R/'unlabeled-archive-members.json').write_text(json.dumps(extra,indent=2))
valid=[r for r in rows if 'error' not in r]
summary={'count':len(rows),'decoded':len(valid),'failures':[r for r in rows if 'error' in r],'fps':dict(collections.Counter(r['fps_rational'] for r in valid)),'dimensions':dict(collections.Counter(str((r['width'],r['height'])) for r in valid)),'duration_min':min(r['duration'] for r in valid),'duration_max':max(r['duration'] for r in valid),'annotation_excess_count':sum(r['annotation_excess']>0 for r in valid),'annotation_excess_large':[{'key':r['key'],'exercise':r['exercise'],'duration':r['duration'],'excess':r['annotation_excess']} for r in valid if r['annotation_excess']>1/r['fps']+.001],'duplicate_hashes':len(valid)-len({r['sha256'] for r in valid})}
(R/'census-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
