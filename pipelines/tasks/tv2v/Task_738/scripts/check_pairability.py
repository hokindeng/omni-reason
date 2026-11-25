"""QC temporary Target derivability for all natural sources; no Full pairs are made."""
import argparse,concurrent.futures,hashlib,json,pathlib,sys,tempfile
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline.source import sha,probe
from src.pipeline.normalization import descriptor,normalize,quality,alignment,POLICY
p=argparse.ArgumentParser();p.add_argument('--census',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();d=json.load(open(a.census));cache=pathlib.Path(a.cache);receipts=cache.parent/'pairability-receipts-v2';receipts.mkdir(exist_ok=True)
def check(row):
 if row['status']=='error' or 'AIGC_video' in row['tasks']:return row
 p=cache/(row['id']+'.mp4');receipt=receipts/(row['id']+'.json')
 if receipt.exists():
  result=json.loads(receipt.read_text())
  if result.get('object')==row['object'] and result.get('pairability',{}).get('policy')==POLICY:return result
 if sha(p)!=row['object']['sha256']:raise ValueError('Raw SHA changed')
 rh,rt=descriptor(p);m=row['media'];reason=None
 if len(rh)<10:reason='fewer-than-10-decoded-frames'
 elif len(set(rh))<3:reason='frozen-or-static-sequence'
 elif rt[-1]>30.1 or m['duration']>30.1:reason='actual-duration-over-30s'
 elif m['width']%2 or m['height']%2:reason='odd-geometry'
 row['decoded_sequence_sha256']=hashlib.sha256(('\n'.join(rh)).encode()).hexdigest();row['unique_decoded_frames']=len(set(rh));row['native_media']=dict(m)
 if reason:
  row.update(status='excluded',reason=reason);receipt.write_text(json.dumps(row,indent=2)+'\n');return row
 with tempfile.TemporaryDirectory(dir=cache.parent,prefix='pairability-') as td:
  target=pathlib.Path(td)/'target.mp4';normalize(p,target);th,tt=descriptor(target);q=quality(p,target);err=alignment(rt,tt);tm=probe(target)
  ok=err is not None and err<=.001 and q['average']>=42 and q['min']>=35 and tm['width']==m['width'] and tm['height']==m['height']
  row['pairability']={'policy':POLICY,'pass':ok,'source_frames':len(rh),'target_frames':len(th),'maximum_timestamp_error_seconds':err,'source_to_target_psnr_db':q,'target_sha256':sha(target)}
  tm['num_frames']=len(th);row['media']=tm;row.update(status='eligible' if ok else 'excluded',reason=None if ok else 'normalization-quality-or-alignment-failed')
 receipt.write_text(json.dumps(row,indent=2)+'\n');print(json.dumps({'id':row['id'],'pairable':ok}),flush=True);return row
with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:d['rows']=list(ex.map(check,d['rows']))
d['eligible_count']=sum(r['status']=='eligible' for r in d['rows']);d['pairability_policy']=POLICY+'; same decoded count/order; relative timestamps <=1ms; source-target mean PSNR >=42dB and worst-frame >=35dB';pathlib.Path(a.output).write_text(json.dumps(d,indent=2)+'\n')
