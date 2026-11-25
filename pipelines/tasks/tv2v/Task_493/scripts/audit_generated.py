"""Independently compare decoded Validation media with exact Raw physical values."""
import argparse,hashlib,json,math,subprocess,sys
from pathlib import Path
import numpy as np
from astropy.time import Time

def decoded(path):
    p=subprocess.Popen(['ffmpeg','-v','error','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        while True:
            pieces=[];n=0
            while n<512*512*3:
                b=p.stdout.read(512*512*3-n)
                if not b:break
                pieces.append(b);n+=len(b)
            if not n:break
            if n!=512*512*3:raise ValueError('truncated decoded frame')
            yield np.frombuffer(b''.join(pieces),dtype=np.uint8).reshape(512,512,3)
        if p.wait()!=0:raise ValueError(p.stderr.read().decode())
    finally:
        p.stdout.close();p.stderr.close()
        if p.poll() is None:p.kill();p.wait()

def main():
    a=argparse.ArgumentParser();a.add_argument('--task-root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--generation-report',type=Path,required=True);a.add_argument('--cache-dir',type=Path,required=True);a.add_argument('--report',type=Path,required=True);args=a.parse_args()
    sys.path.insert(0,str(args.task_root))
    from src.pipeline.source import Source
    from src.pipeline.pipeline import build_metadata,validate_sample
    from core.base import resolve_clean_commit
    commit=resolve_clean_commit(args.task_root.parents[2]);run=json.loads(args.generation_report.read_text());assert run['commit']==commit
    source=Source(args.task_root/'source_lock.json',args.cache_dir)
    candidates={c['sample_id']:c for c in source.candidates};results=[]
    aia_axes={};seen_times=set()
    for sample_id in run['selected_sample_ids']:
        c=candidates[sample_id];path=args.output/sample_id;local=json.loads((args.output/'.receipts'/f'{sample_id}.json').read_text())
        verified=validate_sample(path,build_metadata(source,c,commit),local)
        if c['year'] not in aia_axes:
            values=source.attrs('sdomlv2.zarr',c['year'],'171A')['T_OBS']
            instants=Time([v.rstrip('Z') for v in values],format='isot',scale='utc')
            times=np.rint(instants.tai.to_value('unix_tai')*1_000_000).astype(np.int64)
            order=np.argsort(times,kind='stable');sorted_times=times[order]
            unique,counts=np.unique(times,return_counts=True)
            aia_axes[c['year']]=(order,sorted_times,dict(zip(unique,counts)))
        order,times,counts=aia_axes[c['year']]
        for pair in c['pairs']:
            hmi=int(pair[5]);target=int(pair[6]);k=int(np.searchsorted(times,hmi))
            options=sorted((abs(int(times[j])-hmi),j) for j in (k-1,k) if 0<=j<len(times))
            assert options and options[0][0]<=60_000_000
            assert len(options)==1 or options[0][0]!=options[1][0]
            assert int(order[options[0][1]])==pair[3] and int(times[options[0][1]])==target and counts[target]==1
            for kind,t in (('HMI',hmi),('AIA',target)):
                assert (kind,t) not in seen_times;seen_times.add((kind,t))
        metrics={}
        for role in ('input','target'):
            frame_metrics=[];unique=set()
            for index,frame in enumerate(decoded(path/f'{role}_video.mp4')):
                assert index<81;pair=c['pairs'][index]
                # Independent fixed physical transform, without importing render.py.
                if role=='input':
                    arrays=[source.frame('sdomlv2_hmi.zarr',c['year'],ch,pair[i]) for i,ch in enumerate(('Bx','By','Bz'))]
                    expected=np.stack([np.clip((np.arcsinh(b.astype(np.float64)/100.0)/np.arcsinh(20.0)+1.0)*127.5,0,255).astype(np.uint8) for b in arrays],axis=-1)
                    expected[np.logical_and.reduce([b==0 for b in arrays])]=0
                else:
                    data=source.frame('sdomlv2.zarr',c['year'],'171A',pair[3])
                    assert np.isfinite(data).all() and (data>=0).all()
                    gray=np.clip(np.log1p(data.astype(np.float64))/np.log1p(5000.0)*255.0,0,255).astype(np.uint8)
                    expected=np.repeat(gray[:,:,None],3,axis=2)
                difference=frame.astype(np.float32)-expected.astype(np.float32)
                mae=float(np.abs(difference).mean());mse=float(np.square(difference).mean());psnr=99.0 if mse==0 else 10*math.log10(255**2/mse)
                assert mae<=12.0 and psnr>=23.0,(sample_id,role,index,mae,psnr)
                unique.add(hashlib.sha256(frame.tobytes()).hexdigest())
                frame_metrics.append({'frame':index,'mae_8bit':mae,'psnr_db':psnr})
            assert len(frame_metrics)==81 and len(unique)==81,(sample_id,role,len(unique))
            metrics[role]={'frames':81,'unique_decoded_frames':len(unique),'maximum_mae_8bit':max(v['mae_8bit'] for v in frame_metrics),'minimum_psnr_db':min(v['psnr_db'] for v in frame_metrics),'per_frame':frame_metrics}
        results.append({'sample_id':sample_id,'status':'PASS','files':verified['files'],'media':metrics,'independent_nearest_aia_pairs':81,'full_aia_year_rows_searched':len(times)})
        print(json.dumps({'sample_id':sample_id,'status':'PASS','max_mae':{k:v['maximum_mae_8bit'] for k,v in metrics.items()}}),flush=True)
    report={'status':'PASS','commit':commit,'sample_count':len(results),'audit':'Every decoded frame compared with an independent implementation of the fixed physical transform over exact-version Raw; byte receipts and full metadata revalidated','limits':{'maximum_mae_8bit':12.0,'minimum_psnr_db':23.0,'distinct_decoded_frames_per_video':81},'results':results,'human_review':'NOT_PERFORMED'}
    with args.report.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
