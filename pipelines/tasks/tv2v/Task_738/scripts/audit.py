"""Independent full decode/frame identity/timestamp audit of generated Validation."""
import argparse,hashlib,json,re,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import validate_sample,source_file
from src.pipeline.source import sha,probe
from core.base import resolve_clean_commit
from src.pipeline.config import ROOT,INPUT_TARGET_MIN_AVG_PSNR_DB,INPUT_TARGET_MAX_AVG_PSNR_DB
from src.pipeline.normalization import descriptor,quality,alignment
p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',required=True);p.add_argument('--report',required=True);a=p.parse_args();rows={r['id']:r for r in json.load(open(a.inventory))['rows']};commit=resolve_clean_commit(ROOT.parents[2]);results=[]
for folder in sorted(Path(a.output).iterdir()):
    sid=str(int(folder.name.rsplit('_',1)[-1]));r=rows[sid];raw=source_file(r,a.cache);hashes=validate_sample(folder,r,commit)
    ih,it=descriptor(folder/'input_video.mp4');th,tt=descriptor(folder/'target_video.mp4');rh,rt=descriptor(raw)
    q=quality(raw,folder/'target_video.mp4')
    if q['average']<42 or q['min']<35:raise ValueError('Target normalization quality')
    if ih==th:raise ValueError('no added compression: '+sid)
    ts=[rt,it,tt]
    if not len(ts[0])==len(ts[1])==len(ts[2]):raise ValueError('timestamp length mismatch')
    error=max(abs(x-y) for x,y in zip(ts[0],ts[1]))
    if error>.001 or max(abs(x-y) for x,y in zip(ts[0],ts[2]))>.001:raise ValueError('timestamp drift')
    # PSNR bounds catch imperceptible and destructively strong compression. Human
    # review still decides whether the text-rich content remains usable.
    pr=subprocess.run(['ffmpeg','-hide_banner','-threads','1','-i',str(folder/'input_video.mp4'),'-threads','1','-i',str(folder/'target_video.mp4'),'-lavfi','psnr','-f','null','-'],check=True,capture_output=True,text=True)
    psnr=[l for l in pr.stderr.splitlines() if 'PSNR' in l][-1]
    match=re.search(r'average:([0-9.]+)',psnr)
    if not match:raise ValueError('missing Input/Target average PSNR: '+sid)
    compression_average=float(match.group(1))
    if not INPUT_TARGET_MIN_AVG_PSNR_DB<=compression_average<=INPUT_TARGET_MAX_AVG_PSNR_DB:
        raise ValueError(f'Input/Target compression visibility out of range for {sid}: {compression_average}')
    results.append({'sample_id':folder.name,'source_id':sid,'frames':len(th),'target_normalization_verified':True,'source_to_target_psnr_db':q,'different_input_frames':sum(x!=y for x,y in zip(ih,th)),'maximum_timestamp_error_seconds':error,'unique_target_frames':len(set(th)),'input_to_target_psnr_db':{'average':compression_average,'required_range':[INPUT_TARGET_MIN_AVG_PSNR_DB,INPUT_TARGET_MAX_AVG_PSNR_DB],'raw':psnr},'hashes':hashes})
Path(a.report).write_text(json.dumps({'schema':'task738-media-audit/1','commit':commit,'samples':results,'status':'PASS'},indent=2)+'\n');print('PASS',len(results))
