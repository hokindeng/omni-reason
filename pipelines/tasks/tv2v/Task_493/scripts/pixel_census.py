"""Full-source pixel census and create-only retention of metadata-eligible chunks."""
import argparse,base64,collections,concurrent.futures,gzip,hashlib,json,os,sqlite3,threading,time
from pathlib import Path
import boto3,numpy as np,numcodecs
from botocore.config import Config
from botocore import UNSIGNED
from botocore.exceptions import ClientError

ROOT=Path('/opt/task493')
SOURCE_ROOT='contrib/fdl-sdoml/fdl-sdoml-v2/'
DEST='raw/taxonomy/Task_493_hmi_vector_magnetic_field_to_aia_171_euv_translation_data-pipeline/'
EXPECTED_INVENTORY='772bf6eb809d0f6c052247b6ba33ca7787e5d1d843cb198f0ee464dad998fa8d'
SOURCE=boto3.client('s3',region_name='us-east-1',config=Config(signature_version=UNSIGNED,retries={'max_attempts':5},max_pool_connections=12))
TARGET=boto3.client('s3',region_name='us-east-2',config=Config(retries={'max_attempts':5},max_pool_connections=12))
numcodecs.blosc.set_nthreads(1)

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(data);os.replace(tmp,path)

def get_bytes(client,**kwargs):
    r=client.get_object(**kwargs)
    try:b=r['Body'].read()
    finally:r['Body'].close()
    assert len(b)==r['ContentLength']
    return b,r

def work(record,needed,shapes):
    relative=record['key'][len(SOURCE_ROOT):]
    store,year,channel,chunk=relative.split('/')
    chunk_index=int(chunk.split('.')[0]);array_key=f'{store}/{year}/{channel}'
    output=ROOT/'evidence/pixel-chunks'/(relative+'.json.gz')
    if output.exists():
        result=json.loads(gzip.decompress(output.read_bytes()))
        assert result['source']==record and result['retain_required']==(relative in needed)
        return result
    assert 0<record['size']<128*1024*1024
    target_key=DEST+relative;head=None;retain=relative in needed
    if retain:
        try:head=TARGET.head_object(Bucket='__OMNI_TV2V_BUCKET__',Key=target_key)
        except ClientError as e:
            if e.response['Error']['Code'] not in ('404','NoSuchKey','NotFound'):raise
    if head:
        md=head.get('Metadata',{})
        assert head['ContentLength']==record['size'] and md.get('source-key')==record['key'] and md.get('source-etag')==record['etag'].strip('"')
        version=head.get('VersionId');assert version and version!='null'
        payload,read=get_bytes(TARGET,Bucket='__OMNI_TV2V_BUCKET__',Key=target_key,VersionId=version)
        sha=hashlib.sha256(payload).hexdigest();assert sha==md['sha256']
        created=False
    else:
        payload,read=get_bytes(SOURCE,Bucket='gov-nasa-hdrl-data1',Key=record['key'],IfMatch='"'+record['etag'].strip('"')+'"')
        assert read['ETag'].strip('"')==record['etag'].strip('"') and len(payload)==record['size']
        sha=hashlib.sha256(payload).hexdigest();version=None;created=False
        if retain:
            r=TARGET.put_object(Bucket='__OMNI_TV2V_BUCKET__',Key=target_key,Body=payload,IfNoneMatch='*',ServerSideEncryption='AES256',ChecksumSHA256=base64.b64encode(bytes.fromhex(sha)).decode(),Metadata={'source-bucket':'gov-nasa-hdrl-data1','source-key':record['key'],'source-etag':record['etag'].strip('"'),'sha256':sha},Tagging='Task=Task_493&Owner=task-owner')
            version=r.get('VersionId');assert version and version!='null'
            payload,read=get_bytes(TARGET,Bucket='__OMNI_TV2V_BUCKET__',Key=target_key,VersionId=version)
            assert hashlib.sha256(payload).hexdigest()==sha and len(payload)==record['size'];created=True
    if retain:
        assert read['VersionId']==version and read.get('ServerSideEncryption')=='AES256'
    # Decode exact-version readback for retained chunks, conditional source bytes otherwise.
    shape=shapes[array_key];count=min(15,shape[0]-chunk_index*15)
    decoded=numcodecs.Blosc().decode(payload)
    assert len(decoded)==15*512*512*4
    frames=np.frombuffer(decoded,dtype='<f4').reshape(15,512,512)[:count]
    rows=[]
    for offset,f in enumerate(frames):
        finite=np.isfinite(f);good=f[finite];nonzero=int(np.count_nonzero(f))
        reason=None
        if not finite.all():reason='nonfinite_pixel'
        elif not nonzero:reason='all_zero_frame'
        elif np.ptp(f)==0:reason='constant_frame'
        elif channel=='171A' and float(f.min())<0:reason='negative_aia'
        elif channel!='171A' and float(np.abs(f).max())>=1e6:reason='hmi_sentinel_extreme'
        clip=np.abs(good)>2000 if channel!='171A' else good>5000
        rows.append({'index':chunk_index*15+offset,'sha256':hashlib.sha256(f.tobytes()).hexdigest(),'valid':reason is None,'reason':reason,'finite':int(finite.sum()),'nonzero':nonzero,'min':float(good.min()) if good.size else None,'max':float(good.max()) if good.size else None,'mean_abs':float(np.abs(good).mean(dtype=np.float64)) if good.size else None,'display_clip_pixels':int(clip.sum())})
    result={'source':record,'relative':relative,'array':array_key,'sha256':sha,'retain_required':retain,'target_key':target_key if retain else None,'version_id':version,'full_readback_verified':retain,'created_this_attempt':created,'frames':rows}
    atomic(output,gzip.compress(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--max-chunks',type=int);a=p.parse_args()
    raw=(ROOT/'ops/full-inventory.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED_INVENTORY
    inventory=[json.loads(line) for line in raw.splitlines()]
    records=[r for r in inventory if r['key'].rsplit('/',1)[-1][0].isdigit()]
    assert len(records)==143448
    shapes={}
    for path in (ROOT/'data/raw').glob('*/*/*/.zarray'):shapes[str(path.parent.relative_to(ROOT/'data/raw'))]=json.loads(path.read_text())['shape']
    assert len(shapes)==44
    needed=set()
    for year in range(2010,2021):
        pairs=np.load(ROOT/f'evidence/census/{year}-metadata-pairs.npz')['pairs']
        for col,ch in enumerate(('Bx','By','Bz','171A')):
            store='sdomlv2.zarr' if ch=='171A' else 'sdomlv2_hmi.zarr'
            needed.update(f'{store}/{year}/{ch}/{int(i)}.0.0' for i in np.unique(pairs[:,col]//15))
    # Retain previously inspected representatives even if not metadata-eligible.
    for path in (ROOT/'evidence/raw-receipts').glob('*/*/*/*.0.0.json'):
        needed.add(str(path.relative_to(ROOT/'evidence/raw-receipts'))[:-5])
    plan={'source_objects':len(records),'source_bytes':sum(r['size'] for r in records),'retained_chunks':len(needed),'retained_bytes':sum(r['size'] for r in records if r['key'][len(SOURCE_ROOT):] in needed),'workers':a.workers,'inventory_sha256':EXPECTED_INVENTORY}
    atomic(ROOT/'evidence/pixel-census-plan.json',json.dumps(plan,indent=2).encode());print(json.dumps(plan),flush=True)
    if a.max_chunks:records=records[:a.max_chunks]
    started=time.time();done=0;size=0;retained=0;errors=[]
    # Consume bounded batches so outstanding futures do not accumulate corpus data.
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for start in range(0,len(records),a.workers*4):
            batch=records[start:start+a.workers*4]
            futures={pool.submit(work,r,needed,shapes):r for r in batch}
            for future in concurrent.futures.as_completed(futures):
                try:r=future.result()
                except Exception as exc:
                    errors.append({'key':futures[future]['key'],'error':repr(exc)})
                    atomic(ROOT/'evidence/pixel-census-errors.json',json.dumps(errors,indent=2).encode())
                    raise
                done+=1;size+=r['source']['size'];retained+=bool(r['version_id'])
            if done%256==0 or done==len(records):
                progress={'done':done,'total':len(records),'read_source_bytes':size,'retained_chunks':retained,'elapsed_seconds':time.time()-started,'effective_MB_s':size/max(time.time()-started,1)/1e6}
                atomic(ROOT/'evidence/pixel-census-progress.json',json.dumps(progress).encode());print(json.dumps(progress),flush=True)
    if a.max_chunks:
        print('BOUNDED_REHEARSAL_COMPLETE_NOT_FULL_CENSUS',flush=True);return
    # Full completion marker requires every planned per-chunk checkpoint; downstream
    # consolidation still audits per-frame coverage and duplicate decoded bytes.
    atomic(ROOT/'evidence/pixel-read-complete.json',json.dumps({'status':'ALL_SOURCE_CHUNKS_READ','objects':done,'bytes':size,'retained_chunks':retained,'seconds':time.time()-started,'inventory_sha256':EXPECTED_INVENTORY}).encode())

if __name__=='__main__':main()
