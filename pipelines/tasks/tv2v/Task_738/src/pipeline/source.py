"""Anonymous bounded ZIP-member ingestion with CRC, SHA and versioned S3 provenance."""
import concurrent.futures, hashlib, json, os, pathlib, struct, subprocess, time, urllib.request, zlib
from fractions import Fraction
from .config import ROOT, RAW_PREFIX

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def probe(p):
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-select_streams','v:0','-count_frames','-show_entries','stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,duration','-of','json',str(p)]))['streams'][0]
    return dict(width=d['width'],height=d['height'],fps=float(Fraction(d['avg_frame_rate'])),num_frames=int(d['nb_read_frames']),duration=float(d['duration']),codec=d['codec_name'],pixel_format=d['pix_fmt'])

def download_member(index,row,path):
    z=row['zip']
    if path.exists():
        data=path.read_bytes()
        if len(data)!=z['size'] or zlib.crc32(data)!=z['crc32']:raise ValueError('existing Raw mismatch')
        return
    for attempt in range(4):
        try:
            offset=z['offset']; end=offset+z['compressed_size']+2048
            req=urllib.request.Request(index['url']+'?task738-member='+row['id'],headers={'Range':f'bytes={offset}-{end}'})
            with urllib.request.urlopen(req,timeout=90) as r:
                if r.status!=206 or int(r.headers['Content-Range'].split()[1].split('-')[0])!=offset:raise ValueError('server ignored range')
                data=r.read(z['compressed_size']+2049)
            h=struct.unpack('<4s5H3L2H',data[:30]); start=30+h[-2]+h[-1]
            if h[0]!=b'PK\x03\x04' or data[30:30+h[-2]].decode()!=z['name']:raise ValueError('ZIP identity mismatch')
            packed=data[start:start+z['compressed_size']]
            data=zlib.decompress(packed,-15) if z['compression']==8 else packed
            if len(data)!=z['size'] or zlib.crc32(data)!=z['crc32']:raise ValueError('ZIP CRC/size mismatch')
            tmp=path.with_suffix('.part');tmp.write_bytes(data);os.replace(tmp,path);return
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)

def put_file(s3,path,key):
    digest=sha(path)
    try:
        h=s3.head_object(Bucket='__OMNI_TV2V_BUCKET__',Key=key)
    except s3.exceptions.ClientError as e:
        if e.response['Error']['Code'] not in ('404','NoSuchKey'):raise
        h=None
    if h:
        if h['ContentLength']!=path.stat().st_size or h.get('Metadata',{}).get('sha256')!=digest:raise ValueError('S3 key collision: '+key)
        version=h['VersionId']
    else:
        with path.open('rb') as f:
            result=s3.put_object(Bucket='__OMNI_TV2V_BUCKET__',Key=key,Body=f,IfNoneMatch='*',ServerSideEncryption='AES256',Metadata={'sha256':digest},Tagging='Task=Task_738&Owner=task-owner')
        version=result['VersionId']
    # Read exact retained version, not just its ETag.
    body=s3.get_object(Bucket='__OMNI_TV2V_BUCKET__',Key=key,VersionId=version)['Body'];h=hashlib.sha256()
    for chunk in iter(lambda:body.read(1024*1024),b''):h.update(chunk)
    if h.hexdigest()!=digest:raise ValueError('S3 readback mismatch')
    return {'uri':f's3://__OMNI_TV2V_BUCKET__/{key}?versionId={version}','version_id':version,'sha256':digest,'size_bytes':path.stat().st_size}

def census(cache,output,workers=4,limit=None):
    import boto3
    index=json.loads((ROOT/'config/source-index.json').read_text());rows=sorted(index['candidates'],key=lambda r:int(r['id']))
    if limit is not None:rows=rows[:limit]
    cache=pathlib.Path(cache);cache.mkdir(parents=True,exist_ok=True)
    receipts=cache/'receipts';receipts.mkdir(exist_ok=True)
    s3=boto3.client('s3',region_name='us-east-1');started=time.monotonic()
    def run(row):
        record=receipts/(row['id']+'.json')
        if record.exists():
            saved=json.loads(record.read_text())
            if saved['status']!='error':return saved
        p=cache/(row['id']+'.mp4');t=time.monotonic()
        try:
            download_member(index,row,p);m=probe(p)
            decoded=subprocess.check_output(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(p),'-map','0:v:0','-an','-f','framemd5','-'],text=True)
            frame_hashes=[line.rsplit(',',1)[-1].strip() for line in decoded.splitlines() if line and not line.startswith('#')]
            decoded_sha=hashlib.sha256(('\n'.join(frame_hashes)).encode()).hexdigest()
            reason='publisher-labelled-AIGC-video' if 'AIGC_video' in row['tasks'] else None
            if m['num_frames']<10:reason='fewer-than-10-frames'
            if len(set(frame_hashes))<3:reason='frozen-or-static-sequence'
            if m['duration']>30.1:reason='actual-duration-over-30s'
            if m['width']%2 or m['height']%2:reason='odd-geometry'
            # Reduced grayscale temporal fingerprints support duplicate/overlap grouping.
            hashes=[]
            for frac in [.1,.3,.5,.7,.9]:
                raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-ss',str(m['duration']*frac),'-i',str(p),'-frames:v','1','-vf','scale=32:32,format=gray','-f','rawvideo','-'])
                if len(raw)!=1024:raise ValueError('missing temporal probe')
                avg=sum(raw)/len(raw);bits=''.join('1' if x>=avg else '0' for x in raw);hashes.append(hex(int(bits,2))[2:].zfill(256))
            r={**row,'media':m,'status':'excluded' if reason else 'eligible','reason':reason,'object':put_file(s3,p,RAW_PREFIX+'Video/'+row['id']+'.mp4'),'decoded_sequence_sha256':decoded_sha,'unique_decoded_frames':len(set(frame_hashes)),'temporal_ahash':hashes,'seconds':round(time.monotonic()-t,3)}
        except Exception as e:r={**row,'status':'error','error':str(e)}
        record.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'id':row['id'],'status':r['status']}),flush=True);return r
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:results=list(ex.map(run,rows))
    seen={};retained=[]
    for r in results:
        if r['status']!='eligible':continue
        h=r['object']['sha256']
        if h in seen:r.update(status='excluded',reason='byte-duplicate',duplicate_of=seen[h])
        else:seen[h]=r['id'];retained.append(r)
    report={'schema':'task738-source-census/1','revision':index['revision'],'selection':index['selection'],'candidate_count':len(rows),'eligible_count':len(retained),'elapsed_seconds':time.monotonic()-started,'rows':results}
    pathlib.Path(output).write_text(json.dumps(report,indent=2)+'\n');return report
