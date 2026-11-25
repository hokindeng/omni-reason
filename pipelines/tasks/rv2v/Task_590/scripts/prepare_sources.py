import boto3,hashlib,io,json,re,tarfile,collections,concurrent.futures,time,gzip,os
from pathlib import Path
from PIL import Image
import argparse
ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
R=args.output;R.mkdir(parents=True,exist_ok=True)
KEY='raw/taxonomy/Task_391_language_grounded_multi_object_grasp_video_generation_data-pipeline/payloads/archives/dex-ycb-20210415.tar.gz'
VERSION='YMGm9q44lzqRWVcImVDuWlpxDhUF_oL0';EXPECTED='f5b8d68cefde1cba71590ce1f2ed15ff611e0bf6001faea7e4396b5684942f8e';SIZE=127611213470
PAT=re.compile(r'^(202\d{5}-subject-\d{2})/(202\d{5}_\d{6})/(\d{12})/color_(\d{6})\.jpg$')
class HashReader:
 def __init__(self,body):self.body=body;self.h=hashlib.sha256();self.n=0
 def read(self,n=-1):
  b=self.body.read(n);self.h.update(b);self.n+=len(b);return b
 def seekable(self):return False
def save_rgb(arg):
 name,data=arg;m=PAT.fullmatch(name);p=R/'rgb'/name
 with Image.open(io.BytesIO(data)) as im:
  im.load();assert im.size==(640,480) and im.mode=='RGB'
 digest=hashlib.sha256(data).hexdigest();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.stat().st_size==len(data) and hashlib.sha256(p.read_bytes()).hexdigest()==digest
 else:p.write_bytes(data)
 return {'path':name,'bytes':len(data),'sha256':digest,'subject':m[1],'episode':m[2],'camera':m[3],'frame':int(m[4])}
start=time.time();groups=collections.defaultdict(lambda:collections.defaultdict(set));pending=[];count=0;members=0;skipped_types=collections.Counter();errors=[]
s=boto3.client('s3');body=s.get_object(Bucket='__OMNI_TV2V_BUCKET__',Key=KEY,VersionId=VERSION)['Body'];reader=HashReader(body)
try:
 from isal import igzip
 compressed=igzip.IGzipFile(fileobj=reader,mode='rb');decoder='isal'
except ImportError:compressed=gzip.GzipFile(fileobj=reader,mode='rb');decoder='stdlib-gzip'
print('START',decoder,flush=True)
with (R/'rgb-inventory.jsonl').open('x') as inventory,concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 def finish(future):
  global count
  try:
   d=future.result();groups[d['subject']+'/'+d['episode']][d['camera']].add(d['frame']);inventory.write(json.dumps(d,separators=(',',':'))+'\n');count+=1
  except Exception as e:errors.append(type(e).__name__+': '+str(e)[:200])
 with tarfile.open(fileobj=compressed,mode='r|') as archive:
  for m in archive:
   members+=1;name=m.name.removeprefix('./')
   if name.startswith('dex-ycb-20210415/'):name=name[len('dex-ycb-20210415/'):]
   if PAT.fullmatch(name):
    if not m.isfile() or m.issym() or m.islnk() or m.sparse is not None:raise ValueError('Invalid retained RGB member '+name)
    pending.append(pool.submit(save_rgb,(name,archive.extractfile(m).read())))
    if len(pending)>=32:finish(pending.pop(0))
   elif re.fullmatch(r'202\d{5}-subject-\d{2}/202\d{5}_\d{6}/meta.yml',name):
    if not m.isfile():raise ValueError('Non-regular episode metadata')
    p=R/'rgb'/name;p.parent.mkdir(parents=True,exist_ok=True);data=archive.extractfile(m).read()
    if p.exists() and p.read_bytes()!=data:raise ValueError('Metadata cache collision')
    p.write_bytes(data)
   elif m.issym() or m.islnk():skipped_types['unused_link_headers_never_followed']+=1
   if members%25000==0:
    inventory.flush();p={'members':members,'rgb_decoded':count,'compressed_bytes':reader.n,'total_compressed_bytes':SIZE,'episodes':len(groups),'elapsed_s':round(time.time()-start)};(R/'progress.json').write_text(json.dumps(p));print(json.dumps(p),flush=True)
 for f in pending:finish(f)
 # Read through gzip trailer to validate CRC and through the source to verify exact bytes/hash.
 while compressed.read(8*1024*1024):pass
 while reader.read(8*1024*1024):pass
body.close();assert reader.n==SIZE and reader.h.hexdigest()==EXPECTED,('archive identity mismatch',reader.n,reader.h.hexdigest())
if errors:raise RuntimeError('RGB decode errors: '+str(errors[:12]))
rows=[];source_rows=[]
for seq,cameras in sorted(groups.items()):
 subject_num=int(seq.split('/')[0][-2:]);seqlist=sorted(k for k in groups if k.split('/')[0]==seq.split('/')[0]);ordinal=seqlist.index(seq)
 split='train' if ordinal%5!=4 else 'val' if subject_num<=2 else 'test'
 for a in sorted(cameras):
  for b in sorted(cameras):
   if a==b:continue
   common=sorted(cameras[a]&cameras[b]);starts=[n for n in common if all(n+j in cameras[a] and n+j in cameras[b] for j in range(60))]
   if not starts:continue
   start_frame=starts[len(starts)//2]
   rows.append(dict(source_id=seq,split=split,input_camera=a,target_camera=b,start_frame=start_frame,frame_count=60))
 source_rows.append({'source_id':seq,'split':split,'cameras':{k:len(v) for k,v in sorted(cameras.items())}})
with (R/'candidates.jsonl').open('w') as f:
 for i,row in enumerate(rows,1):f.write(json.dumps({'ordinal':i,**row},separators=(',',':'))+'\n')
(R/'episode-census.json').write_text(json.dumps(source_rows,indent=2))
summary={'archive_version_id':VERSION,'archive_sha256':reader.h.hexdigest(),'archive_bytes':reader.n,'gzip_crc':'PASS','members':members,'decoded_rgb_frames':count,'episodes':len(groups),'subjects':len(set(k.split('/')[0] for k in groups)),'accepted_pair_candidates':len(rows),'split_counts':dict(collections.Counter(x['split'] for x in rows)),'ignored_headers':dict(skipped_types),'policy':'one centered complete 60-frame window per ordered distinct-camera pair per episode; official DexYCB s0 whole-episode split','candidates_sha256':hashlib.sha256((R/'candidates.jsonl').read_bytes()).hexdigest()}
(R/'census-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
