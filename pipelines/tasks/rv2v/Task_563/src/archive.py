"""Version-pinned streamed archive extraction, with complete compressed-part SHA checks."""
import io,json,hashlib,tarfile
from pathlib import Path
import boto3,zstandard
from src.source import inventory,sha,REV,MANIFEST
class Parts(io.RawIOBase):
 def __init__(self,client,parts):self.client=client;self.parts=iter(parts);self.body=None;self.current=None;self.h=None;self.n=0
 def readable(self):return True
 def readinto(self,buffer):
  while True:
   if self.body is None:
    self.current=next(self.parts,None)
    if self.current is None:return 0
    self.body=self.client.get_object(Bucket='__OMNI_TV2V_BUCKET__',Key=self.current['key'],VersionId=self.current['version_id'])['Body'];self.h=hashlib.sha256();self.n=0
   b=self.body.read(len(buffer))
   if b:
    self.h.update(b);self.n+=len(b);buffer[:len(b)]=b;return len(b)
   self.body.close();self.body=None
   if self.n!=self.current['bytes'] or self.h.hexdigest()!=self.current['sha256']:raise ValueError('compressed source part hash mismatch')
def extract(rows,cache):
 cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
 wanted={r[k] for r in rows for k in ['content','reference','target']}
 lock=cache/'cache-manifest.json';digest=sha(MANIFEST)
 if lock.exists():
  old=json.loads(lock.read_text());assert old['source_inventory_sha256']==digest
  if wanted<=set(old['members']) and all(sha(cache/p)==old['members'][p]['sha256'] for p in wanted):return lock
  raise ValueError('cache is incomplete for selection; choose fresh cache directory')
 client=boto3.client('s3',region_name='us-east-2');parts=[v for k,v in sorted(inventory().items()) if k.startswith('CamCloneDataset.part')]
 stream=io.BufferedReader(Parts(client,parts),buffer_size=4*1024*1024);found={}
 with zstandard.ZstdDecompressor().stream_reader(stream,closefd=False) as decoded:
  with tarfile.open(fileobj=decoded,mode='r|') as tar:
   for member in tar:
    name=member.name.removeprefix('./')
    if name not in wanted:continue
    if not member.isfile():raise ValueError('requested member is not regular')
    out=cache/name;out.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(member) as src, out.open('xb') as dst:
     for b in iter(lambda:src.read(4*1024*1024),b''):dst.write(b)
    found[name]={'bytes':out.stat().st_size,'sha256':sha(out)}
  while decoded.read(4*1024*1024):pass
 while stream.read(4*1024*1024):pass
 if set(found)!=wanted:raise ValueError('missing source members')
 lock.write_text(json.dumps({'revision':REV,'source_inventory_sha256':digest,'members':found},indent=2)+'\n')
 return lock
