"""Seekable exact-VersionId S3 reader for bounded ZIP members."""
import io
class VersionedObject(io.RawIOBase):
 def __init__(self,client,bucket,record):
  self.client=client;self.bucket=bucket;self.key=record['key'];self.version=record['version_id'];self.p=0
  if not self.version or self.version=='null':raise ValueError('unversioned Raw refused')
  h=client.head_object(Bucket=bucket,Key=self.key,VersionId=self.version);self.size=h['ContentLength']
  if self.size!=record['bytes']or h['VersionId']!=self.version:raise ValueError('Raw binding mismatch')
 def seek(self,p,whence=0):
  p=p if whence==0 else self.p+p if whence==1 else self.size+p
  if p<0:raise ValueError('negative seek')
  self.p=p;return p
 def tell(self):return self.p
 def read(self,n=-1):
  n=min(self.size-self.p,n if n>=0 else self.size-self.p)
  if n<=0:return b''
  r=self.client.get_object(Bucket=self.bucket,Key=self.key,VersionId=self.version,Range=f'bytes={self.p}-{self.p+n-1}')
  try:b=r['Body'].read()
  finally:r['Body'].close()
  if len(b)!=n:raise IOError('short exact-version read')
  self.p+=n;return b
 def readable(self):return True
 def seekable(self):return True
