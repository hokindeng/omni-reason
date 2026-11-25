"""Bounded pinned archive-member acquisition and create-only versioned Raw retention."""
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import struct
import time
import urllib.parse
import urllib.request
import zlib

import boto3
from botocore.exceptions import ClientError

REVISION='04365cc49f9b03211ade1a2fc83309a2b7fe9907'
BASE=f'https://huggingface.co/datasets/TencentARC/VPData/resolve/{REVISION}/'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


class Budget:
    def __init__(self,deadline,max_bytes):self.deadline=deadline;self.remaining=max_bytes;self.transferred=0
    def check(self,count=0):
        if time.time()>=self.deadline:raise ValueError('Deadline reached')
        if count>self.remaining:raise ValueError('Download byte budget exceeded')


def fetch_range(archive,start,count,budget):
    budget.check(count)
    name=archive['archive'];rel=PurePosixPath(name)
    if '..' in rel.parts or rel.is_absolute() or not name.startswith(('videovo_raw_videos/','videovo_masks/')) or not name.endswith('.zip'):
        raise ValueError('Unsafe archive identity')
    end=start+count-1;size=archive['archive_bytes']
    if count<=0 or start<0 or end>=size:raise ValueError('Archive range bounds')
    request=urllib.request.Request(BASE+name+f'?member_range={start}-{end}',headers={'Range':f'bytes={start}-{end}'})
    # Charge before request, conservatively including any failed transfer/retry.
    budget.remaining-=count;budget.transferred+=count
    with urllib.request.urlopen(request,timeout=min(60,max(1,budget.deadline-time.time()))) as response:
        if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
            raise ValueError('Exact Range/length required')
        data=response.read(count+1)
    if len(data)!=count:raise ValueError('Range body length mismatch')
    return data


def fetch_member(item,destination,budget):
    member=item['member'];rel=PurePosixPath(member['name']);destination=Path(destination)
    if rel.is_absolute() or '..' in rel.parts or member['directory']:raise ValueError('Unsafe member')
    if member['size']>512*1024**2 or member['compressed_size']>512*1024**2:raise ValueError('Member exceeds census-derived capacity')
    if destination.exists():
        data=destination.read_bytes()
    else:
        offset=member['header_offset'];head=fetch_range(item,offset,30,budget);fields=struct.unpack('<4s5H3I2H',head)
        if fields[0]!=b'PK\x03\x04' or fields[2]&1 or fields[3]!=member['compression']:raise ValueError('Invalid/encrypted ZIP header')
        n,e=fields[-2:];name=fetch_range(item,offset+30,n,budget)
        if name.decode('utf-8')!=member['name']:raise ValueError('ZIP member name mismatch')
        compressed=fetch_range(item,offset+30+n+e,member['compressed_size'],budget)
        if member['compression']==8:
            decoder=zlib.decompressobj(-15);data=decoder.decompress(compressed,member['size']+1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:raise ValueError('Invalid bounded deflate')
        elif member['compression']==0:data=compressed
        else:raise ValueError('Unsupported ZIP method')
    if len(data)!=member['size'] or f'{zlib.crc32(data):08x}'!=member['crc32']:raise ValueError('CRC/length mismatch')
    if not destination.exists():
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as stream:stream.write(data)
    return {'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}


def retain(client,bucket,key,path):
    path=Path(path);digest=sha(path);size=path.stat().st_size
    try:
        head=client.head_object(Bucket=bucket,Key=key,ChecksumMode='ENABLED')
    except ClientError as exc:
        if exc.response['ResponseMetadata']['HTTPStatusCode']!=404:raise
        with path.open('rb') as body:
            response=client.put_object(Bucket=bucket,Key=key,Body=body,ContentLength=size,IfNoneMatch='*',
                ServerSideEncryption='AES256',ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode(),
                Metadata={'sha256':digest,'source-revision':REVISION},
                Tagging=urllib.parse.urlencode({'Owner':'task-owner','Task':'Task_579'}))
        version=response['VersionId'];head=client.head_object(Bucket=bucket,Key=key,VersionId=version,ChecksumMode='ENABLED')
    else:version=head['VersionId']
    if head['ContentLength']!=size or head.get('Metadata',{}).get('sha256')!=digest or head.get('ServerSideEncryption')!='AES256':
        raise ValueError('Existing Raw differs; no overwrite allowed')
    actual=hashlib.sha256();read=0
    response=client.get_object(Bucket=bucket,Key=key,VersionId=version)
    with response['Body'] as body:
        for block in iter(lambda:body.read(4*1024**2),b''):actual.update(block);read+=len(block)
    if read!=size or actual.hexdigest()!=digest:raise ValueError('Raw exact-version readback mismatch')
    return {'uri':f's3://{bucket}/{key}?versionId={urllib.parse.quote(version,safe="")}','version_id':version,
            'bytes':size,'sha256':digest,'readback_verified':True}
