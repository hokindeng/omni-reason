"""Task-scoped create-only versioned object retention and complete readback."""
from __future__ import annotations
import base64, hashlib, json, mimetypes
from pathlib import Path
from urllib.parse import urlencode
from botocore.exceptions import ClientError
from src.config import TASK_ID, TASK_NAME
BUCKET = '__OMNI_TV2V_BUCKET__'
TASK = TASK_ID + '_' + TASK_NAME

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def put_verified(client, key, path, role, extra=None):
    allowed=('raw/taxonomy/'+TASK+'_data-pipeline/', 'validation/'+TASK+'/', 'evidence/'+TASK+'/')
    if not key.startswith(allowed): raise ValueError('Foreign task namespace')
    path=Path(path); digest=sha(path); size=path.stat().st_size
    metadata={'task-id':TASK_ID,'sha256':digest,'artifact-role':role,**(extra or {})}
    tags={'Owner':'task-owner','Task':TASK_ID}
    try:
        h=client.head_object(Bucket=BUCKET,Key=key,ChecksumMode='ENABLED');version=h.get('VersionId');status='verified-existing'
    except ClientError as e:
        if e.response['Error']['Code'] not in ('404','NoSuchKey','NotFound'): raise
        res=client.put_object(Bucket=BUCKET,Key=key,Body=path.read_bytes(),IfNoneMatch='*',ServerSideEncryption='AES256',ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode(),ContentType=mimetypes.guess_type(path.name)[0] or 'application/octet-stream',Metadata=metadata,Tagging=urlencode(tags))
        version=res.get('VersionId');status='created'
        h=client.head_object(Bucket=BUCKET,Key=key,VersionId=version,ChecksumMode='ENABLED')
    if not version or h['ContentLength']!=size or h.get('Metadata')!=metadata: raise ValueError('Remote object identity mismatch: '+key)
    obj=client.get_object(Bucket=BUCKET,Key=key,VersionId=version); data=obj['Body'].read()
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest: raise ValueError('Full versioned GET mismatch')
    observed={x['Key']:x['Value'] for x in client.get_object_tagging(Bucket=BUCKET,Key=key,VersionId=version)['TagSet']}
    if observed!=tags: raise ValueError('Object tags differ')
    return {'uri':'s3://'+BUCKET+'/'+key,'key':key,'version_id':version,'bytes':size,'sha256':digest,'readback_verified':True,'disposition':status}
