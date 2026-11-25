"""Task_493 operational Raw retention/inspection; not a generation pipeline."""
import argparse, base64, concurrent.futures, hashlib, json, os, time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore import UNSIGNED
from botocore.exceptions import ClientError
import ijson

UPSTREAM = 'gov-nasa-hdrl-data1'
SOURCE_ROOT = 'contrib/fdl-sdoml/fdl-sdoml-v2/'
DEST = 'raw/taxonomy/Task_493_hmi_vector_magnetic_field_to_aia_171_euv_translation_data-pipeline/'
BASE = Path('/opt/task493')
SOURCE = boto3.client('s3', region_name='us-east-1', config=Config(signature_version=UNSIGNED, retries={'max_attempts': 5}, max_pool_connections=8))
TARGET = boto3.client('s3', region_name='us-east-2', config=Config(retries={'max_attempts': 5}, max_pool_connections=8))


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)+'\n')
    os.replace(tmp, path)


def inspect(path, relative, receipt):
    out = BASE/'evidence'/'inspection'/relative
    if path.name == '.zattrs':
        schema, selected = {}, {}
        selected_names = {'T_OBS','T_REC','QUALITY','QUALITY0','QUALITY1','DATE-OBS','DATE_OBS','DATE__OBS','BUNIT','EXPTIME','WAVELNTH','CROTA2','CRPIX1','CRPIX2','CRVAL1','CRVAL2','CDELT1','CDELT2','RSUN_OBS','DSUN_OBS','X0','Y0','R_SUN','TELESCOP','INSTRUME','CONTENT','COMMENT','HISTORY','NAXIS1','NAXIS2','DATE'}
        # Publisher emits bare NaN in some FITS-derived attributes. Python's
        # explicit non-finite JSON compatibility preserves those values; no
        # replacement is applied to the retained original Raw bytes.
        with path.open('r') as f:
            attributes = json.load(f)
            for key, value in attributes.items():
                schema[key] = {'type':type(value).__name__,'length':len(value) if isinstance(value,(list,dict)) else None,'examples':value[:3] if isinstance(value,list) else str(value)[:500]}
                if key in selected_names or key in {'MISSVALS','TOTVALS','DATAVALS','QUALLEV0','QUALLEV1','QUAL_ME','QUAL_S','CADENCE','T_REC_ST'} or 'QUALITY' in key.upper() or 'UNIT' in key.upper() or 'TIME' in key.upper(): selected[key] = value
        atomic_json(out.with_name('schema.json'), schema)
        atomic_json(out.with_name('selected.json'), selected)
        return {'key':relative,'fields':len(schema),'selected_fields':list(selected)}
    if path.name in ('.zarray','.zgroup'):
        value = json.loads(path.read_text());atomic_json(out.with_name(path.name[1:]+'.json'),value)
        return {'key':relative,'value':value}
    return {'key':relative,'retained':True}


def retain(record):
    key = record['key']
    assert key.startswith(SOURCE_ROOT) and '..' not in key.split('/')
    relative = key[len(SOURCE_ROOT):]
    dest = DEST+relative
    local = BASE/'data'/'raw'/relative
    local.parent.mkdir(parents=True,exist_ok=True)
    receipt_path = BASE/'evidence'/'raw-receipts'/(relative+'.json')
    expected = record['etag'].strip('"')
    head = None
    try: head = TARGET.head_object(Bucket='__OMNI_TV2V_BUCKET__',Key=dest)
    except ClientError as e:
        if e.response['Error']['Code'] not in ('404','NoSuchKey','NotFound'): raise
    if head:
        if head['ContentLength'] != record['size'] or head.get('Metadata',{}).get('source-etag') != expected or head.get('Metadata',{}).get('source-key') != key:
            raise RuntimeError('Existing Raw object identity conflict: '+dest)
        sha = head['Metadata'].get('sha256')
        if not sha or not head.get('VersionId') or head['VersionId']=='null': raise RuntimeError('Existing Raw missing hash/version')
        version = head['VersionId']
        created = False
    else:
        response = SOURCE.get_object(Bucket=UPSTREAM,Key=key,IfMatch='"'+expected+'"')
        assert response['ContentLength']==record['size'] and response['ETag'].strip('"')==expected
        h=hashlib.sha256();count=0
        with local.open('wb') as f:
            for block in response['Body'].iter_chunks(4*1024*1024):
                h.update(block);f.write(block);count+=len(block)
        response['Body'].close()
        assert count==record['size']
        sha=h.hexdigest()
        with local.open('rb') as f:
            written=TARGET.put_object(Bucket='__OMNI_TV2V_BUCKET__',Key=dest,Body=f,ContentLength=count,IfNoneMatch='*',ServerSideEncryption='AES256',ChecksumSHA256=base64.b64encode(bytes.fromhex(sha)).decode(),Metadata={'source-bucket':UPSTREAM,'source-key':key,'source-etag':expected,'sha256':sha},Tagging='Task=Task_493&Owner=task-owner')
        version=written.get('VersionId')
        assert version and version!='null'
        created=True
    # Full exact-version readback is the local input used for inspection.
    read=TARGET.get_object(Bucket='__OMNI_TV2V_BUCKET__',Key=dest,VersionId=version)
    h=hashlib.sha256();count=0
    with local.open('wb') as f:
        for block in read['Body'].iter_chunks(4*1024*1024): h.update(block);f.write(block);count+=len(block)
    read['Body'].close()
    assert h.hexdigest()==sha and count==record['size'] and read['VersionId']==version
    assert read.get('ServerSideEncryption')=='AES256'
    tags=TARGET.get_object_tagging(Bucket='__OMNI_TV2V_BUCKET__',Key=dest,VersionId=version)['TagSet']
    assert {'Key':'Task','Value':'Task_493'} in tags
    receipt={'source':record,'destination_bucket':'__OMNI_TV2V_BUCKET__','destination_key':dest,'version_id':version,'sha256':sha,'size':count,'encryption':read['ServerSideEncryption'],'tags':tags,'full_readback_verified':True,'created_this_attempt':created}
    atomic_json(receipt_path,receipt)
    result=inspect(local,relative,receipt)
    result.update(bytes=count,sha256=sha,version_id=version,created=created)
    print(json.dumps(result,sort_keys=True),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    records=json.loads(Path(a.inventory).read_text())
    assert len({r['key'] for r in records})==len(records)
    started=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool: results=list(pool.map(retain,records))
    atomic_json(BASE/'evidence'/(Path(a.inventory).stem+'-retention-summary.json'),{'objects':len(results),'bytes':sum(r['bytes'] for r in results),'seconds':time.time()-started,'inventory_sha256':digest_file(Path(a.inventory)),'results':results})


if __name__=='__main__': main()
