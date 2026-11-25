"""Build deterministic local TAR shards from sorted, checksum-bound sample assets."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,itertools,json,os,re,tarfile

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()

def relative(value):
 p=PurePosixPath(value)
 if not isinstance(value,str) or not p.parts or p.is_absolute() or '..' in p.parts or '\\' in value or p.as_posix()!=value:raise ValueError('Unsafe or noncanonical relative path')
 return p

def records(path):
 with Path(path).open() as f:
  for line in f:
   if line.strip():yield json.loads(line)

def build(root,manifest,output,*,shard_bytes=1024**3,internal_validation=False):
 root=Path(root).resolve();output=Path(output)
 if output.exists():raise ValueError('Output directory already exists')
 if shard_bytes<=0:raise ValueError('Shard size must be positive')
 output.mkdir(parents=True);shards=[];previous=None;tar=None;size=0;samples=0;assets=0;total=0
 index=(output/'samples.jsonl.partial').open('x');inventory=(output/'assets.jsonl.partial').open('x')
 def close_shard():
  nonlocal tar
  if tar is None:return
  tar.close();tar=None;partial=output/f'shard-{len(shards):06d}.tar.partial';final=partial.with_suffix('')
  checksum=digest(partial);os.link(partial,final)
  shards.append({'path':final.name,'bytes':final.stat().st_size,'sha256':checksum})
 try:
  for uid,group in itertools.groupby(records(manifest),key=lambda r:r['sample_uid']):
   relative(uid)
   if previous is not None and uid<=previous:raise ValueError('Manifest must contain contiguous, strictly sorted sample identities')
   previous=uid;rows=list(group);roles={r['role'] for r in rows};paths=set();sample_size=0;conditionings={r.get('conditioning','video') for r in rows}
   if len(conditionings)!=1 or not {'input','target','prompt','metadata'}<=roles:raise ValueError('Sample lacks its core files or has inconsistent conditioning')
   if conditionings=={'reference-guided'} and 'reference' not in roles:raise ValueError('Reference-guided sample has no reference asset')
   for r in rows:
    source_rel=relative(r['source_path']);target_rel=relative(r['archive_path'])
    if target_rel.parts[:len(PurePosixPath(uid).parts)]!=PurePosixPath(uid).parts:raise ValueError('Archive asset escapes its sample identity')
    if r['archive_path'] in paths:raise ValueError('Duplicate sample asset path')
    paths.add(r['archive_path']);p=root/source_rel
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root) or any(parent.is_symlink() for parent in p.parents if parent!=root and parent.is_relative_to(root)):raise ValueError('Unsafe source file')
    if not isinstance(r.get('bytes'),int) or r['bytes']<0 or p.stat().st_size!=r['bytes'] or not re.fullmatch('[0-9a-f]{64}',r.get('sha256','')):raise ValueError('Source size/checksum declaration invalid')
    if digest(p)!=r['sha256']:raise ValueError('Source checksum mismatch')
    if not internal_validation:
     permission=r.get('permission',{})
     if permission.get('decision')!='allow' or permission.get('sha256')!=r['sha256'] or not all(permission.get(k) for k in ['license','evidence_ref','attribution']):raise ValueError('Release asset lacks checksum-bound permission evidence')
    sample_size+=r['bytes']
   if tar is not None and size+sample_size>shard_bytes:close_shard();size=0
   if tar is None:tar=tarfile.open(output/f'shard-{len(shards):06d}.tar.partial','w',format=tarfile.PAX_FORMAT)
   shard_name=f'shard-{len(shards):06d}.tar'
   for r in sorted(rows,key=lambda r:r['archive_path']):
    p=root/r['source_path'];info=tarfile.TarInfo(r['archive_path']);info.size=r['bytes'];info.mode=0o644;info.mtime=0;info.uid=info.gid=0;info.uname=info.gname=''
    with p.open('rb') as f:tar.addfile(info,f)
    inventory.write(json.dumps({'sample_uid':uid,'shard':shard_name,'path':r['archive_path'],'role':r['role'],'bytes':r['bytes'],'sha256':r['sha256'],'permission':r.get('permission') if not internal_validation else 'internal_validation_only'},sort_keys=True)+'\n')
   index.write(json.dumps({'sample_uid':uid,'shard':shard_name,'assets':len(rows),'bytes':sample_size,'conditioning':next(iter(conditionings))},sort_keys=True)+'\n')
   size+=sample_size;samples+=1;assets+=len(rows);total+=sample_size
  close_shard();index.close();inventory.close()
  if not samples:raise ValueError('No samples selected')
  for name in ['samples.jsonl','assets.jsonl']:os.link(output/(name+'.partial'),output/name)
  result={'format':'omni-reason-canonical-tar/1','status':'internal_validation_only' if internal_validation else 'built_from_explicit_permissions','samples':samples,'assets':assets,'asset_bytes':total,'target_shard_bytes':shard_bytes,'shards':shards,'samples_index_sha256':digest(output/'samples.jsonl'),'asset_inventory_sha256':digest(output/'assets.jsonl'),'source_manifest_sha256':digest(manifest),'notes':['Samples are never split across shards. A single sample may exceed target shard size.','Original media, prompts and metadata bytes are preserved.','Retained .partial hard links are internal recovery files, not release artifacts.']}
  (output/('INTERNAL_ONLY.json' if internal_validation else 'manifest.json')).write_text(json.dumps(result,indent=2)+'\n');return result
 except Exception:
  if tar is not None:tar.close()
  index.close();inventory.close();raise

def verify(output):
 output=Path(output);manifest=output/('INTERNAL_ONLY.json' if (output/'INTERNAL_ONLY.json').exists() else 'manifest.json');m=json.loads(manifest.read_text())
 assert digest(output/'assets.jsonl')==m['asset_inventory_sha256'];assert digest(output/'samples.jsonl')==m['samples_index_sha256']
 assets=iter(records(output/'assets.jsonl'));count=0;total=0
 for shard in m['shards']:
  p=output/shard['path'];assert p.stat().st_size==shard['bytes'] and digest(p)==shard['sha256']
  with tarfile.open(p,'r|') as tar:
   for member in tar:
    expected=next(assets);assert member.isfile() and expected['shard']==shard['path'] and member.name==expected['path'] and member.size==expected['bytes'];relative(member.name)
    stream=tar.extractfile(member);h=hashlib.sha256()
    for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    assert h.hexdigest()==expected['sha256'];count+=1;total+=member.size
 assert next(assets,None) is None and count==m['assets'] and total==m['asset_bytes']
 return {'status':'verified','samples':m['samples'],'assets':count,'bytes':total,'shards':len(m['shards']),'scope':m['status']}

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);b=sub.add_parser('build');b.add_argument('--root',required=True);b.add_argument('--manifest',required=True);b.add_argument('--output',required=True);b.add_argument('--shard-bytes',type=int,default=1024**3);b.add_argument('--internal-validation',action='store_true');v=sub.add_parser('verify');v.add_argument('--output',required=True);a=p.parse_args()
 result=verify(a.output) if a.command=='verify' else build(a.root,a.manifest,a.output,shard_bytes=a.shard_bytes,internal_validation=a.internal_validation);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
