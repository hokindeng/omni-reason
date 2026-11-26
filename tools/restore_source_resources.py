"""Restore checksum-bound optional source inventories. SPDX-License-Identifier: Apache-2.0"""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,os,tarfile

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def restore(archive=None,group='all',output_root=None):
    repo=Path(__file__).resolve().parents[1]
    index=json.loads((repo/'tools/release/source-resources.json').read_text())
    root=Path(output_root).absolute() if output_root else repo
    rows=[r for r in index['files'] if group=='all' or r['group']==group]
    if not rows:raise ValueError('No resources in this group')
    missing=[]
    for r in rows:
        relative=PurePosixPath(r['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe resource path')
        target=root/relative
        if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):raise ValueError('Resource path escapes output root')
        if target.exists():
            if not target.is_file() or target.stat().st_size!=r['bytes'] or digest(target)!=r['sha256']:
                raise ValueError('Existing resource differs; refusing overwrite: '+r['path'])
        else:missing.append(r)
    if not archive:return {'status':'READY' if not missing else 'RESOURCES_REQUIRED','missing_files':len(missing),'missing_bytes':sum(r['bytes'] for r in missing),'archives':index['archives']}
    identity=digest(archive)
    selected=next((x for x in index['archives'] if x['sha256']==identity),None)
    if not selected:raise ValueError('Archive checksum is not in the frozen resource index')
    needed={r['members'][selected['id']]:r for r in missing if selected['id'] in r['members']}
    if len(needed)!=len(missing):raise ValueError('Archive does not cover the requested group; select --group or use the full source archive')
    written=[]
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            r=needed.get(member.name)
            if r is None:continue
            if not member.isfile() or member.size!=r['bytes'] or member.name in written:raise ValueError('Invalid or duplicate resource member')
            raw=tar.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('Resource checksum mismatch')
            target=root/r['path'];target.parent.mkdir(parents=True,exist_ok=True)
            if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):raise ValueError('Resource path changed during restoration')
            # Exclusive creation preserves any file another process created.
            with target.open('xb') as f:f.write(raw)
            written.append(member.name)
    if set(written)!=set(needed):raise ValueError('Archive lacks declared resources')
    return {'status':'PASS','restored':len(written),'already_present':len(rows)-len(missing),'archive_sha256':identity,'group':group}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    p.add_argument('--group',choices=['all','tasks','results'],default='all')
    p.add_argument('--output-root',type=Path)
    args=p.parse_args()
    try:print(json.dumps(restore(**vars(args)),indent=2))
    except (ValueError,OSError,tarfile.TarError) as e:p.exit(1,str(e)+'\n')
