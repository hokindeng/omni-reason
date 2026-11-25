"""Release verification, permission selection and explicit public-URL downloads."""
import argparse
import hashlib
import json
import re
import os
import urllib.request
import urllib.parse
from pathlib import Path, PurePosixPath

def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def safe_path(root, relative):
    p=PurePosixPath(relative)
    if p.is_absolute() or '..' in p.parts or not p.parts or '\\' in relative:
        raise ValueError('Unsafe relative artifact path')
    root=Path(root).resolve();target=root.joinpath(*p.parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError('Artifact escapes output root')
    if any(x.is_symlink() for x in [target,*target.parents] if x!=root and x.is_relative_to(root)):
        raise ValueError('Symlink artifact is not accepted')
    return target

def verify(root, manifest):
    checked=0;total=0;seen=set()
    for entry in manifest:
        rel=entry['path']
        if rel in seen:raise ValueError('Duplicate artifact path')
        seen.add(rel)
        sha=entry.get('sha256');size=entry.get('bytes')
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Full-object SHA256 is required')
        if not isinstance(size,int) or size<0:raise ValueError('Invalid expected size')
        p=safe_path(root,rel)
        if not p.is_file() or p.stat().st_size!=size:raise ValueError('Missing file or size mismatch: '+rel)
        digest=hashlib.sha256()
        with p.open('rb') as f:
            while block:=f.read(1024*1024):digest.update(block)
        if digest.hexdigest()!=sha:raise ValueError('Checksum mismatch: '+rel)
        checked+=1;total+=size
    return {'status':'verified','files':checked,'bytes':total}

def choose_benchmark(samples, assets, decisions):
    asset_map={a['asset_id']:a for a in assets}
    if len(asset_map)!=len(assets):raise ValueError('Duplicate asset identity')
    if len({a['path'] for a in assets})!=len(assets):raise ValueError('Duplicate asset destination')
    for a in assets:
        safe_path(Path.cwd(),a['path'])
        if a.get('sha256') is not None and not re.fullmatch('[0-9a-f]{64}',a['sha256']):
            raise ValueError('Invalid asset checksum')
    sample_map={s['sample_uid']:s for s in samples}
    if len(sample_map)!=len(samples):raise ValueError('Duplicate sample identity')
    decision_map={d['asset_id']:d for d in decisions}
    if len(decision_map)!=len(decisions):raise ValueError('Duplicate permission decision')
    if not decision_map.keys()<=asset_map.keys():raise ValueError('Unknown permission asset')
    for key,d in decision_map.items():
        if d['decision'] not in {'allow','hold','deny'}:raise ValueError('Unknown permission decision')
        if d['decision']=='allow':
            if not d.get('evidence_ref') or not d.get('license') or not d.get('attribution'):
                raise ValueError('Allowed asset lacks evidence/license/attribution')
            if not asset_map[key].get('sha256') or d.get('sha256')!=asset_map[key]['sha256']:
                raise ValueError('Allowed decision is not bound to the asset checksum')
    selected=[];excluded=[];chosen=[]
    for uid,s in sorted(sample_map.items()):
        ids=s['asset_ids']
        if not ids or len(ids)!=len(set(ids)) or any(i not in asset_map for i in ids):
            raise ValueError('Sample has missing or duplicate asset references')
        if any(asset_map[i]['sample_uid']!=uid for i in ids):raise ValueError('Cross-sample asset mismatch')
        if uid!=s['task_key']+'/'+s['source_sample_id']:raise ValueError('Sample identity is not task-qualified')
        roles={asset_map[i]['role'] for i in ids}
        if not {'input','target','prompt'}<=roles:raise ValueError('Sample lacks essential input/target/prompt roles')
        if s.get('conditioning')=='reference-guided' and 'reference' not in roles:
            raise ValueError('Reference-guided sample lacks reference')
        held=[i for i in ids if decision_map.get(i,{}).get('decision')!='allow']
        if held:
            excluded.append({'sample_uid':uid,'reason':'permission_not_allowed_for_every_required_asset','asset_ids':held})
        else:
            selected.append(s)
            chosen.extend({**asset_map[i],'permission':decision_map[i]} for i in ids)
    return selected,chosen,excluded

def public_url(url):
    parts=urllib.parse.urlsplit(url)
    if parts.scheme!='https' or not parts.hostname or parts.username or parts.password or parts.fragment:
        raise ValueError('Expected a public HTTPS URL without embedded credentials or fragment')
    return url

class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        public_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def download(root, manifest, opener=None):
    """Called only by explicit download command; never used while packaging."""
    root=Path(root);targets=[];seen=set()
    for row in manifest:
        path=safe_path(root,row['path'])
        if row['path'] in seen:raise ValueError('Duplicate download destination')
        seen.add(row['path'])
        if not re.fullmatch('[0-9a-f]{64}',row.get('sha256','')):raise ValueError('Full SHA256 required')
        if not isinstance(row.get('bytes'),int) or row['bytes']<0:raise ValueError('Exact size required')
        if row.get('permission')!='allow' or not row.get('license') or not row.get('evidence_ref'):
            raise ValueError('Only permission-cleared public manifest entries may be downloaded')
        public_url(row['url'])
        if path.exists() or path.with_name(path.name+'.partial').exists():
            raise ValueError('Destination exists; existing files are preserved')
        targets.append((row,path))
    opener=opener or urllib.request.build_opener(HTTPSRedirect())
    for row,path in targets:
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.partial')
        digest=hashlib.sha256();count=0
        with temporary.open('xb') as output:
            with opener.open(urllib.request.Request(row['url'],headers={'Accept-Encoding':'identity'}),timeout=60) as response:
                public_url(response.geturl())
                while block:=response.read(1024*1024):
                    count+=len(block)
                    if count>row['bytes']:raise ValueError('Download exceeds expected size; partial retained')
                    digest.update(block);output.write(block)
        if count!=row['bytes'] or digest.hexdigest()!=row['sha256']:
            raise ValueError('Download checksum/size mismatch; partial retained')
        # Hard-link creation fails if a destination appeared meanwhile. No overwrite.
        os.link(temporary,path)
        temporary.unlink()  # Only the temporary file created above, after verified replacement.
    return {'status':'downloaded_and_verified','files':len(targets)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    v=sub.add_parser('verify');v.add_argument('--root',required=True);v.add_argument('--manifest',required=True)
    d=sub.add_parser('download');d.add_argument('--root',required=True);d.add_argument('--manifest',required=True)
    s=sub.add_parser('select-benchmark');s.add_argument('--samples',required=True);s.add_argument('--assets',required=True);s.add_argument('--decisions',required=True);s.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.command=='verify':print(json.dumps(verify(args.root,rows(args.manifest)),indent=2));return
    if args.command=='download':print(json.dumps(download(args.root,rows(args.manifest)),indent=2));return
    result,assets,excluded=choose_benchmark(rows(args.samples),rows(args.assets),rows(args.decisions))
    output=Path(args.output)
    if output.exists():raise ValueError('Use a new local output directory; existing data is preserved')
    output.mkdir(parents=True)
    for name,value in [('samples.jsonl',result),('assets.jsonl',assets),('excluded.jsonl',excluded)]:
        (output/name).write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in value))
    (output/'README.md').write_text('Local permission-selected metadata only. No media copied or uploaded. Review evidence and verify payloads before publication.\n')
    print(json.dumps({'selected_samples':len(result),'assets':len(assets),'excluded_samples':len(excluded),'media_copied':0,'network_calls':0}))

if __name__=='__main__':main()
