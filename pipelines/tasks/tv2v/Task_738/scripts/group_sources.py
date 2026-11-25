"""Conservative temporal similarity components prevent likely overlaps crossing splits."""
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--census',required=True);p.add_argument('--output',required=True);a=p.parse_args();d=json.load(open(a.census));rows=sorted([r for r in d['rows'] if r['status']=='eligible'],key=lambda r:int(r['id']));parent=list(range(len(rows)))
def find(i):
    while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
    return i
edges=[];seen={}
for i,r in enumerate(rows):
    key=(r['media']['width'],r['media']['height'],r.get('decoded_sequence_sha256',r['object']['sha256']))
    if key in seen:r.update(status='excluded',reason='decoded-sequence-duplicate',duplicate_of=seen[key]);continue
    seen[key]=r['id']
    ah=[int(h,16) for h in r['temporal_ahash']]
    for j in range(i):
        s=rows[j]
        if s['status']!='eligible':continue
        if abs(r['media']['width']/r['media']['height']-s['media']['width']/s['media']['height'])>.03:continue
        bh=[int(h,16) for h in s['temporal_ahash']]
        # At least two temporal probes have a >=94% matching 32x32 mean-threshold fingerprint.
        matches=sum(any((x^y).bit_count()<=61 for y in bh) for x in ah)
        if matches>=2:
            parent[find(i)]=find(j);edges.append([r['id'],s['id'],matches])
groups={}
for i,r in enumerate(rows):
    if r['status']=='eligible':groups.setdefault(find(i),[]).append(r)
for group in groups.values():
    gid='mme-'+min((r['id'] for r in group),key=int);h=int(hashlib.sha256(gid.encode()).hexdigest()[:8],16)%100
    split='train' if h<80 else 'validation' if h<90 else 'test'
    for r in group:r.update(duplicate_group=gid,split=split)
d.update(schema='task738-source-inventory/1',eligible_count=sum(r['status']=='eligible' for r in d['rows']),duplicate_group_count=len(groups),group_edges=edges,grouping_rule='two of five 32x32 temporal aHashes within61/1024 bits, aspect difference <=0.03; conservative transitive components; exact decoded duplicates excluded',split_rule='sha256(group_id) first8hex modulo100: 0-79 train,80-89 validation,90-99 test')
open(a.output,'w').write(json.dumps(d,indent=2)+'\n');print(json.dumps({'eligible':d['eligible_count'],'groups':len(groups),'edges':len(edges)}))
