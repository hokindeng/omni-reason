import sqlite3,json,hashlib,collections
from pathlib import Path
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--work-root',type=Path,required=True,help='Directory containing frozen reports/full-census-v1.sqlite and reports/raw-hdf5-versions.sqlite')
ROOT=parser.parse_args().work_root
a=sqlite3.connect('file:'+str(ROOT/'reports/full-census-v1.sqlite')+'?mode=ro',uri=True)
r=sqlite3.connect('file:'+str(ROOT/'reports/raw-hdf5-versions.sqlite')+'?mode=ro',uri=True)
assert a.execute('select count(*) from audit').fetchone()[0]==r.execute('select count(*) from raw').fetchone()[0]==162417
rows=[]; reject=collections.Counter();robots=collections.Counter();configs=collections.Counter();views=collections.Counter();seen=set();total=0;records=hashlib.sha256()
for member,archive,text in a.execute('select member,archive_sha,result from audit order by member'):
    records.update((member+'\n'+text+'\n').encode())
    e=json.loads(text)
    assert archive=='0c41530f318d0e871149acc077c769a3b1740fcc04a8cb759e075415e545ed5e' and not e['errors']
    cs=e['cameras']; n=e['n_cams']
    if n<2:reject['single_camera']+=1;continue
    if len(cs)!=n or any(c['errors'] or c['T']!=c['decoded_frames'] or c['T']!=e['state_shape'][0] or c['T']<2 for c in cs):reject['camera_quality_or_count']+=1;continue
    if any(c['first20_times']!=cs[0]['first20_times'] for c in cs):reject['timestamp_disagreement']+=1;continue
    signature=hashlib.sha256(json.dumps([c['first20_rgb_sha256'] for c in cs],sort_keys=True).encode()).hexdigest()
    if signature in seen:reject['duplicate_multiview_prefix']+=1;continue
    seen.add(signature)
    raw=json.loads(r.execute('select result from raw where member=?',(member,)).fetchone()[0])
    assert raw['sha256']==e['hdf5_sha256']==raw['readback_sha256'] and raw['version_id'] not in ('', 'null')
    row={'member':member,'raw':{k:raw[k] for k in ('uri','version_id','bytes','sha256')},'robot':e['metadata']['robot'],'camera_configuration':e['metadata'].get('camera_configuration','unknown'),'cameras':[{k:c[k] for k in ('camera_index','T','decoded_frames','width','height','image_format','mean_rgb_motion')} for c in cs],'first_unit_index':total+1,'pair_count':n*(n-1),'multiview_prefix_signature':signature}
    rows.append(row);total+=n*(n-1);robots[row['robot']]+=n*(n-1);configs[row['camera_configuration']]+=1;views[str(n)]+=1
assert records.hexdigest()=='eac2e091f9e8a9796b0f6b66e2477fcca03a48a423ee03699c05d42a4f0b311c'
summary={'source_trajectory_count':162417,'accepted_trajectory_count':len(rows),'expected_full_units':total,'rejections':dict(reject),'pair_counts_by_robot':dict(robots),'trajectory_counts_by_configuration':dict(configs),'trajectory_counts_by_camera_count':dict(views),'source_census_sha256':records.hexdigest()}
inventory={'schema':'task494-rv2v-inventory/1','archive_sha256':archive,'order':'lexical member then numeric input camera then numeric target camera, excluding self','summary':summary,'entries':rows}
out=ROOT/'rv2v-20260915';out.mkdir(exist_ok=True)
blob=(json.dumps(inventory,sort_keys=True,separators=(',',':'))+'\n').encode();(out/'inventory.json').write_bytes(blob)
print(json.dumps(summary))
print(json.dumps({'inventory_bytes':len(blob),'inventory_sha256':hashlib.sha256(blob).hexdigest()}))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
