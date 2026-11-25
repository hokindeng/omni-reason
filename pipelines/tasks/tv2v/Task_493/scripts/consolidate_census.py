"""Seal exact coverage, byte-duplicate exclusions and every candidate disposition."""
import collections,gzip,hashlib,json,os,sqlite3,time
from pathlib import Path
import numpy as np

ROOT=Path('/opt/task493')
SOURCE_ROOT='contrib/fdl-sdoml/fdl-sdoml-v2/'
SOURCE_HASH='772bf6eb809d0f6c052247b6ba33ca7787e5d1d843cb198f0ee464dad998fa8d'

def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def write(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(body)
    return {'path':str(path),'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body)}

def main():
    complete=json.loads((ROOT/'evidence/pixel-read-complete.json').read_text())
    assert complete['status']=='ALL_SOURCE_CHUNKS_READ' and complete['objects']==143448 and complete['inventory_sha256']==SOURCE_HASH
    raw=(ROOT/'ops/full-inventory.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==SOURCE_HASH
    inventory=[json.loads(x) for x in raw.splitlines()]
    out=ROOT/'evidence/consolidated';out.mkdir(exist_ok=False)
    db=sqlite3.connect(out/'frame-hashes.sqlite3')
    db.execute('CREATE TABLE frames(channel TEXT,array_name TEXT,idx INTEGER,sha BLOB,PRIMARY KEY(array_name,idx))')
    stats={};valid={};coverage={};reasons={};shapes={}
    for p in (ROOT/'data/raw').glob('*/*/*/.zarray'):
        key=str(p.parent.relative_to(ROOT/'data/raw'));n=json.loads(p.read_text())['shape'][0]
        shapes[key]=n;stats[key]=np.full((n,5),np.nan);valid[key]=np.zeros(n,dtype=bool);coverage[key]=np.zeros(n,dtype=np.uint8);reasons[key]={}
    manifest=[];read_objects=0;read_bytes=0;frame_count=0;aggregate=collections.Counter()
    for record in inventory:
        relative=record['key'][len(SOURCE_ROOT):]
        if relative.rsplit('/',1)[-1].startswith('.'):
            receipt=json.loads((ROOT/'evidence/raw-receipts'/(relative+'.json')).read_text())
            assert receipt['source']==record and receipt['full_readback_verified']
            manifest.append({'relative':relative,'source':record,'sha256':receipt['sha256'],'target_key':receipt['destination_key'],'version_id':receipt['version_id'],'full_readback_verified':True,'size':record['size']})
            continue
        p=ROOT/'evidence/pixel-chunks'/(relative+'.json.gz')
        qc_bytes=p.read_bytes()
        result=json.loads(gzip.decompress(qc_bytes))
        assert result['source']==record and result['relative']==relative
        read_objects+=1;read_bytes+=record['size']
        array=result['array'];channel=array.rsplit('/',1)[-1]
        assert array in stats
        for f in result['frames']:
            i=f['index'];assert coverage[array][i]==0;coverage[array][i]=1
            valid[array][i]=f['valid'];frame_count+=1
            stats[array][i]=[f['min'],f['max'],f['mean_abs'],f['display_clip_pixels'],f['nonzero']]
            if not f['valid']:
                reasons[array][str(i)]=f['reason'];aggregate[f['reason']]+=1
            db.execute('INSERT INTO frames VALUES(?,?,?,?)',(channel,array,i,bytes.fromhex(f['sha256'])))
        manifest.append({k:result[k] for k in ('relative','source','sha256','target_key','version_id','full_readback_verified')}|{'size':record['size'],'pixel_qc_sha256':hashlib.sha256(qc_bytes).hexdigest()})
        if read_objects%4096==0:db.commit();print('consolidated_chunks',read_objects,flush=True)
    db.commit()
    assert read_objects==143448 and read_bytes==1307449313285 and frame_count==2151424
    assert all(np.all(v==1) for v in coverage.values())
    db.execute('CREATE INDEX by_content ON frames(channel,sha)');db.commit()
    duplicates=[]
    groups=list(db.execute('SELECT channel,sha,count(*) FROM frames GROUP BY channel,sha HAVING count(*)>1'))
    for channel,sha,count in groups:
        entries=list(db.execute('SELECT array_name,idx FROM frames WHERE channel=? AND sha=? ORDER BY array_name,idx',(channel,sha)))
        duplicates.append({'channel':channel,'sha256':sha.hex(),'observations':entries})
        for array,i in entries:
            if valid[array][i]:aggregate['duplicate_decoded_frame']+=1
            valid[array][i]=False
            reasons[array][str(i)]=reasons[array].get(str(i),'duplicate_decoded_frame')
    db.close()
    # Each pre-pixel window is accepted or rejected in place. We do not fill
    # a rejected window by moving later observations into its empty positions.
    accepted=[];dispositions=[];year_summary=[];expected_before=0
    paired_by_year={year:np.load(ROOT/f'evidence/census/{year}-metadata-pairs.npz')['pairs'] for year in range(2010,2021)}
    hmi_times=collections.Counter(int(t) for pairs in paired_by_year.values() for t in pairs[:,5])
    aia_times=collections.Counter(int(t) for pairs in paired_by_year.values() for t in pairs[:,6])
    for year in range(2010,2021):
        pairs=paired_by_year[year]
        gaps=np.diff(pairs[:,4:7],axis=0)
        cuts=np.flatnonzero((gaps<=0).any(axis=1)|(gaps>3_600_000_000).any(axis=1))+1
        runs=np.split(np.arange(len(pairs)),cuts);before=0;good_count=0
        for run_no,run in enumerate(runs):
            for window_no,start in enumerate(range(0,len(run)-80,81)):
                before+=1;window=pairs[run[start:start+81]]
                failures=[]
                for row in window:
                    if hmi_times[int(row[5])]>1:
                        failures.append({'channel':'HMI','index':int(row[0]),'reason':'cross_year_duplicate_observation_time'})
                    if aia_times[int(row[6])]>1:
                        failures.append({'channel':'171A','index':int(row[3]),'reason':'cross_year_duplicate_observation_time'})
                for col,ch in enumerate(('Bx','By','Bz','171A')):
                    store='sdomlv2.zarr' if ch=='171A' else 'sdomlv2_hmi.zarr';array=f'{store}/{year}/{ch}'
                    for i in window[:,col]:
                        if not valid[array][i]:failures.append({'channel':ch,'index':int(i),'reason':reasons[array][str(i)]})
                window_key=f'{year}-r{run_no:06d}-w{window_no:06d}'
                if failures:
                    dispositions.append({'source_window_key':window_key,'status':'rejected','failures':failures});continue
                sample_id=f'Task_493_{len(accepted)+1:06d}'
                frame_gaps=np.diff(window[:,4:7],axis=0)/1e6
                offsets=(window[:,6]-window[:,5])/1e6
                bz=stats[f'sdomlv2_hmi.zarr/{year}/Bz'][window[:,2]]
                aia=stats[f'sdomlv2.zarr/{year}/171A'][window[:,3]]
                summary={'max_hmi_gap_seconds':float(frame_gaps[:,1].max()),'max_aia_gap_seconds':float(frame_gaps[:,2].max()),'min_abs_join_seconds':float(np.abs(offsets).min()),'max_abs_join_seconds':float(np.abs(offsets).max()),'bz_mean_abs_gauss':float(bz[:,2].mean()),'aia_mean_dn_s':float(aia[:,2].mean()),'max_aia_clip_fraction':float(aia[:,3].max()/262144),'max_bz_clip_fraction':float(bz[:,3].max()/262144)}
                hmi=np.concatenate([stats[f'sdomlv2_hmi.zarr/{year}/{ch}'][window[:,col]] for col,ch in enumerate(('Bx','By','Bz'))])
                summary.update({'min_hmi_gap_seconds':float(frame_gaps[:,1].min()),'min_aia_gap_seconds':float(frame_gaps[:,2].min()),'min_nominal_gap_seconds':float(frame_gaps[:,0].min()),'max_nominal_gap_seconds':float(frame_gaps[:,0].max()),'hmi_peak_abs_gauss':float(np.abs(hmi[:,:2]).max()),'hmi_mean_abs_gauss':float(hmi[:,2].mean()),'max_hmi_clip_fraction':float(hmi[:,3].max()/262144),'aia_peak_dn_s':float(aia[:,1].max()),'nominal_gap_count_above_720s':int((frame_gaps[:,0]>720).sum())})
                accepted.append({'sample_id':sample_id,'year':year,'run_id':f'{year}-r{run_no:06d}','window_ordinal':window_no,'pairs':window.tolist(),'strata_metrics':summary})
                dispositions.append({'source_window_key':window_key,'status':'accepted','sample_id':sample_id});good_count+=1
        expected_before+=before
        year_summary.append({'year':year,'metadata_pairs':len(pairs),'pre_pixel_windows':before,'accepted_windows':good_count,'rejected_windows':before-good_count})
    assert expected_before==4344
    assert len({x['sample_id'] for x in accepted})==len(accepted)
    # Exact source reuse audit across all accepted windows, independently of IDs.
    seen=set();seen_times=set()
    for c in accepted:
        for pair in c['pairs']:
            for kind,t in (('HMI',pair[5]),('171A',pair[6])):
                assert (kind,t) not in seen_times;seen_times.add((kind,t))
            for i,ch in zip(pair[:4],('Bx','By','Bz','171A')):
                identity=(c['year'],ch,i);assert identity not in seen;seen.add(identity)
    refs={}
    retained=[v for v in manifest if v['version_id']]
    assert all(v['full_readback_verified'] for v in retained)
    # Formal generation inventory contains only internal exact-version Raw.
    # Public chunks read solely for full-scope QC remain a separate census.
    refs['raw_manifest']=write(out/'raw-manifest.jsonl.gz',gzip.compress(b'\n'.join(encoded(v) for v in retained)+b'\n',mtime=0))
    refs['source_census_manifest']=write(out/'source-census-manifest.jsonl.gz',gzip.compress(b'\n'.join(encoded(v) for v in manifest)+b'\n',mtime=0))
    refs['candidate_index']=write(out/'candidate-index.json.gz',gzip.compress(encoded(accepted),mtime=0))
    refs['window_dispositions']=write(out/'window-dispositions.jsonl.gz',gzip.compress(b'\n'.join(encoded(v) for v in dispositions)+b'\n',mtime=0))
    refs['duplicate_frames']=write(out/'duplicate-frames.json.gz',gzip.compress(encoded(duplicates),mtime=0))
    distributions={}
    for array,values in stats.items():
        finite=np.isfinite(values[:,2]);n=int(finite.sum())
        distributions[array]={'frames':len(values),'pixel_valid_after_duplicates':int(valid[array].sum()),'min_pixel':float(np.nanmin(values[:,0])),'max_pixel':float(np.nanmax(values[:,1])),'mean_abs_frame_quantiles':np.nanquantile(values[:,2],[0,0.01,0.5,0.99,1]).tolist(),'display_clip_pixels':int(np.nansum(values[:,3])),'max_frame_clip_fraction':float(np.nanmax(values[:,3])/262144)}
    report={'status':'FULL_SOURCE_PIXEL_AND_METADATA_CENSUS_COMPLETE','source_inventory_sha256':SOURCE_HASH,'source_metadata_objects':112,'source_pixel_objects':read_objects,'source_pixel_bytes':read_bytes,'frames':frame_count,'all_source_frame_indices_covered_once':True,'retained_raw_objects':len(retained),'retained_raw_bytes':sum(v['size'] for v in retained),'duplicate_groups':len(duplicates),'cross_year_duplicate_hmi_times':sum(n>1 for n in hmi_times.values()),'cross_year_duplicate_aia_times':sum(n>1 for n in aia_times.values()),'frame_exclusions':dict(aggregate),'pre_pixel_windows':expected_before,'accepted_windows':len(accepted),'rejected_windows':expected_before-len(accepted),'year_summary':year_summary,'physical_distributions':distributions,'artifacts':refs,'window_policy':'81-frame nonoverlapping windows selected before pixel QC; reject complete bad windows without shifting later observations'}
    refs['census_report']=write(out/'census-report.json',json.dumps(report,indent=2,allow_nan=False).encode()+b'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('physical_distributions','artifacts')}),flush=True)

if __name__=='__main__':main()
