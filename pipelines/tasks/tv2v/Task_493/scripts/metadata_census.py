"""Inspect all version-bound SDO-ML axes before formal pipeline design."""
import collections, hashlib, json, re
from pathlib import Path
import numpy as np
from astropy.time import Time
from astropy.utils import iers
iers.conf.auto_download = False
ROOT=Path('/opt/task493')
TIME_TAI=re.compile(r'^(\d{4})\.(\d{2})\.(\d{2})_(\d{2}:\d{2}:\d{2}(?:\.\d+)?)_TAI$')
TIME_UTC=re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?$')

def times(values, scale):
    normalized=[]
    for value in values:
        if scale=='tai':
            m=TIME_TAI.fullmatch(value)
            if not m:raise ValueError('Unexpected TAI format: '+repr(value))
            normalized.append(f'{m[1]}-{m[2]}-{m[3]}T{m[4]}')
        else:
            if not TIME_UTC.fullmatch(value):raise ValueError('Unexpected UTC format: '+repr(value))
            # AIA's documented UTC fields occur both with and without Z in
            # the publisher's 2020 metadata. The instrument fixes the scale.
            normalized.append(value.rstrip('Z'))
    t=Time(normalized,format='isot',scale=scale)
    # A continuous TAI seconds coordinate prevents UTC leap-second subtraction
    # artifacts; comparisons represent the same instant after scale conversion.
    return np.rint(np.asarray(t.tai.to_value('unix_tai'))*1_000_000).astype(np.int64)

def axis(year, channel):
    store='sdomlv2.zarr' if channel=='171A' else 'sdomlv2_hmi.zarr'
    rel=f'{store}/{year}/{channel}'
    attrs_path=ROOT/'data/raw'/rel/'.zattrs'
    receipt=json.loads((ROOT/'evidence/raw-receipts'/(rel+'/.zattrs.json')).read_text())
    h=hashlib.sha256(attrs_path.read_bytes()).hexdigest()
    assert receipt['full_readback_verified'] and h==receipt['sha256']
    attrs=json.loads((ROOT/'evidence/inspection'/rel/'selected.json').read_text())
    shape=json.loads((ROOT/'data/raw'/rel/'.zarray').read_text())['shape']
    for k in ('T_REC','T_OBS','QUALITY','PIXLUNIT','CDELT1','CDELT2','CRPIX1','CRPIX2','CROTA2'):
        assert isinstance(attrs[k],list) and len(attrs[k])==shape[0], (rel,k)
    scale='utc' if channel=='171A' else 'tai'
    rec=times(attrs['T_REC'],scale);obs=times(attrs['T_OBS'],scale)
    quality=np.array([int(v)&0xffffffff for v in attrs['QUALITY']],dtype=np.uint32)
    unit='DN/s' if channel=='171A' else 'Gauss'
    unit_ok=np.array([v==unit for v in attrs['PIXLUNIT']])
    _,inverse,counts=np.unique(rec,return_inverse=True,return_counts=True)
    rec_unique=counts[inverse]==1
    _,inverse,counts=np.unique(obs,return_inverse=True,return_counts=True)
    obs_unique=counts[inverse]==1
    wcs=np.array([attrs[k] for k in ('CDELT1','CDELT2','CRPIX1','CRPIX2','CROTA2')],dtype=float).T
    wcs_ok=np.isfinite(wcs).all(axis=1)&(wcs[:,0]>0)&(wcs[:,1]>0)&(np.abs(wcs[:,4])<1e-9)
    result={'n':shape[0],'rec':rec,'obs':obs,'q':quality,'unit':unit_ok,'unique':rec_unique&obs_unique,'wcs':wcs,'wcs_ok':wcs_ok,'attrs':attrs,'receipt':receipt}
    result['summary']={'n':shape[0],'quality_counts':dict(collections.Counter(map(str,quality))),'wrong_units':int((~unit_ok).sum()),'duplicate_rec_rows':int((~rec_unique).sum()),'duplicate_obs_rows':int((~obs_unique).sum()),'invalid_wcs':int((~wcs_ok).sum()),'storage_order_not_chronological':bool((np.diff(rec)<0).any()),'utc_first':str(Time(obs.min()/1e6,format='unix_tai',scale='tai').utc.isot),'utc_last':str(Time(obs.max()/1e6,format='unix_tai',scale='tai').utc.isot)}
    return result

def year_census(year):
    axes={c:axis(year,c) for c in ('Bx','By','Bz','171A')}
    x=axes['Bx'];ai=axes['171A'];aorder=np.argsort(ai['obs'],kind='stable');at=ai['obs'][aorder]
    maps={c:{int(t):i for i,t in enumerate(axes[c]['rec'])} for c in ('By','Bz')}
    reject=collections.Counter();rows=[];used_aia=set();offsets=[]
    for ix in np.argsort(x['rec'],kind='stable'):
        indices=[int(ix)];reason=None
        for c in ('By','Bz'):
            j=maps[c].get(int(x['rec'][ix]))
            if j is None:reason='missing_hmi_component';break
            indices.append(j)
        if reason is None:
            for c,i in zip(('Bx','By','Bz'),indices):
                ax=axes[c]
                if not ax['unique'][i]:reason='duplicate_hmi_time';break
                if ax['obs'][i]!=x['obs'][ix]:reason='hmi_observation_mismatch';break
                if ax['q'][i]!=0:reason='hmi_quality_nonzero';break
                if not ax['unit'][i]:reason='hmi_wrong_units';break
                if not ax['wcs_ok'][i] or not np.allclose(ax['wcs'][i],x['wcs'][ix],atol=1e-8,rtol=0):reason='hmi_wcs_mismatch';break
        if reason is None:
            t=int(x['obs'][ix]);k=int(np.searchsorted(at,t))
            choices=sorted([(abs(int(at[j])-t),j) for j in (k-1,k) if 0<=j<len(at)])
            if not choices or choices[0][0]>60_000_000:reason='no_aia_within_60s'
            elif len(choices)>1 and choices[0][0]==choices[1][0]:reason='aia_nearest_tie'
            else:
                ia=int(aorder[choices[0][1]])
                if not ai['unique'][ia]:reason='duplicate_aia_time'
                elif ai['q'][ia]!=0:reason='aia_quality_nonzero'
                elif not ai['unit'][ia]:reason='aia_wrong_units'
                elif not ai['wcs_ok'][ia]:reason='aia_invalid_wcs'
                elif int(ai['obs'][ia]) in used_aia:reason='aia_target_reuse'
                elif not np.allclose(x['wcs'][ix,:2],ai['wcs'][ia,:2],rtol=0.01,atol=0):reason='cross_instrument_scale_mismatch'
                elif np.max(np.abs(x['wcs'][ix,2:4]-ai['wcs'][ia,2:4]))>1:reason='cross_instrument_center_mismatch'
        if reason:
            reject[reason]+=1;continue
        used_aia.add(int(ai['obs'][ia]));offset=int(ai['obs'][ia]-x['obs'][ix]);offsets.append(offset/1e6)
        rows.append(indices+[ia,int(x['rec'][ix]),int(x['obs'][ix]),int(ai['obs'][ia])])
    data=np.asarray(rows,dtype=np.int64).reshape(-1,7)
    cuts=np.flatnonzero((np.diff(data[:,4])!=720_000_000)|(np.diff(data[:,5])<=0)|(np.diff(data[:,6])<=0))+1 if len(data) else []
    runs=np.split(np.arange(len(data)),cuts) if len(data) else []
    lengths=[len(run) for run in runs]
    windows=[run[start:start+81] for run in runs for start in range(0,len(run)-80,81)]
    out=ROOT/'evidence/census';out.mkdir(exist_ok=True)
    np.savez_compressed(out/f'{year}-metadata-pairs.npz',pairs=data,window_pair_rows=np.asarray(windows,dtype=np.int64).reshape(-1,81))
    result={'year':year,'axes':{c:ax['summary'] for c,ax in axes.items()},'hmi_anchors':x['n'],'metadata_eligible_pairs':len(data),'rejected_anchors':dict(reject),'strict_720s_runs':len(runs),'longest_run':max(lengths,default=0),'strict_81_frame_windows_before_pixel_qc':len(windows),'unwindowed_pair_remainder':len(data)-81*len(windows),'join_offset_seconds':{'min':min(offsets,default=None),'max':max(offsets,default=None)},'cadence_policy':'720 seconds in HMI T_REC TAI; 81 consecutive slots; no gap repair','quality_policy':'all four publisher QUALITY uint32 values equal zero; independent unit/time/WCS checks','source_attrs_receipts':{c:ax['receipt'] for c,ax in axes.items()}}
    (out/f'{year}-metadata-census.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('axes','source_attrs_receipts')}),flush=True)
    return result

def main():
    results=[year_census(y) for y in range(2010,2021)]
    report={'years':results,'total_anchors':sum(x['hmi_anchors'] for x in results),'total_metadata_pairs':sum(x['metadata_eligible_pairs'] for x in results),'total_windows_before_pixel_qc':sum(x['strict_81_frame_windows_before_pixel_qc'] for x in results),'status':'METADATA_ONLY_NOT_GATE_B_READY'}
    (ROOT/'evidence/census/metadata-census.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
