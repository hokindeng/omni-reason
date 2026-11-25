"""Recompute E.2 and E.3 from immutable per-invocation measurements on a CPU."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
def stats(values):
    if not values or not all(math.isfinite(x) and x>0 for x in values):raise ValueError('Invalid timing observations')
    return {'n':len(values),'mean':statistics.mean(values),'sd':statistics.stdev(values) if len(values)>1 else 0.,'min':min(values),'max':max(values)}

def reproduce():
    config=json.loads((HERE/'config.json').read_text())
    if config['schema']!='omni-hardware-scaling/1':raise ValueError('Unsupported experiment schema')
    for name,digest in config['input_files'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed experiment input: '+name)
    rows=list(csv.DictReader((HERE/'measurements.csv').open()))
    for row in rows:
        for name in ['chips','tp','cp','cfg_replicas','workers','session','replica','repeat','warm','primary','frames','all_ranks_agree']:row[name]=int(row[name])
        for name in ['sampling_seconds','started_at_epoch','finished_at_epoch']:row[name]=float(row[name])
        assert row['all_ranks_agree']==1 and row['finished_at_epoch']>row['started_at_epoch']
    t={'pilot':[],'repeated_97':[],'concurrency':[],'quality':[]}
    g={'pilot':{'standard':{}},'repeated_97':{}}
    cases=['robot-25','colorization-49','robot-97']
    def select(**keys):return [r for r in rows if all(r[k]==v for k,v in keys.items())]
    for backend,counts in [('trainium',[1,2,4,8,16]),('cuda',[1])]:
        for chips in counts:
            for case in cases:
                selected=select(backend=backend,chips=chips,case=case,group='pilot',warm=1)
                result=stats([x['sampling_seconds'] for x in selected]);assert result['n']==5
                if backend=='trainium':t['pilot'].append({'chips':chips,'case':case,'warm':result})
                else:g['pilot']['standard'][case]=result
            if backend=='trainium' and chips==1:continue
            selected=select(backend=backend,chips=chips,group='repeated97',warm=1,primary=1)
            result=stats([x['sampling_seconds'] for x in selected]);assert result['n']==20
            if backend=='trainium':t['repeated_97'].append({'chips':chips,'warm':result,'chip_seconds':chips*result['mean']})
            else:g['repeated_97']['standard']=result
    rate=config['historical_host_rate_usd_hour']
    for chips in (2,4,8,16):
        for case in cases:
            selected=select(backend='trainium',chips=chips,case=case,group='concurrency',warm=1)
            workers=16//chips;assert len(selected)==workers*5
            span=max(x['finished_at_epoch'] for x in selected)-min(x['started_at_epoch'] for x in selected)
            vps=len(selected)/span
            for repeat in range(1,6):
                wave=[x for x in selected if x['repeat']==repeat]
                assert len(wave)==workers and len({x['replica'] for x in wave})==workers
                assert min(x['finished_at_epoch'] for x in wave)>max(x['started_at_epoch'] for x in wave)
            t['concurrency'].append({'chips_per_replica':chips,'replicas':workers,'case':case,
                'completed_warm_requests':len(selected),'model_latency':stats([x['sampling_seconds'] for x in selected]),
                'wall_span_seconds':span,'observed_videos_minute':vps*60,
                'compute_usd_per_video_at_observed_saturation':rate/(vps*3600)})
    quality=list(csv.DictReader((HERE/'quality.csv').open()))
    for chips in (2,4,8,16):
        q=[r for r in quality if int(r['chips'])==chips];assert len(q)==16
        assert all(r['historical_baseline_verified']=='True' for r in q)
        errors=[float(r['rgb_mae']) for r in q]
        t['quality'].append({'chips':chips,'pairs':16,'exact_pixels':sum(r['pixel_exact']=='True' for r in q),
                            'mean_rgb_mae':statistics.mean(errors),'max_rgb_mae':max(errors)})
    return {'schema':'omni-hardware-scaling-summary/1','trainium':t,'gpu':g,
            'timing_contract':config['timing_contract'],'historical_host_rate_usd_hour':rate,
            'measurement_rows':len(rows),'quality_pairs':len(quality)}

def table(summary):
    t=summary['trainium'];g=summary['gpu'];fmt=lambda x:f"{x['mean']:.3f} ± {x['sd']:.3f}"
    lines=['# Hardware scaling: recomputed measurements','','Sampling seconds; mean ± sample standard deviation. Initial calls excluded.','',
           '## E.2 · Trainium2 single-request latency','',
           '| Platform | 25 frames (n=5) | Reference49 (n=5) | 97 frames (n=5) | 97 frames (n=20) |',
           '| --- | ---: | ---: | ---: | ---: |']
    cases=['robot-25','colorization-49','robot-97']
    for n in [1,2,4,8,16]:
        values=[fmt(next(x['warm'] for x in t['pilot'] if x['chips']==n and x['case']==c)) for c in cases]
        repeated=next((fmt(x['warm']) for x in t['repeated_97'] if x['chips']==n),'—')
        lines.append(f'| Trainium2, {n} chips | '+' | '.join(values)+' | '+repeated+' |')
    lines+=['','## E.2 · Fixed 16-chip throughput','',
            '| Workers × chips | 97-frame warm videos | Sampling seconds | Videos/min | Historical USD/1,000 videos |','| --- | ---: | ---: | ---: | ---: |']
    for r in t['concurrency']:
        if r['case']=='robot-97':lines.append(f"| {r['replicas']} × {r['chips_per_replica']} | {r['completed_warm_requests']} | {fmt(r['model_latency'])} | {r['observed_videos_minute']:.2f} | {1000*r['compute_usd_per_video_at_observed_saturation']:.2f} |")
    lines+=['','## E.2 · Output fidelity','',
            '| Chips | Pixel-exact pairs | Mean RGB MAE ×1,000 | Max sample MAE ×1,000 |','| --- | ---: | ---: | ---: |']
    for r in t['quality']:lines.append(f"| {r['chips']} | {r['exact_pixels']}/16 | {r['mean_rgb_mae']*1000:.3f} | {r['max_rgb_mae']*1000:.3f} |")
    lines+=['','## E.3 · One Trainium2 host versus one GPU','',
            'Five warm runs; a 16-chip trn2.48xlarge versus one RTX PRO 6000 Blackwell GPU.','',
            '| Workload | Trainium2 sampling (s) | GPU sampling (s) | Speedup |',
            '| --- | ---: | ---: | ---: |']
    for case,label in zip(cases,['25 frames','49 frames + reference','97 frames']):
        trn=next(r['warm'] for r in t['pilot'] if r['chips']==16 and r['case']==case)
        gpu=g['pilot']['standard'][case]
        lines.append(f"| {label} | {fmt(trn)} | {fmt(gpu)} | {gpu['mean']/trn['mean']:.1f}× |")
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--plot',action='store_true');a=p.parse_args()
    result=reproduce();a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(a.output/'tables.md').write_text(table(result))
    if a.plot:
        import subprocess,sys
        subprocess.run([sys.executable,str(HERE/'plot.py'),'--summary',str(a.output/'summary.json'),'--output',str(a.output/'scaling')],check=True)
    print(json.dumps({'verified':True,'measurement_rows':result['measurement_rows'],'quality_pairs':result['quality_pairs'],'output':str(a.output)}))
