"""Reuse verified rolling prefetch, passing every batch/destination explicitly."""
import argparse
import os
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import sqlite3
import time
from .common import bootstrap,read,sha,write_json
from .config import RuntimeConfig
from .allocation import Plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--ahead',type=int,default=256)
    p.add_argument('--past',type=int,default=8);p.add_argument('--warm',type=int,default=64)
    p.add_argument('--workers',type=int,default=12);p.add_argument('--once',action='store_true')
    a=p.parse_args();bootstrap();run=Path(a.run);bundle=read(run/'bundle.json')
    cfg=RuntimeConfig.load(bundle['inputs']['runtime']['path'])
    if cfg.sigma_target_lengths=='per_sample_fp32':
        os.environ['OMNI_REASON_ALLOW_BATCH_GT_1']='1'
    if not cfg.cache.connector_metadata or not cfg.allocation or not cfg.prepared_manifest:
        raise ValueError('Rolling prefetch requires prepared manifest, allocation and connector metadata')
    import boto3
    from botocore.config import Config as S3Config
    from configs import Config
    from manifest_runtime import _read_prepared
    from indexed_manifest import IndexedRows
    from prefetch_connector_cache import RollingWindow
    from .cache import install
    h=Config.from_yaml(bundle['inputs']['h_config']['path'])
    prepared=_read_prepared(cfg.prepared_manifest,bundle['inputs']['prepared_manifest']['sha256'])
    binding=prepared['binding'];plan=Plan(cfg.allocation)
    if plan.proof['manifest_sha256']!=binding['source']['sha256']:
        raise ValueError('Prefetch plan manifest mismatch')
    index=Path(cfg.cache.connector_metadata)/'connector-index.sqlite'
    if sha(index)!=bundle['inputs']['connector_index']['sha256']:
        raise ValueError('Connector index changed')
    rows=IndexedRows(binding['view']['path'],binding['index']['path'],binding['row_count'])
    db=sqlite3.connect(index.resolve().as_uri()+'?mode=ro',uri=True)
    cache=install(cfg.cache.root,cfg.cache.max_bytes,cfg.cache.min_free_bytes)
    client=boto3.client('s3',region_name=cfg.cache.region,config=S3Config(max_pool_connections=a.workers,
        connect_timeout=5,read_timeout=20,retries={'mode':'standard','total_max_attempts':3}))
    window=RollingWindow(plan,rows,db,h.data.data_root,cache,a.ahead,a.past,batch=plan.proof['global_batch'])
    ready=set();pending={};order=deque();keys=set();completed=-1;counts=Counter();failure=None
    def work(job):
        kind,value=job
        if kind=='local':return cache.prepare_local(value)
        args=dict(Bucket=cfg.cache.bucket,Key=value['key'])
        if value['version'] is not None:args['VersionId']=value['version']
        return cache.prepare_connector(client,value,**args)
    def status():
        through=window.ready_through(completed,ready)
        write_json(run/'prefetch-progress.json',dict(time=time.time(),completed_step=completed,
            ready_through=through,warm_ready=through>=min(window.total_steps,completed+a.warm),
            full_window_ready=keys<=ready,pending=len(pending),counts=dict(counts),cache=cache.status(),
            failure=failure,global_batch=plan.proof['global_batch']),replace=True)
    try:
        with ThreadPoolExecutor(a.workers) as pool:
            while True:
                progress=run/'progress.json';value=read(progress)['step'] if progress.exists() else 0
                if value<completed:raise ValueError('Training progress moved backwards')
                if value!=completed:
                    completed=value;ordered,keys,_=window.update(completed)
                    ready.intersection_update(keys);order=deque(k for k in ordered if k not in ready and k not in pending.values())
                while order and len(pending)<a.workers:
                    key=order.popleft();pending[pool.submit(work,window.jobs[key])]=key
                if pending:
                    done,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                    for future in done:
                        key=pending.pop(future);receipt=future.result();counts[receipt['mode']]+=1
                        if receipt['ready']:ready.add(key)
                        elif key in keys:
                            order.append(key);counts['capacity_delays']+=1;time.sleep(1)
                else:time.sleep(2)
                status()
                if keys<=ready and (a.once or completed>=window.total_steps):break
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc));status();raise
    finally:
        db.close();rows.close();plan.close()


if __name__=='__main__':main()

