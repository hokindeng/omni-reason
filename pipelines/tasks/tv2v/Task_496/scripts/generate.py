#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import census, generate, write_new_json, fetch_inventory


def main():
    p = argparse.ArgumentParser(description='Task_496 inventory-driven source census and continuation builder')
    p.add_argument('--mode', choices=['fetch','census','generate'], default='generate')
    p.add_argument('--source-manifest')
    p.add_argument('--work-dir', default='work')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--shard-limit', type=int)
    p.add_argument('--inventory', default=os.environ.get('TASK496_INVENTORY','work/inventory.json'))
    p.add_argument('--output', default='output')
    p.add_argument('--repository', default=str(Path(__file__).resolve().parents[4]))
    p.add_argument('--num-samples', type=int)
    p.add_argument('--selectors', help='comma-separated global inventory ordinals')
    p.add_argument('--s3-prefix')
    p.add_argument('--rehearsal', action='store_true')
    p.add_argument('--scope', choices=['validation','full'], default='validation')
    p.add_argument('--full-authorized', action='store_true', help='operator declaration of current Full authority after canonical prewrite and dual-PASS merge checks')
    p.add_argument('--report')
    a = p.parse_args()
    if a.mode == 'fetch':
        result=fetch_inventory(a.inventory)
        print(result['inventory_sha256'])
    elif a.mode == 'census':
        if not a.source_manifest:p.error('--source-manifest is required for census')
        census(a.source_manifest, a.work_dir, a.workers, a.shard_limit)
    else:
        if not a.inventory:p.error('--inventory is required for generation')
        result=generate(a.inventory,a.output,a.work_dir,a.repository,a.workers,a.num_samples,
                        [int(v) for v in a.selectors.split(',')] if a.selectors else None,
                        a.s3_prefix,a.rehearsal,a.scope,a.full_authorized)
        if a.report:write_new_json(a.report,result)


if __name__ == '__main__':
    main()
