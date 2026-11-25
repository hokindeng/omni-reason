"""Explicit hardware experiment launcher; no cloud operations or model algorithms."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','trainium','cuda'])
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--chip-ids',default='0')
    parser.add_argument('--advanced-cp',action='store_true')
    parser.add_argument('--warm',type=int,default=5)
    parser.add_argument('--cases',nargs='+',default=['robot-25','colorization-49','robot-97'])
    parser.add_argument('--baseline-output',type=Path)
    parser.add_argument('--sync-dir',type=Path)
    parser.add_argument('--sync-parties',type=int,default=1)
    parser.add_argument('--replica',type=int,default=0)
    args=parser.parse_args()
    if not 1<=args.warm<=100:parser.error('--warm must be between 1 and 100')
    from omni_reason.assets import model_files,prepare_assets,resource
    release=resource('weights.json')
    if args.stage=='prepare':
        from omni_reason.neuron.runner import make_cases,prepare
        rows=model_files()+[f for e in resource('examples.json').values() for f in e['files']]
        prepare_assets(args.assets,rows,release['hf_runtime_commit'],offline=True)
        args.work.mkdir(parents=True,exist_ok=False)
        make_cases(args.assets.resolve(),args.work)
        prepare(args.assets.resolve(),args.work,args.cases)
        return
    if not args.output:parser.error('--output is required for measurements')
    if args.output.exists():raise FileExistsError(args.output)
    prepare_assets(args.assets,model_files(),release['hf_runtime_commit'],offline=True)
    common=['--assets',str(args.assets.resolve()),'--prepared',str(args.work.resolve()/'prepared'),
            '--output',str(args.output.resolve()),'--cases',*args.cases]
    if args.stage=='cuda':
        subprocess.run([sys.executable,str(HERE/'cuda_benchmark.py'),*common,'--warm',str(args.warm)],check=True)
        return
    from omni_reason.neuron.topology import ChipLease,chip_ids,environment,topology
    ids=chip_ids(args.chip_ids)
    if len(ids)>2 and not args.advanced_cp:parser.error('Read the fidelity results and add --advanced-cp for 4/8/16 chips')
    env=environment(ids,cache=args.work/'neuron-cache')
    # The paper used global CFG gathering for all multi-chip measurements.
    # The application Engine uses paired CFG for two-chip serving.
    env['OMNI_CFG_GATHER_LAYOUT']='global';layout=topology(env)
    mode='sequential' if len(ids)==1 else 'parallel' if len(ids)==2 else 'cp-parallel'
    extra=['--tp','4','--cfg',str(layout['cfg']),'--cp',str(layout['cp']),
           '--modes',mode,'--repeat',str(args.warm+1),'--device','neuron']
    if args.baseline_output:extra+=['--baseline-output',str(args.baseline_output.resolve())]
    if args.sync_dir:
        if not 1<=args.sync_parties<=16 or not 0<=args.replica<args.sync_parties:parser.error('Invalid synchronized worker identity')
        args.sync_dir.mkdir(parents=True,exist_ok=True)
        extra+=['--sync-dir',str(args.sync_dir.resolve()),'--sync-parties',str(args.sync_parties),'--replica',str(args.replica)]
    with ChipLease(ids):
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={layout["ranks"]}',
                        str(HERE/'trainium_benchmark.py'),*common,*extra],env=env,check=True)

if __name__=='__main__':main()
