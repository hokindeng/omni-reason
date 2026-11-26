import argparse
import json
from .entry import launch, prepare, verify_patches
from .control import submit,wait_receipt


def main():
    parser=argparse.ArgumentParser(description='Pinned H training baseline')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('verify')
    p=commands.add_parser('prepare')
    p.add_argument('--run',required=True);p.add_argument('--h-config',required=True)
    p.add_argument('--runtime',required=True);p.add_argument('--init-weights');p.add_argument('--parent-phase')
    p.add_argument('--parent-mode',choices=['model-only','model-and-rng','model-and-optimizer'],default='model-and-optimizer')
    p=commands.add_parser('train')
    p.add_argument('--run',required=True);p.add_argument('--session',required=True);p.add_argument('--resume')
    p=commands.add_parser('request')
    p.add_argument('--run',required=True);p.add_argument('--action',choices=['weights','full','save-stop'],required=True)
    p.add_argument('--at',type=int);p.add_argument('--id');p.add_argument('--wait',type=float,default=0)
    args=parser.parse_args()
    if args.command=='verify':
        print(json.dumps(verify_patches()))
    elif args.command=='prepare':
        prepare(args.run,args.h_config,args.runtime,args.init_weights,args.parent_phase,args.parent_mode)
        print(json.dumps(dict(status='PREPARED_NOT_LAUNCHED',run=args.run)))
    elif args.command=='train':
        launch(args.run,args.session,args.resume)
    else:
        record=submit(args.run,args.action,args.at,args.id)
        print(json.dumps(record),flush=True)
        if args.wait:
            print(json.dumps(wait_receipt(args.run,record['id'],args.wait)))


if __name__=='__main__':
    main()

