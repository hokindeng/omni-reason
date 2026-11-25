"""Persistent TP4 sampler. Commands contain only locally prepared model inputs."""
import argparse
import json
import os
from pathlib import Path
import time
from omni_reason.neuron import runner


def commands(control, rank, dist, group, *, idle_heartbeat_seconds=5.0):
    if not 0 < idle_heartbeat_seconds <= 30:
        raise ValueError('Idle heartbeat must be between zero and thirty seconds')
    number=1
    while True:
        value=[None]
        if rank==0:
            path=control/'commands'/f'{number:08d}.json'
            deadline=time.monotonic()+idle_heartbeat_seconds
            while not path.exists() and time.monotonic()<deadline:
                time.sleep(min(.1,max(0,deadline-time.monotonic())))
            value[0]=json.loads(path.read_text()) if path.exists() else {'heartbeat':True}
        dist.broadcast_object_list(value,src=0,group=group)
        message=value[0]
        # Every rank participates during idle periods. This neither advances the
        # request number nor enters the model/accelerator computation path.
        if message=={'heartbeat':True}:continue
        if message.get('stop'):return
        work=Path(message['work']).resolve()
        root=control.parent.resolve()
        if not work.is_relative_to(root/'jobs') or work.is_symlink():raise ValueError('Job outside the dedicated worker root')
        yield number,work
        number+=1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--control',type=Path,required=True)
    args=p.parse_args()
    # runner's resident entry retains DiT and rank-0 VAE across commands.
    runner.sample(args.assets,None,None,resident_control=args.control,command_source=commands)
