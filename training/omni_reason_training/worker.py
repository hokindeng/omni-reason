"""Distributed worker launched by training/run.py; no second public CLI."""
import argparse
import random
import numpy as np
from .engine.entry import launch
from .engine.common import read
from .settings import Config


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True);p.add_argument('--session',required=True);p.add_argument('--checkpoint')
    args=p.parse_args()
    bundle=read(args.run+'/bundle.json')
    cfg=Config.from_yaml(bundle['inputs']['train_config']['path'])
    if cfg.device=='neuron':
        import torch_neuronx
    random.seed(cfg.training.seed);np.random.seed(cfg.training.seed)
    launch(args.run,args.session,args.checkpoint)


if __name__=='__main__':main()
