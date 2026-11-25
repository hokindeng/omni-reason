#!/usr/bin/env python3
"""Emit Input video + natural Prompt + exact Reference text for a model adapter."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.conditioning import load_model_inputs

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('sample_directory')
args = parser.parse_args()
print(json.dumps(load_model_inputs(args.sample_directory), ensure_ascii=False, indent=2))
