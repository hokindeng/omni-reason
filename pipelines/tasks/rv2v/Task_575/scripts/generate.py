#!/usr/bin/env python3
"""Generate complete VIPSeg panoptic sequences; formal mode requires clean code."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.pipeline import run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-root', default=os.environ.get('RV2V_RAW_ROOT'))
parser.add_argument('--inventory', default=os.environ.get('RV2V_INVENTORY'))
parser.add_argument('--output-root', default=os.environ.get('RV2V_OUTPUT_ROOT'))
parser.add_argument('--report-root', default=os.environ.get('RV2V_REPORT_ROOT'))
parser.add_argument('--repository', default=str(TASK_ROOT.parents[2]))
parser.add_argument('--num-samples', type=int)
parser.add_argument('--source-id', action='append')
parser.add_argument('--preview', action='store_true', help='nonformal output using preview.json; never invent a commit')
args = parser.parse_args()
print(json.dumps(run(args), indent=2))
