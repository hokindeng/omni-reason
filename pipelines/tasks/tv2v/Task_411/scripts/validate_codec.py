#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.pipeline.pipeline import validate_codec

p=argparse.ArgumentParser(); p.add_argument("paths",nargs="+",type=Path); p.add_argument("--fps",required=True,type=float); a=p.parse_args()
print(json.dumps({str(path):validate_codec(path,a.fps) for path in a.paths},indent=2))
