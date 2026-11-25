#!/usr/bin/env python3
from pathlib import Path
import subprocess,sys

ROOT=Path(__file__).resolve().parents[1]
raise SystemExit(subprocess.call([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-p','test_*.py']))
