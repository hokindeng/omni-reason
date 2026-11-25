#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--num-samples", type=int)
p.add_argument("--cohort", choices=["all", "gate-b"], default="all")
p.add_argument("--cache", default="/opt/Task_464/2026-09-07_wita_ingest")
p.add_argument("--output", default="/opt/Task_464/2026-09-07_gate_b_build/output")
if __name__ == "__main__":
    run(p.parse_args())
