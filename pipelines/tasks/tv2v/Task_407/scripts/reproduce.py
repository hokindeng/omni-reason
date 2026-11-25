#!/usr/bin/env python3
"""Three-sample byte reproduction; compare against a separately fully audited run.

This command does not claim an independent deep-media audit. Its purpose is to
prove that another machine produces the exact four bytes of that audited run.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generator import config
from src.generator.circuit import construct
from src.generator.generator import FILES, digest, metadata, producing_commit
from src.generator.render import encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists() or args.report.exists():
        raise ValueError("reproduction destinations must be new")
    commit = producing_commit(ROOT.parents[2], not args.development)
    args.output_root.mkdir(parents=True)
    rows = []
    for index in [0, 5002, 9999]:
        path = args.output_root / config.sample_id(index)
        path.mkdir()
        scene = construct(index)
        for role in ["input", "target"]:
            encode(scene, role, path / f"{role}_video.mp4")
        (path / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
        (path / "metadata.json").write_text(json.dumps(metadata(index, scene, commit), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows.append({"candidate_index": index, "sample_id": config.sample_id(index),
                     "objects": [{"file": name, "bytes": (path / name).stat().st_size, "sha256": digest(path / name)} for name in sorted(FILES)]})
        print(json.dumps({"reproduced_candidate": index}), flush=True)
    report = {"schema": "task407-byte-reproduction/1", "formal": not args.development,
              "status": "REPRODUCED_AWAITING_COMPARISON", "deep_media_audit": "separate audited reference required",
              "producing_commit": commit, "samples": rows}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
