#!/usr/bin/env python3
"""Generate the first N or all candidates from an explicitly configured source inventory."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import TASK_ROOT, run
from src.pipeline.config import TASK_CONFIG


def main():
    selection = TASK_CONFIG["source_selection"]
    runtime_root = TASK_ROOT.parents[3] / "runtime-task504-v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", default=os.environ.get("TASK504_SOURCE_MANIFEST", selection.get("uri")))
    parser.add_argument("--manifest-sha256", default=os.environ.get("TASK504_MANIFEST_SHA256", selection.get("sha256")))
    parser.add_argument("--manifest-version-id", default=os.environ.get("TASK504_MANIFEST_VERSION_ID", selection.get("version_id")))
    parser.add_argument("--source-root", default=os.environ.get("TASK504_SOURCE_ROOT"),
                        help="Optional verified local mirror; otherwise use exact S3 versions")
    parser.add_argument("--output", default=os.environ.get("TASK504_OUTPUT", str(TASK_ROOT.parents[3] / "outputs" / "Task_504_accident_driver_attention_prediction")))
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--stage", choices=("validation", "full"), default=os.environ.get("TASK504_STAGE", "validation"))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--ffmpeg", default=os.environ.get("TASK504_FFMPEG", str(runtime_root / "ffmpeg") if (runtime_root / "ffmpeg").is_file() else "ffmpeg"))
    parser.add_argument("--ffprobe", default=os.environ.get("TASK504_FFPROBE", str(runtime_root / "ffprobe") if (runtime_root / "ffprobe").is_file() else "ffprobe"))
    args = parser.parse_args()
    for flag, environment in (("source_manifest", "TASK504_SOURCE_MANIFEST"),
                              ("manifest_sha256", "TASK504_MANIFEST_SHA256"),
                              ("output", "TASK504_OUTPUT")):
        if not getattr(args, flag):
            parser.error(f"configure {environment} or --{flag.replace('_', '-')}")
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
