from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.base import validate_metadata

parser = argparse.ArgumentParser()
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--expected-commit", required=True)
args = parser.parse_args()
samples = sorted(p for p in args.output_root.iterdir() if p.is_dir())
if not samples: raise SystemExit("no samples")
required = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
for sample in samples:
    if {p.name for p in sample.iterdir()} != required:
        raise SystemExit(f"four-file contract failed: {sample.name}")
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample.name, args.expected_commit)
    for role in ("input_video", "target_video"):
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(sample / f"{role}.mp4")], check=True, capture_output=True, text=True)
        streams = json.loads(probe.stdout)["streams"]
        video = next(s for s in streams if s["codec_type"] == "video")
        if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p":
            raise SystemExit(f"Chrome media profile failed: {sample.name}/{role}")
        if any(s["codec_type"] == "audio" for s in streams):
            raise SystemExit(f"visual-only contract failed: audio stream present in {sample.name}/{role}")
print(json.dumps({"status": "PASS", "sample_count": len(samples), "sample_ids": [p.name for p in samples]}, ensure_ascii=False, indent=2))
