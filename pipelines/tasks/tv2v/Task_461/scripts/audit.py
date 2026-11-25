from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from core.base import validate_metadata


def probe(path: Path) -> dict:
    data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)], text=True))
    streams = data["streams"]
    videos = [s for s in streams if s.get("codec_type") == "video"]
    assert len(videos) == 1 and not any(s.get("codec_type") == "audio" for s in streams), path
    video = videos[0]
    assert video.get("codec_name") == "h264" and video.get("pix_fmt") == "yuv420p", path
    return video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--expected-commit", required=True)
    args = ap.parse_args()
    samples = sorted(args.output_root.glob("Task_461_funqa_*"))
    assert len(samples) == 4, f"expected 4 samples, found {len(samples)}"
    for sample in samples:
        assert {p.name for p in sample.iterdir()} == {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}, sample
        metadata = json.loads((sample / "metadata.json").read_text())
        validate_metadata(metadata, sample_id=sample.name, expected_commit=args.expected_commit, require_1_2=True)
        input_video, target_video = probe(sample / "input_video.mp4"), probe(sample / "target_video.mp4")
        assert int(input_video["nb_frames"]) == int(target_video["nb_frames"]), sample
        assert input_video["r_frame_rate"] == target_video["r_frame_rate"], sample
    print(json.dumps({"samples": len(samples), "audio_streams": 0, "status": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
