#!/usr/bin/env python3
"""Probe extracted Task 7 source-native quality cases and make contact sheets."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def probe(path: Path) -> dict[str, object]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration:format=duration,size",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.check_output(command, text=True))


def contact_sheet(case_root: Path, frame_count: int) -> Path:
    middle = max(0, frame_count // 2)
    last = max(0, frame_count - 1)
    expression = f"eq(n\\,0)+eq(n\\,{middle})+eq(n\\,{last})"
    output = case_root / "contact_sheet.jpg"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-loop",
        "1",
        "-i",
        str(case_root / "reference_image1.jpeg"),
        "-i",
        str(case_root / "input_video.mp4"),
        "-i",
        str(case_root / "target_video.mp4"),
        "-filter_complex",
        (
            f"[0:v]scale=320:180,split=3[r0][r1][r2];"
            f"[r0][r1][r2]hstack=3[ref];"
            f"[1:v]select='{expression}',scale=320:180,tile=3x1[in];"
            f"[2:v]select='{expression}',scale=320:180,tile=3x1[tgt];"
            f"[ref][in][tgt]vstack=3[out]"
        ),
        "-map",
        "[out]",
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output),
    ]
    subprocess.run(command, check=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    results = []
    for case in selection["cases"]:
        root = args.local_root / case["source_sample_id"]
        input_probe = probe(root / "input_video.mp4")
        target_probe = probe(root / "target_video.mp4")
        reference_probe = probe(root / "reference_image1.jpeg")
        input_stream = input_probe["streams"][0]
        target_stream = target_probe["streams"][0]
        frame_count = int(input_stream.get("nb_read_frames") or input_stream["nb_frames"])
        sheet = contact_sheet(root, frame_count)
        results.append(
            {
                **case,
                "input": input_probe,
                "target": target_probe,
                "reference": reference_probe,
                "contact_sheet": str(sheet),
            }
        )
        print(f"probed {case['source_sample_id']}")
    report = {
        "schema_version": "task7-refvideo6m-quality-probe/1",
        "selection_schema_version": selection["schema_version"],
        "case_count": len(results),
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
