"""Development-only media probe; never creates canonical samples or Gate evidence."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import make_media
from src.pipeline.source import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    candidates = [r for r in manifest["rows"] if len(r["history_records"]) <= 5]
    selected = [
        next(r for r in candidates if r["mode"] == mode) for mode in ("tap", "swipe")
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    reports = []
    for row in selected:
        destination = args.output / ("development-" + row["mode"])
        destination.mkdir()
        geometry, audits = make_media(row, args.source_root, destination)
        (destination / "instruction.txt").write_text(row["instruction"] + "\n")
        report = {
            "status": "DEVELOPMENT_ONLY",
            "canonical_sample_written": False,
            "source_candidate_id": row["sample_id"],
            "mode": row["mode"],
            "instruction": row["instruction"],
            "subset": row["subset"],
            "episode_id": row["episode_id"],
            "step_id": row["step_id"],
            "geometry": geometry,
            "audits": audits,
            "media": [
                {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
                for p in sorted(destination.glob("*.mp4"))
            ],
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
    (args.output / "development-report.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
