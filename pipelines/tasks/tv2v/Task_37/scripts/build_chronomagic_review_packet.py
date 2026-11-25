#!/usr/bin/env python3
"""Render deterministic whole-video contact sheets for Task 37 ChronoMagic review."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
from pathlib import Path
import subprocess


def _render(item: tuple[dict, Path, Path]) -> tuple[str, str | None]:
    row, video_root, output = item
    source = video_root / row["filename"]
    target = output / "sheets" / f"{row['video_id']}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = float(row["media_probe"]["format"]["duration"])
    fps = 12.0 / max(duration, 0.001)
    command = [
        "ffmpeg", "-y", "-v", "error", "-i", str(source), "-an",
        "-vf", f"fps={fps:.12f},scale=240:135:reset_sar=1,tile=4x3,format=yuvj420p",
        "-frames:v", "1", "-q:v", "3", str(target),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return row["video_id"], result.stderr.strip() or None if result.returncode else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    rows = [row for row in audit["rows"] if row["automatic_gate_a_condition_candidate"]]
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        errors = dict(executor.map(_render, [(row, args.video_root, args.output) for row in rows]))
    failures = {key: value for key, value in errors.items() if value}
    if failures:
        raise RuntimeError(json.dumps(failures, indent=2))
    cards = []
    for row in rows:
        cards.append(
            '<article class="card" data-id="{id}"><h2>{id}</h2>'
            '<img loading="lazy" src="sheets/{id}.jpg" alt="12-frame whole-video contact sheet">'
            '<p>{caption}</p><dl><dt>frames</dt><dd>{frames}</dd>'
            '<dt>48-frame capacity</dt><dd>{capacity}</dd></dl></article>'.format(
                id=html.escape(row["video_id"]), caption=html.escape(row["caption"] or ""),
                frames=row["decoded_frame_count"], capacity=row["disjoint_48_frame_capacity"],
            )
        )
    document = """<!doctype html><html><head><meta charset=utf-8><title>Task 37 ChronoMagic audit</title>
<style>body{background:#09131d;color:#eef5fa;font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:18px}.card{background:#102536;border:1px solid #31536a;border-radius:12px;padding:14px}.card img{width:100%;height:auto;background:#000}.card h2{font-size:16px}.card p{line-height:1.45}dl{display:flex;gap:12px}dt{color:#8fcde9}</style></head><body>
<h1>Task 37 · ChronoMagic full-audit candidate packet</h1><p>Each sheet samples the complete source video in chronological order (4×3). Caption screening is not acceptance.</p><main>""" + "\n".join(cards) + "</main></body></html>\n"
    (args.output / "review.html").write_text(document)
    print(json.dumps({"candidate_count": len(rows), "review_html": str(args.output / 'review.html')}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
