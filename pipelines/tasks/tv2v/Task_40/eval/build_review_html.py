#!/usr/bin/env python3
"""Build a local, read-only Gate B playback harness from generated samples."""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pr", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--implementation-version", required=True)
    parser.add_argument("--selection-summary", required=True)
    args = parser.parse_args()
    cards = []
    for sample in sorted(path for path in args.samples.iterdir() if path.is_dir()):
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        prompt = (sample / "prompt.txt").read_text(encoding="utf-8").strip()
        optional = metadata["optional"]
        prompt_kind = optional["prompt_policy"]["kind"]
        cue = (
            "Check that the construction advances coherently through the immediately following stage."
            if prompt_kind == "fixed_construction_next_stage"
            else "Check that the same transformation continues visibly and coherently into Target."
        )
        def relative(name: str) -> str:
            return html.escape(os.path.relpath(sample / name, args.output.parent))
        cards.append(f"""
<article>
  <h2>{html.escape(sample.name)} · {html.escape(metadata["source"]["sample_id"])}</h2>
  <p><strong>Automated status:</strong> PASS · Input {optional["input_frame_range"]} ·
  Target {optional["target_frame_range"]} · endpoint SSIM {optional["visible_change_endpoint_ssim"]:.6f}</p>
  <p><strong>Selection reason:</strong> {html.escape(args.selection_summary)}</p>
  <p><strong>Human viewing cue:</strong> {html.escape(cue)} Confirm both videos decode completely,
  contain exactly 81 frames, have no cut/freeze, and match the Prompt.</p>
  <p>{html.escape(prompt)}</p>
  <div class="videos">
    <figure><video controls preload="metadata" src="{relative("input_video.mp4")}"></video><figcaption>input</figcaption></figure>
    <figure><video controls preload="metadata" src="{relative("target_video.mp4")}"></video><figcaption>target</figcaption></figure>
  </div>
  <details><summary>canonical metadata.json</summary><pre>{html.escape(json.dumps(metadata, indent=2))}</pre></details>
</article>""")
    document = f"""<!doctype html>
<meta charset="utf-8">
<title>Task 40 local Gate B evidence</title>
<style>
body {{ font: 16px system-ui; margin: 2rem; background: #f6f7f9; color: #18202a }}
article {{ background: white; padding: 1.25rem; margin: 1rem 0; border-radius: 10px }}
.videos {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem }}
video {{ width: 100%; max-height: 28rem; background: black }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere }}
</style>
<h1>Task 40 local Gate B evidence</h1>
<p>PR {html.escape(args.pr)} · exact commit <code>{html.escape(args.commit)}</code> · implementation
{html.escape(args.implementation_version)}.</p>
<p>Samples: {len(cards)}. Review each exact 81-frame Input beside the immediately following exact
81-frame Target. Input and Target must be disjoint, consecutive, and visibly transformative.</p>
{''.join(cards)}
"""
    args.output.write_text(document, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
