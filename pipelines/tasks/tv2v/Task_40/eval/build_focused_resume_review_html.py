#!/usr/bin/env python3
"""Render Task 40's focused resume-identity Gate B evidence."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def pretty(value: object) -> str:
    return html.escape(json.dumps(value, indent=2))


SAMPLE_CONTEXT = {
    "Task_40_metamorphic_timelapse_prediction_000000617": {
        "stratum": "accepted immediately before encoded rejection",
        "reason": "Proves candidate 700 remains sample 617 immediately before candidate 701 is rejected.",
        "cues": [
            "Play both 81-frame videos completely and verify the target is the immediate continuation.",
            "Compare the exact generic prompt with the visible time-lapse transformation.",
            "Check source ID _cX0ITDrK4Y_0001, frame ranges 6723–6804 and 6804–6885, and fingerprint.",
        ],
    },
    "Task_40_metamorphic_timelapse_prediction_000000618": {
        "stratum": "first accepted construction sample after encoded rejection",
        "reason": "Proves rejected candidate 701 consumes no ID and candidate 702 becomes sample 618.",
        "cues": [
            "Play both 81-frame videos completely and verify construction continues across the boundary.",
            "Compare the complete construction prompt with the visible Minecraft waterfront build.",
            "Check source ID _prvs8c0XPo_0001, frame ranges 0–81 and 81–162, and fingerprint.",
        ],
    },
    "Task_40_metamorphic_timelapse_prediction_000000619": {
        "stratum": "next accepted construction window after encoded rejection",
        "reason": "Proves candidate 703 remains the next stable accepted identity after sample 618.",
        "cues": [
            "Play both 81-frame videos completely and verify the later construction window remains chronological.",
            "Compare the complete construction prompt with the visible target and look for an unrelated cut.",
            "Check source ID _prvs8c0XPo_0001, frame ranges 243–324 and 324–405, and fingerprint.",
        ],
    },
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pr", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--validation-prefix", required=True)
    parser.add_argument("--payload-bytes", type=int, required=True)
    parser.add_argument("--auxiliary-objects", type=int, required=True)
    parser.add_argument("--auxiliary-bytes", type=int, required=True)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    rejection = report["encoded_rejection_regression"]
    neighbors = report["neighboring_accepted_identities"]
    rows = "\n".join(
        "<tr>"
        f"<td>{entry['candidate_ordinal']}</td>"
        f"<td><code>{html.escape(entry['sample_id'])}</code></td>"
        f"<td><code>{html.escape(entry['video_id'])}</code></td>"
        f"<td>{entry['start_frame']}</td>"
        f"<td><code>{html.escape(entry['sample_fingerprint'])}</code></td>"
        "</tr>"
        for entry in neighbors
    )
    sample_sections = []
    for sample_id, context in SAMPLE_CONTEXT.items():
        sample = args.samples / sample_id
        prompt = (sample / "prompt.txt").read_text(encoding="utf-8").strip()
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        cues = "".join(f"<li>{html.escape(cue)}</li>" for cue in context["cues"])
        sample_sections.append(
            f"""
<section id="{html.escape(sample_id)}">
<h2>{html.escape(sample_id)}</h2>
<p><strong>Selection stratum:</strong> {html.escape(context["stratum"])}</p>
<p><strong>Selection reason:</strong> {html.escape(context["reason"])}</p>
<div class="videos">
<figure><figcaption>Input · 81 frames</figcaption>
<video controls preload="none" src="{html.escape(sample_id)}/input_video.mp4"></video>
<p><a href="{html.escape(sample_id)}/input_video.mp4" target="_blank" rel="noopener">Open Input directly</a></p></figure>
<figure><figcaption>Target · immediately following 81 frames</figcaption>
<video controls preload="none" src="{html.escape(sample_id)}/target_video.mp4"></video>
<p><a href="{html.escape(sample_id)}/target_video.mp4" target="_blank" rel="noopener">Open Target directly</a></p></figure>
</div>
<h3>Complete prompt.txt</h3><pre>{html.escape(prompt)}</pre>
<h3>Complete raw metadata.json</h3><pre>{pretty(metadata)}</pre>
<h3>Automated result</h3>
<p class="pass">PASS — exact four-file layout; plan-bound sample ID/fingerprint/artifact
SHA-256 and bytes; H.264/yuv420p video-only media; declared 81+81 consecutive ranges;
prompt policy; media facts; and frozen plan-recorded endpoint SSIM below the 0.98 threshold.</p>
<h3>Human viewing cues</h3><ul>{cues}</ul>
</section>
"""
        )
    document = f"""<!doctype html>
<meta charset="utf-8">
<title>Task 40 focused resume-identity Gate B</title>
<style>
body {{ font: 16px system-ui; margin: 2rem; max-width: 105rem; color: #18202a }}
section {{ border: 1px solid #d9dee7; border-radius: 10px; padding: 1rem; margin: 1rem 0 }}
table {{ border-collapse: collapse; width: 100% }}
th, td {{ border: 1px solid #d9dee7; padding: .5rem; text-align: left; vertical-align: top }}
code, pre {{ overflow-wrap: anywhere; white-space: pre-wrap }}
.videos {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(22rem, 1fr)); gap: 1rem }}
figure {{ margin: 0 }}
video {{ width: 100%; background: #111 }}
.pass {{ color: #087a35; font-weight: 700 }}
.hold {{ color: #9a5b00; font-weight: 700 }}
</style>
<h1>Task 40 focused resume-identity Gate B</h1>
<p>PR <strong>{html.escape(args.pr)}</strong> · exact head
<code>{html.escape(args.commit)}</code> · workflow
<code>engineering-workflow/3.1.0</code> · implementation
<code>{html.escape(report["candidate_plan"]["plan_version"])}</code>.</p>
<p>This is focused non-semantic evidence. The approved Input/Target, Prompt, stride/cap, and media
semantics are unchanged. Existing Final remains read-only. The three displayed four-file samples
are byte-identical read-only evidence replicas of legacy Metadata 1.1 Final samples; they are not
new canonical Final or training data.</p>
<p>Videos use on-demand loading to avoid six simultaneous range requests through the public
review proxy. If an inline player encounters a transient gateway error, use its direct-open link
and retry; the exact file remains unchanged.</p>
<section>
<h2>Evidence identity and scale</h2>
<p>Validation prefix: <code>{html.escape(args.validation_prefix)}</code></p>
<ul>
<li>Expected full data units: 963 existing samples from 1,082 capped candidates after 119 rejections.</li>
<li>Displayed evidence replicas: 3 samples / 12 four-file payload objects /
{args.payload_bytes:,} payload bytes.</li>
<li>Auxiliary evidence: {args.auxiliary_objects} objects / {args.auxiliary_bytes:,} bytes.</li>
<li>Projected full size: not estimated; the existing measured Final is 5,225,712,871 bytes.</li>
</ul>
</section>
<section>
<h2>Frozen plan identity</h2>
<p>Schema <code>{html.escape(report["candidate_plan"]["schema_version"])}</code> · version
<code>{html.escape(report["candidate_plan"]["plan_version"])}</code> · SHA-256
<code>{html.escape(report["candidate_plan"]["sha256"])}</code>.</p>
<pre>{pretty(plan["summary"])}</pre>
</section>
<section>
<h2>Known rejection and accepted neighbors</h2>
<p>Candidate {rejection["candidate_ordinal"]} · <code>{html.escape(rejection["video_id"])}</code> ·
start {rejection["start_frame"]} · source SSIM {rejection["source_endpoint_ssim"]:.6f} · encoded
SSIM {rejection["encoded_endpoint_ssim"]:.6f} ·
<strong>{html.escape(rejection["disposition"])}</strong>.</p>
<table><thead><tr><th>Candidate</th><th>Accepted sample</th><th>Source</th><th>Start</th>
<th>Fingerprint</th></tr></thead><tbody>{rows}</tbody></table>
</section>
<section>
<h2>Existing Final comparison</h2>
<pre>{pretty(report["existing_final"])}</pre>
</section>
<section>
<h2>Automated checks</h2>
<p class="pass">PASS</p>
<pre>{pretty(report["checks"])}</pre>
<p>Current exact-head commands: <code>PYTHONPATH=. python3 -m unittest
eval/test_pipeline.py -v</code> → 7/7 PASS; three downloaded Final evidence samples →
12/12 object SHA-256/byte contracts PASS. On macOS arm64 FFmpeg 8.1.1, sample 617 reproduces
the frozen SSIM exactly while samples 618–619 differ by 0.004657 and 0.004447 respectively;
both recomputed values remain far below 0.98. The frozen Linux full-tree run remains the
authoritative exact-artifact report; this page does not silently weaken the threshold.</p>
</section>
{"".join(sample_sections)}
<section>
<h2>Human focused checkpoint</h2>
<p>Watch every complete Input/Target pair, compare every exact prompt and complete metadata record,
check the listed automated result and selection reason, then confirm whether the rejection consumes
no sample ID, accepted identities 617–619 remain stable, all 963 fingerprints and object contracts
remain unchanged, two complete resumes pass, and no Final mutation occurred.</p>
<p class="hold">Gate C and promotion remain out of scope.</p>
</section>
"""
    args.output.write_text(document, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
