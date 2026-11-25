#!/usr/bin/env python3
"""Build one standalone public diagnostic HTML page with embedded MP4 media."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path


def data_uri(path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    samples = []
    for sample_dir in sorted(path for path in args.demo_root.iterdir() if path.is_dir()):
        record = json.loads((sample_dir / "demo.json").read_text(encoding="utf-8"))
        if record.get("formal_validation") is not False:
            raise ValueError(f"demo must explicitly be non-formal: {sample_dir}")
        samples.append(
            {
                "id": sample_dir.name,
                "record": record,
                "prompt": (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip(),
                "input": data_uri(sample_dir / "input_video.mp4"),
                "target": data_uri(sample_dir / "target_video.mp4"),
            }
        )
    if not samples:
        raise ValueError("no demo samples found")

    cards = []
    for number, sample in enumerate(samples, 1):
        record = sample["record"]
        candidate = record["candidate"]
        media = record["media"]
        cues = (
            "Verify wrist motion and contact timing align with both tactile panels; "
            "left/right finger identity must remain fixed."
        )
        cards.append(f"""
        <article class="sample" data-sample="{html.escape(sample['id'])}">
          <div class="sample-head">
            <div><span class="eyebrow">SAMPLE {number:02d}</span><h2>{html.escape(sample['id'])}</h2></div>
            <span class="status">Diagnostic demo · not Gate B evidence</span>
          </div>
          <div class="tags">
            <span>{html.escape(candidate['subset'])}</span><span>81 frames</span><span>20 FPS</span>
            <span>Input {media['input']['width']}×{media['input']['height']}</span>
            <span>Target {media['target']['width']}×{media['target']['height']}</span>
          </div>
          <p class="source"><b>Episode:</b> {html.escape(candidate['task_suite'])}_task{candidate['publisher_task_id']} / {html.escape(candidate['aligned_demo'])} · frames {candidate['start']}–{candidate['stop_exclusive'] - 1}<br>
          <b>Language:</b> {html.escape(record['language'])}<br><b>Review cue:</b> {html.escape(cues)}</p>
          <div class="controls">
            <button class="play">Play synchronized pair</button><button class="replay">Replay</button>
            <span class="playback">Ready · 0%</span>
          </div>
          <div class="videos">
            <section class="video-card"><div class="video-title"><b>INPUT</b><span>eye_in_hand_rgb</span></div>
              <video class="input" preload="metadata" playsinline muted src="{sample['input']}"></video>
              <button class="fullscreen" data-role="input">Enlarge input</button>
            </section>
            <section class="video-card"><div class="video-title"><b>TARGET</b><span>left tactile │ right tactile</span></div>
              <video class="target" preload="metadata" playsinline muted src="{sample['target']}"></video>
              <button class="fullscreen" data-role="target">Enlarge target</button>
            </section>
          </div>
          <div class="prompt"><span>EXACT PROMPT</span><p>{html.escape(sample['prompt'])}</p></div>
        </article>""")

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task 627 sample demo</title><style>
:root{{--bg:#06111b;--panel:#0e2839;--panel2:#081b29;--line:#28546b;--cyan:#56ddff;--text:#f4f8fb;--muted:#a9bdc9;--gold:#ffc84a}}
*{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(circle at 20% 0,#12364b 0,transparent 32%),var(--bg);color:var(--text);font-family:Inter,ui-sans-serif,system-ui,sans-serif}}
main{{width:min(1180px,calc(100% - 32px));margin:auto;padding:38px 0 70px}} h1{{font-size:clamp(30px,5vw,58px);line-height:1.02;margin:8px 0 16px;max-width:950px}} .lede{{color:var(--muted);font-size:17px;max-width:900px;line-height:1.6}} .kicker,.eyebrow,.prompt span{{font:700 12px ui-monospace,monospace;letter-spacing:.13em;color:var(--cyan)}}
.notice{{margin:24px 0 34px;padding:14px 16px;border:1px solid #745f21;background:#2b240d;color:#ffe89b;border-radius:10px}}
.sample{{background:linear-gradient(160deg,var(--panel),#0a2130);border:1px solid var(--line);border-radius:16px;padding:20px;margin:22px 0;box-shadow:0 18px 50px #0006}}
.sample-head{{display:flex;justify-content:space-between;gap:20px;align-items:start}} h2{{font-size:21px;overflow-wrap:anywhere;margin:10px 0 12px}} .status{{color:var(--gold);font:700 12px ui-monospace,monospace;text-align:right}}
.tags{{display:flex;flex-wrap:wrap;gap:7px}} .tags span{{border:1px solid #39718c;background:#0a3348;border-radius:999px;padding:5px 9px;font:700 11px ui-monospace,monospace}}
.source{{line-height:1.55;font-size:13px;color:#d8e5ec}} .controls{{display:flex;align-items:center;gap:9px;padding:10px;background:#061722;border-radius:10px;margin:14px 0 12px}}
button{{border:1px solid #39718c;background:#0b4260;color:white;font-weight:700;border-radius:8px;padding:9px 12px;cursor:pointer}} button:hover{{background:#0d567b}} .playback{{font:12px ui-monospace,monospace;color:var(--muted)}}
.videos{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} .video-card{{border:1px solid #39718c;border-radius:10px;overflow:hidden;background:#02080c;position:relative}} .video-title{{display:flex;justify-content:space-between;padding:9px 11px;font-size:12px;color:var(--muted)}} video{{display:block;width:100%;aspect-ratio:16/9;background:black;object-fit:contain}} .fullscreen{{position:absolute;right:9px;bottom:9px;font-size:11px;padding:7px 9px}}
.prompt{{margin-top:12px;border-left:4px solid var(--cyan);background:#071b28;padding:12px 14px}} .prompt p{{margin:6px 0 0;line-height:1.55}} footer{{color:var(--muted);font-size:12px;margin-top:32px}}
@media(max-width:760px){{.videos{{grid-template-columns:1fr}}.sample-head{{display:block}}.status{{display:block;text-align:left;margin-bottom:10px}}}}
</style></head><body><main>
<span class="kicker">SOFTVTBENCH · TASK 627 · PUBLIC SAMPLE DEMO</span>
<h1>Wrist RGB → bilateral tactile marker video</h1>
<p class="lede">Three deterministic 81-frame examples from the pinned public SoftVTBench revision. Each target is one video: publisher left-finger tactile on the left, right-finger tactile on the right, synchronized to the wrist-camera input.</p>
<div class="notice"><b>Scope:</b> local diagnostic media only. This page is not a formal Validation upload, workflow evidence packet, human attestation, or Final dataset release.</div>
{''.join(cards)}
<footer>Source: Arthur12137/SoftVTBench · revision fd2793a19310b5ba4ac6518f9a17ff43d56f6651 · Apache-2.0 · synthetic robot-manipulation data.</footer>
</main><script>
document.querySelectorAll('.sample').forEach(card=>{{
  const a=card.querySelector('.input'), b=card.querySelector('.target'), status=card.querySelector('.playback');
  const sync=()=>{{if(Math.abs(a.currentTime-b.currentTime)>.10)b.currentTime=a.currentTime; status.textContent=(a.paused?'Paused':'Playing')+' · '+Math.round((a.currentTime/(a.duration||1))*100)+'%';}};
  card.querySelector('.play').onclick=async()=>{{b.currentTime=a.currentTime; await Promise.allSettled([a.play(),b.play()]);}};
  card.querySelector('.replay').onclick=async()=>{{a.currentTime=0;b.currentTime=0;await Promise.allSettled([a.play(),b.play()]);}};
  a.addEventListener('timeupdate',sync); a.addEventListener('play',()=>b.play()); a.addEventListener('pause',()=>b.pause()); a.addEventListener('ended',()=>{{b.pause();status.textContent='Complete · 100%';}});
  card.querySelectorAll('.fullscreen').forEach(btn=>btn.onclick=()=>card.querySelector('.'+btn.dataset.role).requestFullscreen?.());
}});
</script></body></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8", newline="\n")
    print(json.dumps({"output": str(args.output), "bytes": args.output.stat().st_size, "samples": len(samples)}, indent=2))


if __name__ == "__main__":
    main()
