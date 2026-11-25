#!/usr/bin/env python3
"""Render the unsealed Gate B review HTML using the team's common layout."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from urllib.parse import urlparse

TASK_NAME = "same_time_background_and_scenery_replacement"


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def render(manifest: dict, media_base: str) -> str:
    if manifest.get("formal_gate_b") is not False or len(manifest["samples"]) != 8:
        raise ValueError("Expected eight nonformal preparations")
    parsed = urlparse(media_base)
    if parsed.scheme != "https" or parsed.netloc != "review.example.com":
        raise ValueError("Unexpected review media host")

    cards: list[str] = []
    for index, sample in enumerate(manifest["samples"], start=1):
        sample_id = f"Task_428_{TASK_NAME}_{index - 1:09d}"
        media_figures: list[str] = []
        for role in ("input", "target"):
            media = sample["media"][role]
            if (media["width"], media["height"], media["fps"], media["num_frames"]) != (512, 512, 15, 81):
                raise ValueError("Media contract mismatch")
            url = media_base.rstrip("/") + "/" + media["sha256"] + ".mp4"
            media_figures.append(
                f'''<figure data-media-shell><figcaption><b>{role.upper()}</b> · 81 frames · 15 FPS · Fit to screen · source 512×512</figcaption>
<video controls playsinline preload="metadata" data-role="{role}" src="{_e(url)}"></video>
<div class="media-controls"><button type="button" data-media-toggle aria-label="Play {role} video">Play</button>
<input type="range" min="0" max="1000" value="0" step="1" data-media-seek aria-label="{role} video playback position">
<span class="media-time" data-media-time>0:00 / 0:05</span><button type="button" data-media-mute>Mute</button>
<button type="button" data-media-expand>Enlarge</button></div></figure>'''
            )
        cues = "".join(f"<li>{_e(cue)}</li>" for cue in sample["viewing_cues"])
        cards.append(
            f'''<article class="sample" data-sample="{_e(sample_id)}">
<header class="sample-head"><div><span class="eyebrow">SAMPLE {index:02d}</span>
<h2>{_e(sample_id)}</h2></div>
<span class="completion" data-completion>not fully played</span></header>
<p><b>Source:</b> Procgen Benchmark · <code>{_e(sample["candidate_id"])}</code><br>
<b>Selection:</b> {_e(sample["selection_reason"])}</p>
<div class="playbar"><button type="button" data-play>Start complete review</button>
<button type="button" data-replay>Replay pair</button><button type="button" data-pause>Pause pair</button>
<span data-play-status>Input and Target not completed.</span></div>
<div class="pair">{media_figures[0]}{media_figures[1]}</div>
<section class="prompt"><span>EXACT PROMPT</span>{_e(sample["prompt"])}</section>
<section class="cues"><b>Watch for</b><ol>{cues}</ol></section>
<section class="human-checklist"><h3>Required human checks</h3>
<p>Play the complete synchronized pair and check these visible points:</p>
<div class="sample-check-actions"><button type="button" data-complete-sample="{_e(sample_id)}">✓ Check all for this sample</button><span data-sample-check-state>0 / 3 checks complete</span></div>
<table><thead><tr><th>Question</th><th>Owner</th><th>Human Evaluator</th></tr></thead><tbody>
<tr><td>The replacement scenery stays behind the subjects and remains stable for the full 81 frames.</td><td class="human-cell"><input type="checkbox" data-human-check="scenery" data-review-role="owner"></td><td class="human-cell"><input type="checkbox" disabled data-review-role="human-evaluator"></td></tr>
<tr><td>The characters and interactive objects keep their original appearance, positions, actions and timing.</td><td class="human-cell"><input type="checkbox" data-human-check="entities" data-review-role="owner"></td><td class="human-cell"><input type="checkbox" disabled data-review-role="human-evaluator"></td></tr>
<tr><td>The Input and Target remain aligned, with no cut, restart, freeze, duplicate frame or interpolation.</td><td class="human-cell"><input type="checkbox" data-human-check="alignment" data-review-role="owner"></td><td class="human-cell"><input type="checkbox" disabled data-review-role="human-evaluator"></td></tr>
</tbody></table></section>
</article>'''
        )

    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task_428 · Review preview · TV2V Workflow 3.6.1</title>
<style>
:root{{--bg:#071019;--panel:#0e2030;--panel2:#132b3e;--line:#2d526d;--text:#edf8ff;--muted:#a8bdcc;--cyan:#62dcff;--green:#56e0a4;--amber:#ffd06b}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at 12% 0,#174767 0,transparent 28%),var(--bg);color:var(--text);font:15px/1.55 Inter,ui-sans-serif,system-ui,sans-serif}}
main,.top{{width:min(1440px,94vw);margin:auto}}.top{{padding:42px 0 18px}}h1{{font-size:clamp(34px,5vw,66px);line-height:1.02;margin:.15em 0}}h2{{overflow-wrap:anywhere}}
.eyebrow{{font:800 11px ui-monospace,monospace;letter-spacing:.12em;color:var(--cyan)}}.lede{{font-size:18px;max-width:1050px;color:#d7e6ef}}
.notice{{padding:14px 16px;border:1px solid #84671e;background:#2b210c;border-radius:13px;color:#ffe5a6}}.metrics{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:18px 0}}
.metric,.identity{{border:1px solid var(--line);border-radius:14px;background:#091a28;padding:14px}}.metric b{{display:block;color:var(--cyan);font-size:25px}}.identity{{display:grid;grid-template-columns:180px 1fr;gap:6px 12px}}
code{{overflow-wrap:anywhere;color:#ccecff}}.muted,figcaption{{color:var(--muted)}}.sample{{margin:28px 0;padding:20px;border:1px solid var(--line);border-radius:19px;background:linear-gradient(145deg,var(--panel2),#081622)}}.sample-head{{display:flex;justify-content:space-between;gap:18px;align-items:flex-start}}.completion{{color:var(--amber);font:700 12px ui-monospace,monospace}}.completion.done{{color:var(--green)}}
.playbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px;margin:14px 0;background:#06131e;border-radius:11px}}button{{border:1px solid #477693;border-radius:9px;background:#123a54;color:var(--text);padding:9px 12px;font-weight:700;cursor:pointer}}button:disabled{{opacity:.35;cursor:not-allowed}}
.pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}figure{{min-width:0;margin:0;overflow:hidden;border:1px solid var(--line);border-radius:12px;background:#02070b}}figcaption{{padding:9px 11px}}video{{display:block;width:100%;height:auto;max-width:100%;max-height:min(560px,62vh);object-fit:contain;background:#000}}
.media-controls{{display:grid;grid-template-columns:auto minmax(120px,1fr) auto auto auto;gap:8px;align-items:center;padding:10px;background:#07131d;border-top:1px solid var(--line)}}.media-controls input[type=range]{{width:100%;accent-color:var(--cyan)}}.media-time{{min-width:86px;color:var(--muted);font:700 11px ui-monospace,monospace;text-align:center}}
.prompt{{margin:14px 0;padding:15px;border-left:4px solid var(--cyan);background:#071824;font-size:18px;white-space:pre-wrap;max-height:240px;overflow:auto}}.prompt span{{display:block;color:var(--cyan);font:800 11px ui-monospace,monospace;margin-bottom:5px}}.cues,.human-checklist,.decision,.role-panel,.machine-result,.coverage{{padding:14px 15px;background:#0a1a27;border-radius:10px;margin-top:12px}}.human-checklist h3,.decision h2,.role-panel h2,.machine-result h2,.coverage h2{{margin-top:0}}.sample-check-actions,.decision-controls,.role-controls{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0}}.sample-check-actions span,.decision-state{{color:var(--muted);font:700 12px ui-monospace,monospace}}input[type=checkbox]{{width:20px;height:20px;accent-color:var(--green);vertical-align:middle;margin-right:7px}}table{{width:100%;border-collapse:collapse}}th,td{{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{color:var(--muted);font-size:12px}}.human-cell{{width:150px;text-align:center}}.human-cell input{{margin:0}}.status{{font:800 11px ui-monospace,monospace;padding:3px 7px;border-radius:999px;color:var(--green);border:1px solid #278c68}}.json-panel{{margin-top:12px;border:1px solid var(--line);border-radius:10px;padding:10px}}.json-panel summary{{cursor:pointer;font-weight:700}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#03101a;padding:12px;border-radius:8px}}.decision{{position:sticky;bottom:12px;z-index:20;border:1px solid #4d7996;background:#071723ee;backdrop-filter:blur(12px)}}.decision h2{{display:inline-block;margin-right:12px}}li{{margin:8px 0}}p{{overflow-wrap:anywhere}}
@media(max-width:900px){{main,.top{{width:min(100% - 24px,1440px)}}.metrics,.pair{{grid-template-columns:1fr}}.identity{{grid-template-columns:1fr}}.sample-head{{display:block}}video{{max-height:min(72vh,720px)}}.media-controls{{grid-template-columns:auto minmax(90px,1fr) auto auto}}.media-time{{grid-column:2 / 3;grid-row:2}}}}
@media(max-width:520px){{.sample{{padding:12px}}.media-controls{{grid-template-columns:auto minmax(0,1fr) auto}}.media-time{{grid-column:1 / -1;grid-row:auto}}}}.decision-head{{display:flex;align-items:center;justify-content:space-between;gap:12px}}.decision.is-collapsed{{position:fixed;right:12px;bottom:12px;width:54px;height:54px;margin:0;padding:0;border-radius:50%;z-index:20}}.decision.is-collapsed .decision-body,.decision.is-collapsed h2{{display:none}}.decision.is-collapsed .decision-head{{width:100%;height:100%;display:block}}.decision.is-collapsed #decision-toggle{{width:100%;height:100%;padding:0;border:0;border-radius:50%;font-size:22px}}
</style></head>
<body data-mode="synchronized"><header class="top"><span class="eyebrow">OMNI-REASON · TV2V · WORKFLOW 3.6.1 · REVIEW PREVIEW</span>
<h1>Task_428<br>{TASK_NAME}</h1><p class="lede">Same-time background and static-scenery replacement. Input and Target show the same 81 moments; only the visible background and static scenery change.</p>
<div class="metrics"><div class="metric"><b>8</b>review samples</div><div class="metric"><b>81</b>frames per side</div><div class="metric"><b>15</b>FPS</div><div class="metric"><b>5.4 s</b>per side</div><div class="metric"><b>Pending</b>Final inventory</div></div>
<div class="identity"><b>Task</b><span>Task_428 · {TASK_NAME}</span><b>Stage</b><span>Review preview</span><b>Playback</b><span>Synchronized Input / Target</span><b>Media</b><span>Native 512×512 · 81 frames · 15 FPS</span><b>Final sample count</b><span>Not frozen; this page does not claim a Full release count</span></div></header>
<main><section class="role-panel"><h2>Reviewer role</h2><p>This unsealed preview stores only the Owner-side response locally. Human Evaluator review is not enabled until formal evidence exists.</p><div class="role-controls"><button type="button">Owner</button><button type="button" disabled>Human Evaluator</button><span class="status">OWNER PREVIEW</span></div></section>
<section class="machine-result"><h2>Machine result</h2><table><thead><tr><th>Check</th><th>Status</th><th>Summary</th></tr></thead><tbody><tr><td><code>media-contract</code></td><td><span class="status">PASS</span></td><td>All eight pairs decode as 512×512, 15 FPS and exactly 81 frames.</td></tr><tr><td><code>synchronized-preview</code></td><td><span class="status">PASS</span></td><td>Input and Target use the same 81-moment window with synchronized controls.</td></tr><tr><td><code>formal-evidence</code></td><td><span class="status">NOT SEALED</span></td><td>This page is an unsealed preview; no formal Gate B evidence or attestation is claimed.</td></tr></tbody></table></section>
<section class="coverage"><h2>Coverage</h2><p>8 representative review samples are shown. The complete Final inventory is not frozen, so this page does not claim a Full sample count.</p></section>{''.join(cards)}
<section class="decision" id="review-decision"><div class="decision-head"><h2>One decision</h2><button type="button" id="decision-toggle" aria-expanded="true" aria-controls="decision-body" title="Collapse decision panel">Collapse</button></div><div class="decision-body" id="decision-body">
<p>This local response export is for the unsealed preview only; it is not a formal attestation or Gate B evidence record.</p>
<p><span id="complete-count">0</span> / 8 samples fully played · <span id="check-count">0</span> / 24 required checks complete</p>
<div class="decision-controls"><button type="button" id="pass" disabled>PASS</button><button type="button" id="fail" disabled>FAIL</button><button type="button" id="export" disabled>Export review JSON</button><span class="decision-state" id="decision-state">Complete playback and checks before choosing PASS or FAIL.</span></div><details class="json-panel" open><summary>PASS / FAIL review JSON</summary><pre id="review-json">Select PASS or FAIL after completing all playback and checks.</pre></details></div></section></main>
<script>
const pairs=[];for(const card of document.querySelectorAll('[data-sample]')){{const a=card.querySelector('[data-role=input]'),b=card.querySelector('[data-role=target]');const status=card.querySelector('[data-play-status]'),done=card.querySelector('[data-completion]');let guard=false,seeking=false;const pause=()=>{{guard=true;a.pause();b.pause();guard=false}};const play=async()=>{{for(const p of pairs)if(p.a!==a)p.pause();if(a.ended||b.ended){{a.currentTime=0;b.currentTime=0}}guard=true;try{{await Promise.all([a.play(),b.play()])}}finally{{guard=false}}}};const replay=()=>{{pause();a.currentTime=0;b.currentTime=0;status.textContent='Input and Target reset to the start.';done.classList.remove('done');done.textContent='not fully played';play()}};pairs.push({{a,b,pause}});card.querySelector('[data-play]').onclick=play;card.querySelector('[data-replay]').onclick=replay;card.querySelector('[data-pause]').onclick=pause;for(const [v,other] of [[a,b],[b,a]]){{v.addEventListener('play',()=>{{if(!guard)play()}});v.addEventListener('pause',()=>{{if(!guard)pause()}});v.addEventListener('ended',()=>{{if(a.ended&&b.ended){{status.textContent='Input and Target completed.';done.classList.add('done');done.textContent='fully played'}}}});v.addEventListener('seeking',()=>{{if(seeking)return;seeking=true;if(Math.abs(other.currentTime-v.currentTime)>1/30)other.currentTime=v.currentTime;requestAnimationFrame(()=>{{seeking=false}})}})}}const align=()=>{{if(!a.paused&&!b.paused&&!a.seeking&&!b.seeking&&Math.abs(a.currentTime-b.currentTime)>1/15)b.currentTime=a.currentTime;requestAnimationFrame(align)}};requestAnimationFrame(align);for(const v of [a,b]){{v.parentElement.querySelector('[data-media-toggle]').onclick=()=>v.paused?play():pause();v.parentElement.querySelector('[data-media-mute]').onclick=()=>{{v.muted=!v.muted}};const range=v.parentElement.querySelector('[data-media-seek]');v.addEventListener('timeupdate',()=>{{if(v.duration)range.value=1000*v.currentTime/v.duration;v.parentElement.querySelector('[data-media-time]').textContent=`${{Math.floor(v.currentTime/60)}}:${{String(Math.floor(v.currentTime%60)).padStart(2,'0')}} / 0:05`}});range.oninput=()=>{{const t=v.duration*range.value/1000;a.currentTime=t;b.currentTime=t}};v.parentElement.querySelector('[data-media-expand]').onclick=()=>v.parentElement.requestFullscreen?.()}}}}
</script><script>
(() => {{
  const cards=[...document.querySelectorAll('[data-sample]')]; const pass=document.getElementById('pass'); const fail=document.getElementById('fail'); const exportButton=document.getElementById('export'); const state=document.getElementById('decision-state'); const jsonOutput=document.getElementById('review-json'); const decisionPanel=document.getElementById('review-decision'); const decisionToggle=document.getElementById('decision-toggle'); let decision=null;
  const setDecisionCollapsed=collapsed=>{{decisionPanel.classList.toggle('is-collapsed',Boolean(collapsed));decisionToggle.setAttribute('aria-expanded',String(!collapsed));decisionToggle.title=collapsed?'Open decision panel':'Collapse decision panel';decisionToggle.textContent=collapsed?'✎':'Collapse'}}; decisionToggle.onclick=()=>setDecisionCollapsed(!decisionPanel.classList.contains('is-collapsed'));
  const payload=(played,checks)=>({{schema:'task428-unsealed-review-response/1',task_id:'Task_428',task_name:'same_time_background_and_scenery_replacement',stage:'gate-b',formal_gate_b:false,decision,reviewed_sample_ids:cards.map(c=>c.dataset.sample),playback_complete:played===cards.length,required_checks_complete:checks===cards.length*3,exported_at_utc:null}});
  const refresh=()=>{{const played=cards.filter(c=>c.querySelector('[data-completion]').classList.contains('done')).length; const checks=cards.reduce((n,c)=>n+c.querySelectorAll('[data-human-check]:checked').length,0); document.getElementById('complete-count').textContent=played; document.getElementById('check-count').textContent=checks; cards.forEach(c=>{{const count=c.querySelectorAll('[data-human-check]:checked').length; const complete=c.querySelector('[data-completion]').classList.contains('done'); c.querySelector('[data-sample-check-state]').textContent=`${{count}} / 3 checks complete`; const button=c.querySelector('[data-complete-sample]'); button.disabled=!complete||count===3; button.textContent=count===3?'✓ Sample checks complete':'✓ Check all for this sample'}}); const ready=played===cards.length&&checks===cards.length*3; pass.disabled=!ready; fail.disabled=!ready; exportButton.disabled=!ready||!decision; if(!ready){{decision=null;state.textContent='Complete playback and checks before choosing PASS or FAIL.'}} jsonOutput.textContent=JSON.stringify(payload(played,checks),null,2)}};
  cards.forEach(card=>{{card.querySelector('[data-complete-sample]').onclick=()=>{{card.querySelectorAll('[data-human-check]').forEach(x=>x.checked=true);refresh()}};card.querySelectorAll('[data-human-check]').forEach(x=>x.addEventListener('change',refresh)); const completion=new MutationObserver(refresh); completion.observe(card.querySelector('[data-completion]'),{{attributes:true,childList:true,subtree:true}})}});
  pass.onclick=()=>{{decision='PASS';state.textContent='PASS selected. Export the preview review JSON.';exportButton.disabled=false;refresh()}}; fail.onclick=()=>{{decision='FAIL';state.textContent='FAIL selected. Export the preview review JSON.';exportButton.disabled=false;refresh()}};
  exportButton.onclick=()=>{{const played=cards.length;const checks=cards.length*3;const value={{...payload(played,checks),exported_at_utc:new Date().toISOString()}};const blob=new Blob([JSON.stringify(value,null,2)+'\\n'],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='Task_428_gate-b-preview-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}};refresh();
}})();
</script></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--media-base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = render(json.loads(args.manifest.read_text()), args.media_base)
    with args.output.open("x") as handle:
        handle.write(output)


if __name__ == "__main__":
    main()
