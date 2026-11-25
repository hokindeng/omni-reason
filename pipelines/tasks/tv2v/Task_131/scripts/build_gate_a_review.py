from __future__ import annotations

import argparse
import base64
import html
import json
import re
from collections import Counter
from pathlib import Path


def _sample_record(sample_dir: Path) -> dict:
    metadata = json.loads(
        (sample_dir / "metadata.json").read_text(encoding="utf-8")
    )
    optional = metadata["optional"]
    episode = optional["source_episode"]
    return {
        "sample_id": sample_dir.name,
        "episode_index": int(episode["episode_index"]),
        "family": episode["robotwin_task"],
        "source_instruction": optional["source_instruction"],
        "prompt": optional["prompt"],
        "prompt_policy": optional["prompt_policy"],
        "split": int(optional["action_landmarks"]["split_source_frame"]),
        "target_frames": int(metadata["media"]["target"]["num_frames"]),
        "fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def _sample_html(record: dict, media_url_prefix: str) -> str:
    sample_id = record["sample_id"]
    media_root = f"{media_url_prefix.rstrip('/')}/{sample_id}"
    input_src = record.get("input_src", f"{media_root}/input_video.mp4")
    target_src = record.get("target_src", f"{media_root}/target_video.mp4")
    stratum = "first-pilot regression" if record["episode_index"] % 550 == 275 else "unseen episode"
    policy_class = (
        "rewrite"
        if record["prompt_policy"].startswith("human_rewrite/")
        else "exact"
    )
    return f"""
    <article class="sample {policy_class}" data-sample="{_e(sample_id)}">
      <div class="sample-head">
        <div>
          <span class="badge">{_e(stratum)}</span>
          <span class="badge {policy_class}">{_e(record["prompt_policy"])}</span>
          <h3>episode {_e(record["episode_index"])}</h3>
          <code>{_e(sample_id)}</code>
        </div>
        <div class="numbers">split {_e(record["split"])} · target {_e(record["target_frames"])} frames</div>
      </div>
      <div class="pair">
        <section><b>INPUT · 30 frames</b><video controls playsinline preload="metadata" data-src="{_e(input_src)}"></video></section>
        <section><b>TARGET · complete future</b><video controls playsinline preload="metadata" data-src="{_e(target_src)}"></video></section>
      </div>
      <p class="prompt"><b>PROMPT</b>{_e(record["prompt"])}</p>
      <details><summary>Source instruction and identity</summary>
        <p>{_e(record["source_instruction"])}</p>
        <code>{_e(record["fingerprint"])}</code>
      </details>
      <fieldset data-question="input_context">
        <legend>1 · Does the complete Input clip establish useful robot/scene context?</legend>
        <label><input type="radio" name="{_e(sample_id)}-input" value="useful">Useful</label>
        <label><input type="radio" name="{_e(sample_id)}-input" value="not_useful">Not useful</label>
      </fieldset>
      <fieldset data-question="prompt_media">
        <legend>2 · Does Prompt accurately specify the manipulation visible in Target?</legend>
        <label><input type="radio" name="{_e(sample_id)}-prompt" value="matches">Matches</label>
        <label><input type="radio" name="{_e(sample_id)}-prompt" value="needs_rewrite">Needs rewrite</label>
        <label><input type="radio" name="{_e(sample_id)}-prompt" value="mismatch">Mismatch</label>
      </fieldset>
      <fieldset data-question="target_completion">
        <legend>3 · Does Target retain the decisive action and requested outcome?</legend>
        <label><input type="radio" name="{_e(sample_id)}-target" value="complete">Complete</label>
        <label><input type="radio" name="{_e(sample_id)}-target" value="incomplete">Incomplete/failed</label>
      </fieldset>
      <label class="note">Optional note<textarea rows="2" data-note></textarea></label>
    </article>"""


def build_page(
    records: list[dict],
    *,
    media_url_prefix: str,
    expected_head_sha: str,
    pr_number: int,
) -> str:
    families = Counter(record["family"] for record in records)
    if set(families.values()) != {2} or len(families) != 50:
        raise ValueError("Gate A review requires exactly two samples for each of 50 families")
    grouped = []
    for family in sorted(families):
        family_records = sorted(
            (record for record in records if record["family"] == family),
            key=lambda item: item["episode_index"],
        )
        grouped.append(
            f'<section class="family" data-family="{_e(family)}">'
            f"<h2>{_e(family)}</h2>"
            f"<p>One first-pilot regression episode and one unseen episode.</p>"
            + "".join(
                _sample_html(record, media_url_prefix)
                for record in family_records
            )
            + "</section>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Task 131 · v0.4 full-sequence Gate A · PR {pr_number}</title>
  <style>
    :root {{ color-scheme:dark; --bg:#071019; --panel:#102235; --line:#31516d; --text:#eef8ff; --muted:#a9bed0; --cyan:#64ddff; --green:#65e6af; --amber:#ffd274; }}
    * {{ box-sizing:border-box }} body {{ margin:0;background:radial-gradient(circle at 10% 0,#173d5b,transparent 30%),var(--bg);color:var(--text);font:15px/1.55 Inter,system-ui,sans-serif }}
    header,main,footer {{ width:min(1500px,94vw);margin:auto }} header {{ padding:44px 0 22px }} h1 {{ font-size:clamp(34px,5vw,64px);line-height:1.02;margin:.2em 0 }}
    .lede {{ max-width:1100px;font-size:18px;color:#d1deea }} .warning {{ padding:15px;border:1px solid #80641f;background:#2b210d;border-radius:14px;color:#ffe3a3 }}
    .metrics {{ display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:20px 0 }} .metric,.contract {{ padding:15px;border:1px solid var(--line);border-radius:14px;background:#0c1b2a }}
    .metric b {{ display:block;color:var(--cyan);font-size:27px }} .contract code {{ overflow-wrap:anywhere }} .toolbar {{ position:sticky;top:0;z-index:5;display:flex;gap:9px;align-items:center;flex-wrap:wrap;padding:12px;margin:18px 0;background:#07131eee;border:1px solid var(--line);border-radius:13px }}
    .toolbar strong {{ margin-right:auto }} button,select {{ border:1px solid #426986;background:#12314a;color:var(--text);border-radius:8px;padding:8px 11px }}
    .family {{ margin:35px 0 65px }} .family>h2 {{ font-size:34px;margin-bottom:0 }} .sample {{ margin:20px 0;padding:20px;border:1px solid var(--line);border-radius:19px;background:linear-gradient(145deg,#102538,#081623) }}
    .sample.rewrite {{ border-color:#9d7628 }} .sample-head {{ display:flex;justify-content:space-between;gap:15px }} .sample h3 {{ margin:9px 0 2px;font-size:24px }} .numbers {{ font-family:ui-monospace,monospace;color:var(--muted) }}
    .badge {{ display:inline-block;padding:4px 8px;border:1px solid #3c6685;border-radius:999px;color:var(--muted);font:700 11px ui-monospace,monospace }} .badge.rewrite {{ border-color:#9d7628;color:var(--amber) }} .badge.exact {{ color:var(--green) }}
    .pair {{ display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:15px }} .pair section {{ overflow:hidden;border:1px solid var(--line);border-radius:12px;background:#020609 }} .pair b {{ display:block;padding:8px 11px;color:var(--muted);font:800 11px ui-monospace,monospace }}
    video {{ width:100%;display:block;aspect-ratio:4/3;background:#000 }} .prompt {{ padding:14px;border-left:4px solid var(--cyan);background:#07141f;font-size:18px }} .prompt b {{ display:block;color:var(--cyan);font-size:11px }}
    fieldset {{ margin:12px 0;border:1px solid var(--line);border-radius:11px }} legend {{ color:#d8edfb;font-weight:700 }} label {{ margin-right:18px }} .note {{ display:block;color:var(--muted) }} textarea {{ width:100%;margin-top:5px;background:#030b12;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px }}
    .hidden {{ display:none }} footer {{ padding:10px 0 60px;color:var(--muted) }} @media(max-width:900px){{.metrics,.pair{{grid-template-columns:1fr}}.sample-head{{display:block}}}}
  </style>
</head>
<body>
  <header>
    <div class="badge exact">OMNI-REASON · TV2V · TASK 131 · GATE A</div>
    <h1>RoboTwin v0.4<br>full-sequence pilot</h1>
    <p class="lede">Two native 640×480/30fps episodes from every RoboTwin family. Review the complete one-second Input, the deterministic Prompt, and the complete contiguous Target future.</p>
    <p class="warning"><b>Review-only.</b> This page does not approve Validation, Final, or S3 publication. The first sample in each family is the previously reviewed midpoint; the second is unseen. Final-frame-only robot presence is not the criterion.</p>
    <div class="metrics"><div class="metric"><b>100</b>pilot units</div><div class="metric"><b>50×2</b>family coverage</div><div class="metric"><b>200</b>fully decoded videos</div><div class="metric"><b>640×480</b>native media</div><div class="metric"><b>30–1080</b>allowed Target frames</div></div>
    <div class="contract"><b>PR #{pr_number} exact head</b><br><code>{_e(expected_head_sha)}</code><p>41 families use normalized source instructions; 9 use deterministic reviewed rewrites. Input and Target are adjacent source windows. Target always reaches episode end.</p></div>
  </header>
  <main>
    <div class="toolbar"><strong><span id="reviewed">0</span> / {len(records)} fully labeled</strong><select id="filter"><option value="all">All samples</option><option value="rewrite">Prompt rewrites</option><option value="pending">Pending labels</option></select><button id="export" type="button">Export decisions JSON</button><button id="clear" type="button">Clear local labels</button></div>
    {''.join(grouped)}
  </main>
  <footer>Task 131 · pipeline 0.4.0 · exact-head Gate A evidence</footer>
  <script>
    const schema = "task131-v04-gate-a-decisions/1";
    const head = "{_e(expected_head_sha)}";
    const key = `task131-v04-${{head}}`;
    const samples = [...document.querySelectorAll("[data-sample]")];
    const mediaObserver = new IntersectionObserver(entries => {{
      entries.forEach(entry => {{
        if (!entry.isIntersecting) return;
        entry.target.querySelectorAll("video[data-src]").forEach(video => {{
          video.src = video.dataset.src;
          video.removeAttribute("data-src");
        }});
        mediaObserver.unobserve(entry.target);
      }});
    }}, {{rootMargin:"800px 0px"}});
    samples.forEach(card => mediaObserver.observe(card));
    let state = JSON.parse(localStorage.getItem(key) || "{{}}");
    function values(card) {{
      const out = {{}};
      card.querySelectorAll("fieldset").forEach(fs => {{
        out[fs.dataset.question] = fs.querySelector("input:checked")?.value || "";
      }});
      out.note = card.querySelector("[data-note]").value;
      return out;
    }}
    function complete(v) {{ return v.input_context && v.prompt_media && v.target_completion }}
    function save() {{
      samples.forEach(card => state[card.dataset.sample] = values(card));
      localStorage.setItem(key, JSON.stringify(state));
      document.getElementById("reviewed").textContent = Object.values(state).filter(complete).length;
      applyFilter();
    }}
    function hydrate() {{
      samples.forEach(card => {{
        const v = state[card.dataset.sample] || {{}};
        for (const [q,value] of Object.entries(v)) {{
          if (q === "note") card.querySelector("[data-note]").value = value || "";
          else if (value) card.querySelector(`fieldset[data-question="${{q}}"] input[value="${{value}}"]`)?.click();
        }}
      }});
      save();
    }}
    function applyFilter() {{
      const mode = document.getElementById("filter").value;
      samples.forEach(card => {{
        const pending = !complete(state[card.dataset.sample] || {{}});
        card.classList.toggle("hidden", (mode === "rewrite" && !card.classList.contains("rewrite")) || (mode === "pending" && !pending));
      }});
    }}
    samples.forEach(card => card.addEventListener("input", save));
    document.getElementById("filter").addEventListener("change", applyFilter);
    document.getElementById("clear").addEventListener("click", () => {{ if (confirm("Clear all local labels for this exact head?")) {{ state={{}}; localStorage.removeItem(key); location.reload(); }} }});
    document.getElementById("export").addEventListener("click", () => {{
      save();
      const blob = new Blob([JSON.stringify({{schema_version:schema, pr:{pr_number}, exact_head_sha:head, exported_at:new Date().toISOString(), decisions:state}}, null, 2)], {{type:"application/json"}});
      const a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download=`task131-v04-gate-a-${{head.slice(0,7)}}-decisions.json`; a.click(); URL.revokeObjectURL(a.href);
    }});
    hydrate();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--media-url-prefix")
    parser.add_argument("--embed-media", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-head-sha", required=True)
    parser.add_argument("--pr-number", type=int, default=204)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_head_sha):
        parser.error("--expected-head-sha must be 40 lowercase hex characters")
    if bool(args.media_url_prefix) == bool(args.embed_media):
        parser.error("choose exactly one of --media-url-prefix or --embed-media")
    records = [
        _sample_record(path)
        for path in sorted(args.sample_root.iterdir())
        if path.is_dir() and path.name.startswith("Task_131_")
    ]
    if args.embed_media:
        for record in records:
            sample_dir = args.sample_root / record["sample_id"]
            for role in ("input", "target"):
                encoded = base64.b64encode(
                    (sample_dir / f"{role}_video.mp4").read_bytes()
                ).decode("ascii")
                record[f"{role}_src"] = f"data:video/mp4;base64,{encoded}"
    page = build_page(
        records,
        media_url_prefix=args.media_url_prefix or "",
        expected_head_sha=args.expected_head_sha,
        pr_number=args.pr_number,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(
        json.dumps(
            {
                "sample_count": len(records),
                "family_count": len({record["family"] for record in records}),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
