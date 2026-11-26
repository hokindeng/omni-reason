"""Render video entries from the shared showcase manifest."""
import json
import os
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
MEDIA=ROOT/'assets/showcase'

def load():
    return json.loads((MEDIA/'manifest.json').read_text())

def relative(path, parent):
    return Path(os.path.relpath(path,parent)).as_posix()


def credits(manifest, zh=False):
    """Resolve selected media against the single maintained source catalog."""
    catalog=json.loads((ROOT/'data/sources.json').read_text())['sources']
    lang='zh' if zh else 'en'
    source_page='sources.md' if zh else '../data/sources.md'
    choose=lambda en,cn: cn if zh else en
    out=[choose('# Media credits','# 展示素材来源与署名'), '',
         choose('**“Identify the material behind each example and retain its source conditions when reusing it.”**',
                '**“查清每个示例用了谁的素材；再次使用时保留对应署名和条件。”**'), '',
         choose('Credit belongs to the authors and contributors of the linked source projects. Our presentation and model transformations do not relicense their input media. This directory is attribution, not a blanket download or redistribution grant.',
                '素材归属于所链接来源项目的作者与贡献者。我们添加的展示排版和模型处理不会重新许可输入媒体。本页用于署名与溯源，不是统一的下载或再分发授权。'), '',
         choose('## Selected examples','## 逐项视频来源'), '',
         choose('| Example | Source credit | Recorded source terms |','| 展示案例 | 原始来源署名 | 记录的来源条款 |'),
         '| --- | --- | --- |']
    note=choose('Rows name each clip by its MP4 file in [`showcase/`](showcase/). Pages show the same clip as `-light`/`-dark` WebP or WebM animations, with `-poster.png` stills.',
                '表中以 [`showcase/`](showcase/) 中的 MP4 文件命名各片段；页面以 `-light`/`-dark` 的 WebP 或 WebM 动画及 `-poster.png` 静帧呈现同一片段。')
    examples=manifest['examples']+manifest['reel'].get('selections',[])
    for row in examples:
        sid=row['source_id'];src=catalog[sid]
        source=f"[{src['name']}]({src['source_url']})" if src['source_url'] else choose('Omni-Reason contributors','Omni-Reason 贡献者')
        terms='; '.join(src['recorded_terms'])
        if row.get('origin_task_key',row['task_key'])=='tv2v:Task_405':
            source='[Blender Foundation / Big Buck Bunny](https://peach.blender.org/about/)'
            terms='CC BY 3.0 (selected film)'
        elif src['scope_limited_or_mixed']:
            terms+=choose('; additional source-specific conditions','；另有来源范围条件')
        out.append(f"| {row['title'][lang]} (`{row['output']['file']}`) | {source} | [{terms}]({source_page}#{sid.lower()}) |")
    out+=['',note,'',choose('## Conditions that travel with the media','## 使用这些素材时保留的条件'), '',
        choose('- DROID: credit Alexander Khazatsky et al. and the DROID contributors. SANPO-Synthetic: credit the SANPO contributors, Google Research and Parallel Domain. Their selected dataset media use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): keep attribution, a license link and a description of changes.',
               '- DROID：署名 Alexander Khazatsky 等作者与 DROID 贡献者。SANPO-Synthetic：署名 SANPO 贡献者、Google Research 和 Parallel Domain。所选数据媒体采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)；保留署名、许可链接并说明改动。'),
        choose('- Big Buck Bunny: (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org. The selected film excerpt uses [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/); see the [film source](https://peach.blender.org/about/). Changes include simulated rain, grayscale conversion, first-frame reference extraction and model processing. This film-specific license does not cover every source in the broader Blender collection.',
               '- Big Buck Bunny：(c) copyright 2008, Blender Foundation / www.bigbuckbunny.org。所选影片片段采用 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，依据为[影片官方页面](https://peach.blender.org/about/)。加工包括模拟雨线、灰度转换、首帧参考提取和模型处理。该影片许可不能推广为整个 Blender 来源集合的统一许可。'),
        choose('- Circuit, laser and paper-folding scenes are procedurally generated project material. Their sample identities are recorded below.',
               '- 电路、激光与折纸场景为项目程序生成的原创素材；下方记录具体样本身份。'), '',
        choose('## Derived images, inputs and composites','## 派生图片、运行输入与合成展示'), '',
        choose('- The dataset frame strips use `tv2v:Task_264` (DROID) and `rv2v:Task_251`. Their targets are supervision, not generated model answers. The cross-view reference is the task-declared first frame from the target camera.',
               '- 数据帧条使用 `tv2v:Task_264`（DROID）和 `rv2v:Task_251`。目标是监督数据，不是模型输出；跨视角任务的参考是任务声明的目标相机首帧。'),
        choose('- The robot tutorial input is `examples/robot/input.mp4`. The custom film tutorial uses `examples/colorization-bbb/input.mp4` and `reference.png`: grayscale footage and its RGB first frame. It is a separate demonstration, not an official Benchmark sample or score.',
               '- 机器人入门输入为 `examples/robot/input.mp4`。自定义影片示例使用 `examples/colorization-bbb/input.mp4` 和 `reference.png`，分别为灰度视频和彩色首帧。这是独立演示，不是正式 Benchmark 样本或分数。'),
        choose('- The overview combines DROID and Big Buck Bunny frames with project-authored layout. The tour has its own selected cases in the shared manifest; tutorial inputs remain unchanged. All constituent source conditions remain.',
               '- Overview 将 DROID 和 Big Buck Bunny 原始帧用于项目原创排版。导览精选案例也记录在同一素材清单中；教程的输入保持不变。各片段分别保留来源条件。'),
        choose('- Logos, navigation graphics and numerical result charts are project-authored. Task 654 bundles unmodified Roboto Mono, copyright 2015 The Roboto Mono Project Authors, under its [SIL OFL 1.1](https://github.com/hokindeng/omni-reason/blob/main/pipelines/tasks/tv2v/Task_654/assets/OFL.txt).',
               '- Logo、导航图和数值结果图为项目原创。Task 654 随包提供未修改的 Roboto Mono 字体，版权归 2015 The Roboto Mono Project Authors，采用其 [SIL OFL 1.1](https://openfontlicense.org/open-font-license-official-text/)。'), '',
        choose('Presentation changes include frame extraction, resizing, padding, labels and comparison layouts. Runtime examples use the documented temporal resampling and center crop; generated answers are labeled separately from dataset targets. The tour emphasizes the recorded answer while keeping its input visible. These edits do not imply source-author endorsement.',
               '展示加工包含抽帧、缩放、留边、标签与对比排版。运行示例使用文档说明的时间重采样与居中裁剪；模型输出与数据目标分开标注。导览放大已有答案，同时保留对应输入。这些处理不代表原作者背书。'), '',
        choose('## Exact selected inputs','## 具体原片与样本'), '']
    by_task={}
    for row in examples:
        samples=by_task.setdefault(row['task_key'],{})
        samples.setdefault(row['source_sample_id'],row['upstream_sample'])
    for task,samples in by_task.items():
        out += [f"### {task}",'']
        for sample,upstream in samples.items():out += [f"`{sample}`", '',upstream,'']
    out += [choose('File hashes and transformations are recorded in the [showcase manifest](showcase/manifest.json), [frame-strip provenance](examples/sources.json) and [CUDA example provenance](examples/cuda-sources.json).',
                   '视频、源文件校验值与展示变换维护在唯一素材清单中。本页与英文署名页由同一组样本身份和来源目录生成。'), '']
    return '\n'.join(out)

def credit_link(page, zh=False, review=None):
    target=review/'resources/media.md' if zh and review else ROOT/'assets/CREDITS.md'
    return '['+('素材来源与署名' if zh else 'Media credits')+']('+relative(target,page.parent)+')\n'

def picture(light, dark, label, width='100%', posters=None):
    sources=''
    if posters:
        sources+=f'<source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="{posters[1]}">'
        sources+=f'<source media="(prefers-reduced-motion: reduce)" srcset="{posters[0]}">'
    return f'<picture>{sources}<source media="(prefers-color-scheme: dark)" srcset="{dark}"><img src="{light}" alt="{label}" width="{width}"></picture>'

def animated_media(output, page, label, zh=False, review=None, identity=None):
    display=output['display']
    files=lambda key:tuple(relative(MEDIA/display[t][key]['file'],page.parent) for t in ['light','dark'])
    image=picture(*files('animation'),label,posters=files('poster'))
    if zh and review:
        target=relative(review/'media.html',page.parent)+'#'+identity
    else:
        # Dataset targets play from Platform, which hosts Data and Bench; model media from the HF model repository.
        base='https://platform.omni-reason.com/brand/' if identity and identity.startswith('data-') else 'https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/'
        target=base+output["file"]
    return f'<a href="{target}">{image}</a>\n'

def hf_video(output, base):
    out=[]
    for theme,cls in [('light','dark:hidden'),('dark','hidden dark:block')]:
        d=output['display'][theme]
        out.append(f'<div class="{cls}"><video controls playsinline autoplay muted loop preload="metadata" poster="{base}{d["poster"]["file"]}"><source src="{base}{d["alpha"]["file"]}" type="video/webm"><source src="{base}{d["video"]["file"]}" type="video/mp4"></video></div>')
    return '\n'.join(out)+'\n'

def clip(row, page, zh=False, review=None, captioned=True):
    output=row['output'];title=row['title']['zh' if zh else 'en']
    caption=row['caption']['zh' if zh else 'en']
    if row.get('display'):
        intro=f'**{title}** — {caption}\n\n' if captioned else ''
        return intro+animated_media(dict(output,display=row['display']),page,title,zh,review,row['id'])
    if zh and review:
        url=relative(review/'media.html',page.parent)+'#'+row['id']
        return f'**[{title} · 播放视频]({url})** — {caption}\n'
    url=output.get('github_url')
    if url:
        return f'**{title}** — {caption}\n\n{url}\n'
    url=relative(MEDIA/output['file'],page.parent)
    return f'**[{title} · Play video]({url})** — {caption}\n'

def homepage(page,manifest,zh=False,review=None):
    seconds=round(manifest['reel']['duration'])
    overview=ROOT/manifest['overview']['zh' if zh else 'en']
    label='模型接口与两类数据范式' if zh else 'Model interface and the two data paradigms'
    dark=ROOT/manifest['overview']['zh_dark' if zh else 'en_dark']
    body='<p align="center">'+picture(relative(overview,page.parent),relative(dark,page.parent),label,'760')+'</p>\n\n'
    if manifest['reel'].get('display'):
        return body+animated_media(manifest['reel'],page,label,zh,review,'model-tour')
    if zh:
        reel=relative(review/'media.html',page.parent)+'#model-tour'
        return body+f'[输入、指令与视频答案 · {seconds} 秒]({reel})\n'
    output=manifest['reel'];url=output.get('github_url')
    return body+f'[Watch inputs become video answers · {seconds} seconds]({url or relative(MEDIA/output["file"],page.parent)})\n'

def review_html(manifest):
    count=len(manifest['reel']['chapters'])
    selected='、'.join(row['title']['zh'] for row in manifest['reel'].get('selections',[]))
    items=[{'id':'model-tour','title':str(round(manifest['reel']['duration']))+' 秒任务导览','category':'能力总览',
            'caption':f'{count} 段精选案例：{selected}。观察输入完整播放后才展示未来预测；全部答案保持原速。',
            'file':manifest['reel']['file'],'instruction':'','identity':'精选任务案例 / 输入与已有答案',
            'width':manifest['reel']['width'],'height':manifest['reel']['height'],'display':manifest['reel']['display']},
           *[{'id':r['id'],'title':r['title']['zh'],'category':r['category']['zh'],
              'caption':r['caption']['zh'],'file':r['output']['file'],
              'instruction':r['instruction'],'identity':r['task_key']+' / '+r['source_sample_id'],
              'kind':r['kind'],'width':r['output']['width'],'height':r['output']['height'],'display':r['display']} for r in manifest['examples']]]
    data=json.dumps(items,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Omni-Reason · 视频审阅</title>
<style>
:root{color-scheme:light;--bg:#fff;--fg:#161b22;--muted:#4c5665;--line:#d0d7de;--accent:#3355aa}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#0d1117;--fg:#f0f3f6;--muted:#bdc6d1;--line:#596575;--accent:#acb7ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
main{max-width:1160px;margin:auto;padding:40px 28px 80px}a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
nav{display:flex;gap:24px;font-size:14px;margin-bottom:44px;color:var(--muted)}.eyebrow{color:var(--accent);letter-spacing:.15em;font-size:13px;font-weight:700}
h1{font-size:clamp(30px,5vw,54px);line-height:1.2;letter-spacing:-.04em;margin:10px 0 18px}.intro{max-width:760px;color:var(--muted);font-size:18px}
.player{margin-top:32px;border:1px solid var(--line);border-radius:12px;overflow:hidden}
video{width:100%;display:block;aspect-ratio:1440/640;background:transparent}.caption{padding:22px 28px;border-top:1px solid var(--line)}h2{margin:0 0 8px;font-size:23px}.caption p{margin:0;color:var(--muted)}
.choices{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:20px 0 36px}button{cursor:pointer;text-align:left;padding:14px 18px;border-radius:10px;border:1px solid var(--line);background:transparent;color:var(--fg);font:inherit}
button span{display:block;color:var(--muted);font-size:12px}button:hover{border-color:#6574b5}button[aria-pressed="true"]{background:var(--fg);color:var(--bg);border-color:var(--fg)}button[aria-pressed="true"] span{color:inherit}
.section{font-size:14px;color:var(--muted);border-top:1px solid var(--line);padding-top:20px}details{margin:18px 0;color:var(--muted)}pre{white-space:pre-wrap;word-break:break-word;font:14px/1.7 ui-monospace,monospace;background:var(--bg);border:1px solid var(--line);padding:18px;border-radius:8px}summary{cursor:pointer}.fine{font-size:13px;color:var(--muted)}
@media(max-width:720px){main{padding:24px 16px 50px}.choices{grid-template-columns:repeat(2,1fr)}.caption{padding:16px}nav{gap:15px;margin-bottom:28px}}
</style>
<main>
<nav><a href="README.md">中文首页</a><a href="model/README.md">运行模型</a><a href="data/README.md">数据说明</a><a href="experiments/README.md">论文成果</a></nav>
<div class="eyebrow">OMNI-REASON / VIDEO EXAMPLES</div>
<h1>看视频，理解模型做了什么。</h1>
<p class="intro">同一个模型，跟随不同指令处理视觉任务。先看 __TOUR_COUNT__ 个任务的短导览，再选择单项案例；输入和答案直接对比，不需要先读论文。</p>
<div class="player"><video id="player" controls playsinline autoplay muted loop preload="metadata"></video><div class="caption"><h2 id="title"></h2><p id="caption"></p></div></div>
<div class="choices" id="choices"></div>
<div class="section">数据范式与当前运行示例</div><div class="choices" id="other"></div>
<p class="fine" id="identity"></p>
<details><summary>查看完整原始指令</summary><pre id="instruction"></pre></details>
<p class="fine">数据目标、论文已有输出和当前 CUDA 运行示例分别标明。动作预测与折纸续写先完整播放观察片段，再展示模型延续；此时小窗保留输入末帧。二者不是同一时刻。视频仅添加标签、等比例缩放与留边，未修补模型内容。</p>
<p class="fine">这是由唯一素材清单生成的中文审阅页。正文反馈仍写回<a href="README.md">中文首页</a>或相应模块；完整能力评测见<a href="experiments/results/tables.md">结果表</a>。</p>
</main>
<script>
const items='''+data+''';
const player=document.getElementById('player');
function select(id){const item=items.find(x=>x.id===id)||items[0];const theme=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';const media=item.display[theme];player.pause();player.src='../source/assets/showcase/'+media.alpha.file;player.poster='../source/assets/showcase/'+media.poster.file;
player.style.aspectRatio=item.width+'/'+item.height;
document.getElementById('title').textContent=item.title;document.getElementById('caption').textContent=item.caption;
document.getElementById('identity').textContent=item.identity;document.getElementById('instruction').textContent=item.instruction||'导览由 __TOUR_COUNT__ 个完整原速片段依次组成。具体样本和完整指令见素材清单；单项教程使用其各自固定输入。';
document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===item.id?'true':'false'));}
items.forEach(item=>{const b=document.createElement('button');b.dataset.id=item.id;const tag=document.createElement('span');tag.textContent=item.category;b.append(tag,document.createTextNode(item.title));b.onclick=()=>{history.replaceState(null,'','#'+item.id);select(item.id);player.scrollIntoView({behavior:'smooth',block:'start'});player.play().catch(()=>{});};(item.kind==='data'||item.kind==='runtime-model'?document.getElementById('other'):document.getElementById('choices')).append(b)});
window.addEventListener('hashchange',()=>select(location.hash.slice(1)));matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>select(location.hash.slice(1)));select(location.hash.slice(1));
</script></html>
'''
    return page.replace('__TOUR_COUNT__',str(count))

def generated(review_root=None):
    manifest=load();rows={r['id']:r for r in manifest['examples']};outputs={}
    review=Path(review_root) if review_root else None
    names=['README.md','model/README.md','data/README.md','benchmark/README.md','experiments/README.md']
    pages=[ROOT/name for name in names]
    if review:pages += [review/name for name in names]
    for page in pages:
        zh=bool(review and page.is_relative_to(review));text=page.read_text()
        def replacement(match):
            name=match[1]
            if name=='homepage':body=homepage(page,manifest,zh,review)
            elif name=='paper':body='\n'.join(clip(rows[n],page,zh,review) for n in ['circuit-reasoning','rain-removal'])
            elif name=='hf-model':body=homepage(page,manifest,True,review)
            elif name=='hf-data':body='\n'.join(clip(rows[n],page,zh,review) for n in ['data-robot-highlighting','data-cross-view'])
            elif name=='hf-bench':body=clip(rows['data-robot-highlighting'],page,zh,review)
            else:body=clip(rows[name],page,zh,review,captioned=False)
            body+='\n'+credit_link(page,zh,review)
            return f'<!-- media:{name}:start -->\n{body}\n<!-- media:{name}:end -->'
        outputs[page]=re.sub(r'<!-- media:([\w-]+):start -->.*?<!-- media:\1:end -->',replacement,text,flags=re.S)
    outputs[ROOT/'assets/CREDITS.md']=credits(manifest)
    if review:
        outputs[review/'media.html']=review_html(manifest)
        outputs[review/'resources/media.md']=credits(manifest,True)
    card=ROOT/'tools/release/huggingface/omni-reason-1/README.md'
    url='https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/'
    base='https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/'
    body=''
    for name,cls in [('overview.svg','dark:hidden'),('overview-dark.svg','hidden dark:block')]:
        body+=f'<div class="{cls}"><p align="center"><img src="{base}{name}" alt="Model interface and the two data paradigms" width="760"></p></div>\n'
    body+='\n'+hf_video(manifest['reel'],url)
    body+='\n[Media credits](https://huggingface.co/Omni-Reason/Omni-Reason-1/blob/main/media/CREDITS.md)\n'
    outputs[card]=re.sub(r'<!-- media:hf-model:start -->.*?<!-- media:hf-model:end -->',
        '<!-- media:hf-model:start -->\n'+body+'\n<!-- media:hf-model:end -->',card.read_text(),flags=re.S)
    guide=['# Video examples\n','**“Watch synchronized inputs and answers to understand a task before running or evaluating it.”**\n\nReal clips make the input, instruction and answer visible. Full source media remain in the versioned S3 release.\n',
           f'[Watch the model tour]({manifest["reel"]["file"]}) for {len(manifest["reel"]["chapters"])} selected tasks, then explore the individual examples. The tour selects for clear task effects and visual variety; the tutorial cases retain their fixed downloadable inputs. [Media credits](../CREDITS.md) identify selected sources and their conditions.\n']
    for kind,title in [('paper-model','Recorded model answers'),('runtime-model','Run the published examples'),('data','Understand data targets')]:
        guide+=['## '+title+'\n','| Example | Task | Video |\n| --- | --- | --- |']
        for row in manifest['examples']:
            if row['kind']!=kind:continue
            guide.append(f'| {row["title"]["en"]} | `{row["task_key"]}` | [Play]({row["output"]["file"]}) |')
        guide.append('')
    guide+=['## Read the evidence\n','The [shared manifest](manifest.json) records full original instructions, sample identities, source hashes, roles and presentation transforms. Recorded paper clips are selected examples, not a new quality measurement. Current-runtime clips are separate from paper results; data targets are supervision, not generated answers.\n',
            'Input appears first, the instruction types quickly, then the complete recorded answer plays at its original speed. The homepage tour gives the answer more space. These short editorial introductions do not represent inference latency. Full instructions and technical settings remain in the manifest; reference images stay static.\n',
            'Transparent images and animations follow the page theme. The homepage tour and module examples loop. GitHub reduced-motion preferences receive a still image; select an animation to open its video. HF embeds muted looping videos with playback controls and an MP4 source fallback. MP4 downloads have a fixed canvas.\n',
            'Paper and data comparisons preserve aspect ratio. The short runtime examples match the documented first-window resampling and crop. Action prediction and paper unfolding play the complete observed input first, then reveal the continuation while holding the input end frame. No model content is repaired.\n',
            'See the [complete results](../../experiments/results/tables.md) and [recorded-output guide](../../experiments/inference/README.md) for coverage and original downloads.\n']
    outputs[MEDIA/'README.md']='\n'.join(guide)
    return outputs

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review-root',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
    changed=[]
    for path,text in generated(a.review_root).items():
        if not path.exists() or path.read_text()!=text:
            changed.append(str(path))
            if not a.check:path.write_text(text)
    print(json.dumps({'status':'FAIL' if a.check and changed else 'PASS','changed':changed}))
    if a.check and changed:p.exit(1)
