"""Generate catalogs, result summaries and citation views from maintained sources."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import textwrap

ROOT = Path(__file__).resolve().parents[2]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def citation_fields():
    text = (ROOT / 'tools/release/citation.cff').read_text()
    title = json.loads(re.search(r'^title: (.+)$', text, re.M)[1])
    authors = re.findall(r'^  - name: "([^"]+)"$', text, re.M)
    if not authors or len(authors) != text.count('  - '):
        raise ValueError('Unsupported author layout in tools/release/citation.cff')
    return title, authors


def bibtex():
    title, authors = citation_fields()
    return ('@misc{omni_reason_2026,\n' +
            textwrap.fill('title={' + title + '},', width=88, initial_indent='  ', subsequent_indent='    ', break_long_words=False, break_on_hyphens=False) + '\n' +
            textwrap.fill('author={' + ' and '.join('{' + a + '}' for a in authors) + '},', width=88, initial_indent='  ', subsequent_indent='    ', break_long_words=False, break_on_hyphens=False) + '\n  year={2026}\n}')


def citation(language='en'):
    title, authors = citation_fields()
    zh = language == 'zh'
    heading = '# ' + ('论文与引用' if zh else 'Paper and citation')
    intro = ('论文汇集统一视频接口、数据、Benchmark 和模型的研究。'
             '查看[实验成果](../experiments/README.md)，获取结果、视频和复算入口。'
             if zh else 'The paper studies a shared video interface, dataset, benchmark and model. '
             'Explore the [paper results](../experiments/README.md) for comparisons, videos and numerical reproduction.')
    bib = bibtex()
    return heading + '\n\n**' + title + '**\n\n' + ', '.join(authors) + '.\n\n' + intro + '\n\n## Citation\n\n```bibtex\n' + bib + '\n```\n'


def task_guides(tasks, review_root=None):
    """Render classifications and task Core from their shared metadata."""
    raw = (ROOT / 'benchmark/judge/task-cores.json').read_bytes()
    cores = json.loads(raw)['tasks']
    translations = json.loads((ROOT / 'benchmark/judge/task-cores.en.json').read_text())
    if translations['source_sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError('Task Core translations need review against the current source')
    semantics = {r['task_key']: r for r in map(json.loads, (ROOT / 'data/tasks.jsonl').read_text().splitlines())}
    registry = json.loads((ROOT / 'pipelines/tasks/registry.json').read_text())['rows']
    pack = json.loads((ROOT / 'benchmark/judge/plugins/core/src/videoeval_core/packs/task-cores.json').read_text())
    if not (len(registry) == len(cores) == 340 and
            set(cores) == set(semantics) == set(translations['tasks']) == set(pack['tasks']) == {r['task_key'] for r in registry}):
        raise ValueError('Task guides, translations and judging pack must cover the same 340 tasks')
    outputs = {}
    source_catalog = module('task_sources', 'data/sources.py')
    source_catalog.load()
    for row in registry:
        key = row['task_key']; fact = semantics[key]
        if cores[key] != fact['task_description']['task_core_zh'] or cores[key] != pack['tasks'][key]['rubric']['task_core_zh']:
            raise ValueError(f'Task Core differs across maintained sources: {key}')
        paths = [(ROOT / row['directory'] / 'README.md', False)]
        if review_root:
            translated = Path(review_root) / row['directory'] / 'README.md'
            if translated.exists():
                paths.append((translated, True))
        for path, zh in paths:
            before = path.read_text(); c = fact['capability']; d = fact['domain']
            labels = d['observed_labels_zh'] if zh else [tasks.DOMAINS[code] for code in d['observed_codes']]
            domains = '; '.join(f'{label} (`{code}`)' for code, label in zip(d['observed_codes'], labels))
            classification = (f"| {'能力' if zh else 'Capability'} | {c['family_zh' if zh else 'family_en']} (`{c['family_id']}`) |\n"
                              f"| {'子能力' if zh else 'Sub-capability'} | {c['leaf_zh' if zh else 'leaf_en']} (`{c['leaf_id']}`) |\n"
                              f"| {'已观察场景领域' if zh else 'Observed scene domains'} | {domains} |\n"
                              f"| {'来源条款' if zh else 'Source terms'} | "
                              f"[{'查看来源与许可' if zh else 'Sources and licenses'}](../../../../{'resources' if zh else 'data'}/sources.md#{source_catalog.anchor(key)}) |")
            # Replace the classification rows in place without touching hand-written task guidance.
            after, count = re.subn(r'^\| (?:Capability|能力) \|[^\n]*\n(?:\| (?:Sub-capability|Observed scene domains|Source terms|子能力|已观察场景领域|来源条款) \|[^\n]*\n)*',
                                  lambda m: classification + '\n', before, flags=re.M)
            if count != 1:
                raise ValueError(f'Expected one classification row: {path}')
            core = cores[key] if zh else translations['tasks'][key]
            if not core.strip():
                raise ValueError(f'Empty Task Core translation: {key}')
            core = core.replace('\n', ' ')
            intro = ('**任务 Core：** ' if zh else '**Task Core:** ') + core
            detail = ('Judge 根据该 Core，结合样本指令与输入，判断生成视频是否完成任务。'
                      '[判定规则](../../../../benchmark/judge.md)。' if zh else
                      'The Judge assesses this Core against the sample instruction and inputs. '
                      '[Judging standard](../../../../benchmark/judge/README.md).')
            block = '<!-- task-core:start -->\n## GPT-as-Judge\n\n' + intro + '\n\n' + detail + '\n<!-- task-core:end -->'
            if '<!-- task-core:start -->' in after:
                after, count = re.subn(r'(?s)<!-- task-core:start -->.*?<!-- task-core:end -->', lambda m: block, after)
            else:
                anchor = '## 实际处理步骤' if zh else '## How the pipeline works'
                count = after.count(anchor)
                after = after.replace(anchor, block + '\n\n' + anchor)
            if count != 1:
                raise ValueError(f'Expected one Task Core insertion point: {path}')
            outputs[path] = after
    return outputs


def generated(review_root=None):
    tasks = module('task_catalog', 'data/catalog.py')
    sources = module('source_catalog', 'data/sources.py')
    inference = module('inference_catalog', 'experiments/inference/catalog.py')
    report = module('paper_report', 'experiments/results/report.py')
    numbers = json.loads((ROOT / 'experiments/results/recomputed.json').read_text())
    outputs = {
        ROOT / 'data/tasks.md': tasks.render(),
        ROOT / 'data/sources.md': sources.render(),
        ROOT / 'experiments/inference/catalog.md': inference.render(),
        ROOT / 'experiments/results/tables.md': report.render(numbers),
        ROOT / 'experiments/results/summary.json': json.dumps(report.summary(numbers), indent=2, ensure_ascii=False) + '\n',
        ROOT / 'docs/paper.md': citation(),
    }
    outputs.update(task_guides(tasks, review_root))
    views = [(ROOT / 'README.md', 'en'),
             (ROOT / 'tools/release/huggingface/omni-reason-1/README.md', 'en')]
    if review_root:
        review = Path(review_root)
        outputs.update({
            review / 'data/tasks.md': tasks.render('zh'),
            review / 'resources/sources.md': sources.render('zh').replace('(README.md)', '(../data/README.md)').replace('(../resources/access.md)', '(access.md)'),
            review / 'experiments/inference/catalog.md': inference.render('zh'),
            review / 'experiments/results/tables.md': report.render(numbers, 'zh'),
            review / 'resources/citation.md': citation('zh'),
        })
        views += [(review / 'README.md', 'zh'), (review / 'model/README.md', 'zh'),
                  (review / 'benchmark/README.md', 'zh')]
    outputs.update({ROOT/'assets'/name: text for name, text in report.ranking_bars(numbers).items()})
    for path, language in views:
        before = path.read_text()
        pattern = r'(?s)(<!-- paper-highlights:start -->).*?(<!-- paper-highlights:end -->)'
        highlight = report.highlights(numbers, language)
        use_ranking = path == ROOT/'README.md' or path == ROOT/'tools/release/huggingface/omni-reason-1/README.md'
        if review_root:
            use_ranking = use_ranking or path in [Path(review_root)/'README.md', Path(review_root)/'model/README.md']
        if use_ranking:
            if language == 'zh':
                import os
                bar_prefix = Path(os.path.relpath(ROOT/'assets', path.parent)).as_posix()
            else:
                bar_prefix = ('assets' if path == ROOT/'README.md' else
                              'https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media')
            highlight = report.ranking(numbers, bar_prefix, language)
        after, count = re.subn(pattern, lambda m: m[1] + '\n' + highlight + '\n' + m[2], before)
        if count != 1:
            raise ValueError(f'Expected exactly one generated results block: {path}')
        if '<!-- citation:start -->' in after:
            after = re.sub(r'(?s)(<!-- citation:start -->).*?(<!-- citation:end -->)',
                           lambda m: m[1] + '\n```bibtex\n' + bibtex() + '\n```\n' + m[2], after)
        outputs[path] = after
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-root', type=Path, help='Optional local Chinese authoring tree')
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    changes = []
    outputs = generated(a.review_root)
    for path, text in outputs.items():
        if path.exists() and path.read_text() == text:
            continue
        changes.append(str(path))
        if not a.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    print(json.dumps({'status': 'FAIL' if a.check and changes else 'PASS',
                      'generated_views': len(outputs), 'changed': changes}, indent=2))
    if a.check and changes:
        p.exit(1, 'Generated views differ; regenerate from their sources.\n')


if __name__ == '__main__':
    main()
