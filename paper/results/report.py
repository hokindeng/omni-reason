"""Render reader-facing result tables from verified numerical aggregates."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FAMILIES = [('P', 'Perception', '感知'), ('M', 'Tracking', '跟踪'),
            ('G', 'Geometry', '几何'), ('V', 'View', '视角'),
            ('R', 'Restoration', '恢复'), ('E', 'Editing', '编辑'),
            ('D', 'Future', '未来'), ('Q', 'Reasoning', '推理'),
            ('X', 'Cross-modal', '跨模态')]
COMPARISONS = [('Main', 'full', 'task_pass', 'minimax-h3-local', 'MiniMax H3'),
               ('Mini', 'mini', 'sample_pass', 'kling-o3-standard-video-edit', 'Kling O3 Standard'),
               ('Transfer', 'transfer', 'task_pass', 'base', 'LTX-2.3 Base')]


def percent(count, total):
    """Percentage with one decimal, rounding halves up (5/16 -> 31.3)."""
    return str((Decimal(100 * count) / Decimal(total)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))


def summary(result):
    return {
        'status': result['status'],
        **{name + '_models': len(result[name]) for name in ['full', 'mini', 'transfer']},
        'omni_reason_1': {
            # Mini counts samples; Full and Transfer count tasks.
            name: {('samples' if name == 'mini' else 'tasks'): result[name]['ours']['tasks'],
                   'passed': result[name]['ours']['sample_pass' if name == 'mini' else 'task_pass']}
            for name in ['full', 'mini', 'transfer']},
        **{k: result[k] for k in ['raw_judgments', 'closed_mini_raw_judgments',
                                  'training_psnr_rows', 'external_scored_rows', 'limits']}
    }


def render(result, language='en', *, compact=False):
    zh = language == 'zh'
    roster = json.loads((ROOT.parent / 'experiments/index.json').read_text())['model_ids']
    lines = ['# ' + ('论文结果' if zh else 'Paper results'), '',
             ('由保存的判定与测量复算生成。Full 衡量任务通过率；Mini 衡量样本通过率。'
              if zh else 'Generated from saved judgments and measurements. Full measures task pass rate; Mini measures sample pass rate.'), '']
    for scope, title in [('full', 'Full / Main'), ('mini', 'Mini'), ('transfer', 'Full / Transfer')]:
        metric = 'sample_pass' if scope == 'mini' else 'task_pass'
        families = [] if compact or scope == 'transfer' else FAMILIES
        counts = result[scope]['ours'].get('families', {})
        headers = ['模型', '通过数', '通过率 %'] if zh else ['Model', 'Passes', 'Rate %']
        if scope == 'transfer':
            headers += ['生成 / 源样本'] if zh else ['Generated / source samples']
        headers += [f"{f[2 if zh else 1]} ({counts[f[0]]['tasks']})" for f in families]
        lines += ['## ' + title, '',
                  ('每项任务的五个样本中至少三个明确通过，才计为任务通过。' if zh else
                   'A Full task passes when at least three of its five samples explicitly pass.')
                  if scope != 'mini' else
                  ('论文固定共同集合为 141 个样本；可下载的 Benchmark Mini 为 170 个样本。' if zh else
                   'The paper compares 141 fixed common samples; downloadable Benchmark Mini has 170 samples.'), '',
                  '| ' + ' | '.join(headers) + ' |',
                  '| --- |' + ' ---: |' * (len(headers) - 1)]
        models = ([{'id': 'ours', 'label': 'Omni-Reason-1'},
                   {'id': 'base', 'label': 'LTX-2.3 Base'}] if scope == 'transfer' else roster)
        for model in models:
            mid = model['id']
            if mid not in result[scope]:
                continue
            row = result[scope][mid]
            passed = row[metric]
            cells = [model['label'], f"{passed}/{row['tasks']}", percent(passed, row['tasks'])]
            if scope == 'transfer':
                cells += [f"{row['generated']}/{row['actual_source_samples']}"]
            for family in families:
                v = row['families'][family[0]]
                cells += [percent(v[metric], v['tasks']) if v['tasks'] else '—']
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines += ['']
        if families:
            lines += [('能力列为通过率 %；括号内为任务数（Main）或样本数（Mini）。横向滚动可查看完整表。'
                       if zh else 'Capability columns report pass rates (%); parentheses give task counts (Main) or sample counts (Mini). Scroll horizontally to view the complete table.'), '']
    lines += ['', ('结果保留缺失、不支持和未判定状态。这里只重算汇总，不重新生成视频或判分。'
                    if zh else 'Missing, unsupported and unjudged states are preserved. Aggregation does not regenerate videos or rescore them.'),
              ('模型名指论文中的固定配置；LTX-2.3 Dev／Extend 的既有来源限制见实验说明。'
               if zh else 'Model names refer to the fixed paper configurations; see the experiment guide for the recorded LTX-2.3 Dev/Extend provenance limitations.'), '']
    lines += [('LTX-2.3 Base 使用统一 V2V 接口。Dev 与 Extend 各有一个 Full 推理任务没有确定结果，只计确认通过项。'
               if zh else 'LTX-2.3 Base uses the common V2V interface. Dev and Extend each have one Full reasoning task without a determined outcome; only confirmed task passes count.'), '']
    return '\n'.join(lines)


def highlights(result, language='en'):
    zh = language == 'zh'
    comparisons = COMPARISONS
    lines = ['| ' + ('评测 | Omni-Reason-1 | 对比结果' if zh else
                     'Evaluation | Omni-Reason-1 | Comparison') + ' |',
             '| --- | --- | --- |']
    for label, scope, field, baseline, name in comparisons:
        ours, other = result[scope]['ours'], result[scope][baseline]
        def value(row):
            return f"{row[field]}/{row['tasks']} ({percent(row[field], row['tasks'])}%)"
        lines.append(f"| {label} | **{value(ours)}** | {name}: {value(other)} |")
    lines += ['', ('Main／Transfer 按任务计分；Mini 按样本计分。Main 与 Mini 分别展示该设置中表现最好的已评比较模型，Transfer 对比零更新 Base。'
                   if zh else 'Main/Transfer score tasks; Mini scores samples. Main and Mini show the strongest evaluated comparison model in each setting; Transfer compares with the zero-update Base.')]
    return '\n'.join(lines)


def main_ranking(result):
    """Comparable Main entries, sorted by passes; retain source order for ties."""
    roster = json.loads((ROOT.parent / 'experiments/index.json').read_text())['model_ids']
    rows = [(model, result['full'][model['id']]) for model in roster
            if model['id'] in result['full']]
    if {row['tasks'] for _, row in rows} != {170}:
        raise ValueError('Main ranking requires the same 170-task denominator')
    return sorted(rows, key=lambda item: -item[1]['task_pass'])


def ranking_bars(result):
    """Small decorative bars only; all readable labels remain in the page."""
    bars = {}
    for model, row in main_ranking(result):
        passed, total = row['task_pass'], row['tasks']
        if not 0 <= passed <= total:
            raise ValueError('Invalid task pass count')
        color = '#6366f1' if model['id'] == 'ours' else '#858d98'
        bars[f"results-main-{model['id']}.svg"] = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="12" viewBox="0 0 240 12">\n'
            f'<desc>{escape(model["label"])}: {passed} of {total} Main tasks; linear scale from 0 to {total}.</desc>\n'
            '<rect width="240" height="12" rx="2" fill="#858d98" opacity="0.13"/>\n'
            f'<rect width="{240 * passed / total:.6f}" height="12" rx="1" fill="{color}"/>\n'
            '</svg>\n')
    return bars


def ranking(result, bar_prefix, language='en'):
    """Native Markdown ranking with decorative row bars, not a chart image."""
    zh = language == 'zh'
    lines = ['**Main · 170 ' + ('项任务**' if zh else 'task types**'), '',
             '| 模型 | 通过任务 · 0–170 | 通过数 |' if zh else
             '| Model | Task passes · 0–170 | Passed |',
             '| :--- | :--- | ---: |']
    for model, row in main_ranking(result):
        name, count = model['label'], str(row['task_pass'])
        if model['id'] == 'ours':
            name, count = f'**{name}**', f'**{count}**'
        src = f"{bar_prefix}/results-main-{model['id']}.svg"
        lines.append(f'| {name} | <img src="{src}" width="240" height="12" alt=""> | {count} |')
    for title, scope, field, baseline, name in COMPARISONS[1:]:
        def value(row):
            return f"{row[field]}/{row['tasks']} ({percent(row[field], row['tasks'])}%)"
        ours, other = value(result[scope]['ours']), value(result[scope][baseline])
        if scope == 'mini':
            line = (f'**Mini · 样本通过率：**\n\nOmni-Reason-1 **{ours}**；该设置下最强已评测基线 {name} 为 {other}。' if zh else
                    f'**Mini · sample passes:**\n\nOmni-Reason-1 **{ours}**; {name}, the strongest evaluated baseline in this setting, {other}.')
        else:
            line = (f'**Transfer · 任务通过率：**\n\nOmni-Reason-1 **{ours}**；未微调的 {name} 为 {other}。' if zh else
                    f'**Transfer · task passes:**\n\nOmni-Reason-1 **{ours}**; {name} without fine-tuning, {other}.')
        lines += ['', line]
    lines += ['', ('Mini 采用论文中 141 个固定共同样本；可下载的 Benchmark Mini 包含 170 个样本。' if zh else
                   'Mini uses the paper’s 141 fixed common samples; downloadable Benchmark Mini contains 170 samples.')]
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'recomputed.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--language', choices=['en', 'zh'], default='en')
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    text = render(json.loads(a.input.read_text()), a.language)
    if a.check:
        if not a.output.exists() or a.output.read_text() != text:
            p.exit(1, 'Result tables differ from their aggregate source\n')
    else:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text)


if __name__ == '__main__':
    main()
