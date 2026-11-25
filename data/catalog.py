"""Render a task catalog from the released task metadata (no network access)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Scene-domain display labels from the paper's taxonomy; task membership lives in tasks.jsonl.
DOMAINS = {
    'HUM': 'Human activities and interaction', 'ENV': 'Nature and Earth observation',
    'TRN': 'Transportation and mobility', 'BUI': 'Built and spatial environments',
    'ROB': 'Robotics and embodied agents', 'ART': 'Arts and animation content',
    'SPT': 'Sports and exercise', 'OBJ': 'Object-centric and product scenes',
    'SCI': 'Physical and scientific systems', 'DIG': 'Documents, interfaces, and symbolic systems',
    'MED': 'Medicine and life sciences', 'IND': 'Industry and engineering',
    'GAM': 'Video and board games',
}


def render(language='en'):
    rows = json.loads((ROOT / 'task-catalog.json').read_text())
    semantics = {r['task_key']: r for r in map(json.loads, (ROOT / 'tasks.jsonl').read_text().splitlines())}
    if len(rows) != 340 or {r['task_key'] for r in rows} != set(semantics):
        raise ValueError('Task catalogs must describe the same 340 unique tasks')
    groups = defaultdict(list)
    for row in rows: groups[row['capability']].append(row)
    zh = language == 'zh'
    intro = ('[中文首页](../README.md) · [Data 指南](README.md) · [Benchmark 指南](../benchmark/README.md)\n\n'
             '# 340 项任务目录\n\n按能力查找任务，使用完整任务标识下载。样本数为 Data 发布数量；Main/Transfer 是任务划分。'
             '任务 Core 是 GPT-as-Judge 的判定标准；能力与子能力描述要求的操作，领域描述已标注样例中的场景，'
             '可以有多个，不是对全部数据的穷尽统计，也不限制模型的适用范围。'
             '生产方法见[Pipeline 中文指南](../pipelines/README.md)。\n\n'
             if zh else '# Omni-Reason task catalog\n\nBrowse 340 tasks by capability. Counts refer to the released Data collection; '
             'Main/Transfer indicate task membership. [Download Data](README.md) · [Benchmark](../benchmark/README.md) · '
             '[Build new data](../pipelines/templates/README.md).\n\n'
             'Each implementation guide lists its capability, sub-capability, observed scene domains and Task Core for '
             '[GPT-as-Judge](../benchmark/judge/README.md). Domains describe annotated examples, may overlap, and do not '
             'exhaustively characterize the full collection or limit model applicability.\n\n')
    out = [intro]
    for family, tasks in groups.items():
        title = semantics[tasks[0]['task_key']]['capability']['family_zh'] if zh else family
        out += ['## ' + title + '\n\n',
                '| 任务 | Task Core 与分类 | 划分 | Data 样本数 |\n| --- | --- | --- | ---: |\n' if zh else
                '| Task | Implementation | Split | Data samples |\n| --- | --- | --- | ---: |\n']
        for task in tasks:
            key = task['task_key']
            if zh:
                description = semantics[key]['task_description']['task_core_zh'].replace('|', '\\|').replace('\n', ' ')
                c = semantics[key]['capability']; d = semantics[key]['domain']
                description = '**Core：** ' + description + '<br>子能力：' + c['leaf_zh'] + f" (`{c['leaf_id']}`)" + '<br>领域：' + '、'.join(d['observed_labels_zh'])
            else:
                paths = task['source_directories']
                description = ' · '.join('[' + task['name'] + (f' ({i + 1})' if len(paths) > 1 else '') +
                                         '](../' + path + '/README.md)' for i, path in enumerate(paths))
            out.append(f"| `{key}` | {description} | {task['split']} | {task['final_samples']:,} |\n")
        out.append('\n')
    return ''.join(out).rstrip() + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--language', choices=['en', 'zh'], default='en')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--check', action='store_true')
    a = p.parse_args(); text = render(a.language)
    if a.check:
        if a.output.read_text() != text: p.exit(1, 'Task catalog differs from source metadata\n')
    else:
        a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(text)


if __name__ == '__main__': main()
