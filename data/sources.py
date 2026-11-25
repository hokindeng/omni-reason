"""Render source attribution and recorded terms; never infer download permission."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load():
    catalog = json.loads((ROOT/'sources.json').read_text())
    tasks = {r['task_key'] for r in json.loads((ROOT/'task-catalog.json').read_text())}
    if catalog.get('schema') != 'omni-source-catalog/1' or set(catalog['task_sources']) != tasks:
        raise ValueError('Source attribution must cover the released task roster')
    ids = set(catalog['sources'])
    if any(not values or len(values) != len(set(values)) or not set(values) <= ids
           for values in catalog['task_sources'].values()):
        raise ValueError('Unknown, duplicated or missing source attribution')
    if set().union(*map(set, catalog['task_sources'].values())) != ids:
        raise ValueError('Unreferenced source identity')
    return catalog


def anchor(task):
    return task.replace(':', '-').replace('_', '-').lower()


def render(language='en'):
    c = load(); zh = language == 'zh'
    out = ['[中文首页](../README.md) · [Data](README.md) · [访问申请](../resources/access.md)\n\n'
           '# 来源与许可\n\n**“按任务查来源、查看适用条款，再申请所需素材。”**\n\n'
           '以下整理 326 项论文来源与 340 项任务的对应关系：323 项外部来源、3 项项目自产来源。'
           '包括数据、注释、素材、工具和模型，并非 326 个原始数据集。'
           '记录条款供查询，不能自动解释成整份素材的可下载或可再分发授权。\n\n'
           '“限定／混合”表示条款可能只覆盖代码、注释或特定素材；多个条款不能任意选用。'
           '宽松条款覆盖素材及用途时直接联系我们；需要源方许可时先取得许可再联系我们。'
           '使用与交付范围都需核对，完整流程见[访问指南](../resources/access.md)。\n\n'
           if zh else '# Sources and licenses\n\n**“Find a task’s sources and recorded terms before requesting its media.”**\n\n'
           'The 326 paper source entries cover 340 tasks: 323 external entries and three in-house entries. '
           'They include datasets, annotations, assets, tools and models, not 326 raw datasets. '
           'Recorded terms are a lookup reference, not automatic permission to download or redistribute all material.\n\n'
           'Scoped/mixed terms may cover only code, annotations or a particular media subset; multiple terms '
           'are not interchangeable options. Contact us directly where permissive terms cover your use; '
           'obtain any required source authorization first. Both use and delivery scope must be checked. '
           'Follow the [access guide](../docs/access.md).\n\n']
    out.append(('D＝主来源，P＝原始媒体，A＝注释／元数据，G＝素材，T＝工具／模型，M＝明确媒体用途，I＝项目自产。\n\n'
                if zh else 'Roles: D primary source; P parent media; A annotations/metadata; G assets; '
                'T tools/models; M explicit media role; I in-house generation.\n\n'))
    out.append('## '+('按任务查来源' if zh else 'Find sources by task')+'\n\n| '+('任务 | 来源' if zh else 'Task | Sources')+' |\n| --- | --- |\n')
    for key, ids in sorted(c['task_sources'].items()):
        out.append(f'| <a id="{anchor(key)}"></a>`{key}` | '+' · '.join(f'[{sid}](#{sid.lower()})' for sid in ids)+' |\n')
    out.append('\n## '+('来源条款' if zh else 'Source terms')+'\n\n')
    for sid, row in sorted(c['sources'].items()):
        out.append(f'### {sid}\n\n**{row["name"]}** · '+', '.join(row['roles'])+'\n\n')
        out.append(('记录条款：' if zh else 'Recorded terms: ')+'; '.join(row['recorded_terms'])+'.')
        if row['scope_limited_or_mixed']:
            out.append(' **范围限定／混合；核对具体素材。**' if zh else ' **Scoped/mixed; check the specific material.**')
        if row['roles'] == ['I']:
            out.append('\n\n'+('我们的自有贡献采用 Apache-2.0；如包含第三方素材，仍须分别核实。' if zh else
                       'Project-owned contributions use Apache-2.0; any incorporated third-party material retains its own conditions.'))
        out.append('\n\n')
        urls = list(dict.fromkeys(([row['source_url']] if row['source_url'] else [])+row['terms_urls']))
        out.append(' · '.join(f'[{("来源入口" if zh else "Source") if i==0 else ("条款入口 " if zh else "Terms reference ")+str(i)}]({url})' for i,url in enumerate(urls))+'\n\n')
    return ''.join(out).rstrip()+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', help='Show source records for one full task key; works offline')
    p.add_argument('--language', choices=['en','zh'], default='en')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.task:
        c = load()
        if a.task not in c['task_sources']:p.error('Unknown task: '+a.task)
        print(json.dumps({'task':a.task,'sources':{sid:c['sources'][sid] for sid in c['task_sources'][a.task]},
                          'access_granted':False},ensure_ascii=False,indent=2))
    elif a.output:a.output.write_text(render(a.language))
    else:p.error('Choose --task or --output')


if __name__ == '__main__':main()
