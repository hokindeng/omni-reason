"""Generate the readable inference catalog from the S3 catalog snapshot."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def render(language='en'):
    zh = language == 'zh'
    catalog = json.loads((ROOT/'indexes/catalog.json').read_text())
    lines = ['# ' + ('已有输出的实验组目录' if zh else 'Recorded-output group catalog'), '',
             ('由同一份发布索引生成。相对路径以以下 S3 入口为根：' if zh else
              'Generated from the released inference catalog. Group paths are relative to:'),
             '`s3://omni-reason-1/releases/v1.0.0/inference/`.', '',
             ('[下载与查看视频](README.md)' if zh else '[Download and inspect videos](README.md)'), '',
             '| ' + ('实验组 | 已有视频数' if zh else 'Group | Recorded videos') + ' |',
             '| --- | ---: |']
    for row in sorted(catalog['groups'], key=lambda r:r['group']):
        lines.append(f"| `{row['group']}/` | {row['samples']:,} |")
    lines += ['', ('Full 视图可能复用实验分片；Mini 便捷副本不算独立实验。'
                   if zh else 'Full views may share experiment shards; Mini convenience copies are not independent experiments.'), '']
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--language',choices=['en','zh'],default='en')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args();text=render(a.language)
    if a.check:
        if not a.output.exists() or a.output.read_text()!=text:p.exit(1,'Inference catalog differs from its source\n')
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text)
