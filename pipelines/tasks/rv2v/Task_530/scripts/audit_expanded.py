#!/usr/bin/env python3
"""Independent all-frame GT/render audit for expanded CTC samples."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.metadata import validate_sample_directory
from src.source import parse_tracks, family_of

def audit(sample, cache, commit):
    validate_sample_directory(sample, expected_commit=commit)
    meta = json.loads((sample / 'metadata.json').read_text()); opt = meta['optional']; c = opt['candidate']
    sources = {r['key']: r for r in opt['source_objects']}
    def read(record):
        b = (cache / (record['sha256'] + '.bin')).read_bytes()
        if hashlib.sha256(b).hexdigest() != record['sha256']: raise ValueError('Source drift')
        return b
    lin = [r for r in sources.values() if r['kind'] == 'lineage']
    assert len(lin) == 1
    tracks, children = parse_tracks(read(lin[0]).decode('utf-8-sig')); family = family_of(c['query_track'], children)
    raw_records = sorted((r for r in sources.values() if r['kind'] == 'rgb'), key=lambda r: int(Path(r['key']).stem[1:]))
    mask_records = sorted((r for r in sources.values() if r['kind'] == 'tra'), key=lambda r: int(Path(r['key']).stem.removeprefix('man_track')))
    assert len(raw_records) == len(mask_records) == 24
    raw = [cv2.imdecode(np.frombuffer(read(r), np.uint8), -1) for r in raw_records]
    masks = [cv2.imdecode(np.frombuffer(read(r), np.uint8), -1) for r in mask_records]
    lo, hi = np.percentile(np.concatenate([a[::8, ::8].ravel() for a in raw]), [.5, 99.5])
    assert [float(lo), float(hi)] == opt['contrast_low_high']
    captures = [cv2.VideoCapture(str(sample / name)) for name in ['input_video.mp4', 'target_video.mp4']]
    expected_first = None; errors = []; cyan_recall = []
    width, height = meta['media']['input']['width'], meta['media']['input']['height']
    for cap in captures:
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 24 and abs(cap.get(cv2.CAP_PROP_FPS) - 6) < 1e-6
    try:
        for index, (arr, mask) in enumerate(zip(raw, masks)):
            frame = c['start_frame'] + index
            assert int(Path(raw_records[index]['key']).stem[1:]) == int(Path(mask_records[index]['key']).stem.removeprefix('man_track')) == frame
            active = sorted(i for i in family if tracks[i][0] <= frame <= tracks[i][1])
            assert active == opt['frames'][index]['active_ids']
            assert index != 0 or active == [c['query_track']]
            gray = np.clip((arr.astype(np.float64) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
            expected_input = cv2.cvtColor(cv2.resize(gray, (width, height), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_GRAY2BGR)
            expected_target = expected_input.copy(); ring = np.zeros((height, width), np.uint8)
            for ident in active:
                yy, xx = np.where(mask == ident); assert len(xx) >= 9
                center = (round(float(xx.mean()) * width / arr.shape[1]), round(float(yy.mean()) * height / arr.shape[0]))
                cv2.circle(expected_target, center, 14, (255, 255, 0), 2, lineType=cv2.LINE_8)
                cv2.circle(ring, center, 14, 1, 2, lineType=cv2.LINE_8)
            if index == 0: expected_first = expected_target
            for role, cap, expected in zip(['input','target'], captures, [expected_input, expected_target]):
                ok, decoded = cap.read(); assert ok and decoded.shape == expected.shape
                mae = float(np.abs(decoded.astype(np.float64) - expected).mean()); errors.append(mae)
                if mae > 8: raise ValueError('Large decoded image error: ' + role)
                if role == 'target':
                    selected = decoded[ring != 0].astype(float)
                    recall = float(np.mean((selected[:,0] > selected[:,2] + 40) & (selected[:,1] > selected[:,2] + 40)))
                    cyan_recall.append(recall)
                    if recall < .65: raise ValueError('Cyan annotations lost in encoding')
        assert all(not cap.read()[0] for cap in captures)
    finally:
        for cap in captures: cap.release()
    assert np.array_equal(cv2.imread(str(sample / 'reference/query.png')), expected_first)
    for name, sha in opt['payload_sha256'].items(): assert hashlib.sha256((sample / name).read_bytes()).hexdigest() == sha
    return {'sample_id': meta['sample_id'], 'frames': 24, 'max_decode_mae': max(errors), 'min_cyan_recall': min(cyan_recall), 'status': 'PASS'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--samples',required=True,type=Path);p.add_argument('--source-cache',required=True,type=Path);p.add_argument('--expected-commit',required=True);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
    cv2.setNumThreads(1);result={'samples':[], 'errors':[]}
    for sample in sorted(a.samples.glob('Task_530_*')):
        try: result['samples'].append(audit(sample,a.source_cache,a.expected_commit))
        except Exception as e: result['errors'].append({'sample':sample.name,'type':type(e).__name__,'error':str(e)})
    result['status']='PASS' if result['samples'] and not result['errors'] else 'FAIL';a.report.write_text(json.dumps(result,indent=2));print(json.dumps(result));return 0 if result['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
