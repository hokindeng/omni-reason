#!/usr/bin/env python3
"""Re-decode every output frame and independently reconstruct the Reference."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import extract_mask, probe, sha256_file, validate_task_sample


def audit(sample, source, scratch, commit):
    m = validate_task_sample(sample, commit)
    a = m['optional']['annotation']
    start, end, label = a['start_frame'], a['end_frame_exclusive'], a['mask_id']
    raw = source / (m['source']['sample_id'] + '.0.mp4')
    packed = source / 'all_masks.npz'
    if {'rgb': sha256_file(raw), 'mask_npz': sha256_file(packed)} != m['optional']['source_sha256']:
        raise ValueError('Audit source identity mismatch')
    stream, pts = probe(raw)
    h, w = int(stream['height']), int(stream['width'])
    fps = float(Fraction(stream['avg_frame_rate']))
    for role in ['input', 'target']:
        actual, times = probe(sample / (role + '_video.mp4'))
        if (int(actual['width']), int(actual['height']), len(times)) != (w, h, end-start):
            raise ValueError('Independent decode shape/frame count failure')
        if not np.allclose(times, np.arange(end-start)/fps, atol=2e-5, rtol=1e-3):
            raise ValueError('Independent output PTS failure')
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        masks = extract_mask(packed, Path(temporary)/'mask.npy')
        if masks.shape != (len(pts), h, w):
            raise ValueError('Independent mask alignment failure')
        frame = m['optional']['reference_source_frame']
        first = next(i for i in range(start,end) if np.any(masks[i] == label))
        if first != frame:
            raise ValueError('Reference is not first visible source frame')
        rgb_bytes = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(raw),
            '-vf',f'select=eq(n\\,{frame})','-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
        rgb = np.frombuffer(rgb_bytes,dtype=np.uint8).reshape(h,w,3).copy()
        binary = masks[frame] == label
        rgb[binary] = np.rint(rgb[binary].astype(np.float32)*0.55 + np.array([255,0,255],dtype=np.float32)*0.45).astype(np.uint8)
        with Image.open(sample/'reference/object.png') as image:
            if not np.array_equal(rgb,np.array(image)):
                raise ValueError('Reference differs from independently reconstructed source frame')
    return {'sample_id':m['sample_id'],'status':'PASS','frames_per_video':end-start,
            'reference_source_frame':frame,'source_sha256':m['optional']['source_sha256'],
            'sample_fingerprint':m['identity']['sample_fingerprint']}


def main():
    p=argparse.ArgumentParser()
    for name in ['samples','sources','scratch','report']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--expected-count',type=int,required=True)
    a=p.parse_args();a.scratch.mkdir(parents=True,exist_ok=True)
    directories=sorted(x for x in a.samples.iterdir() if x.is_dir())
    if len(directories)!=a.expected_count:raise ValueError('Sample population mismatch')
    rows=[]
    for sample in directories:
        try:
            mother=json.loads((sample/'metadata.json').read_text())['source']['sample_id']
            row=audit(sample,a.sources/mother,a.scratch,a.commit)
        except Exception as exc:row={'sample_id':sample.name,'status':'FAIL','error':str(exc)}
        rows.append(row);print(json.dumps(row),flush=True)
    fingerprints=[r['sample_fingerprint'] for r in rows if r['status']=='PASS']
    hashes=[r['source_sha256']['rgb'] for r in rows if r['status']=='PASS']
    passed=all(r['status']=='PASS' for r in rows) and len(set(fingerprints))==len(rows) and len(set(hashes))==len(rows)
    report={'status':'PASS' if passed else 'FAIL','commit':a.commit,'population':len(rows),'samples':rows}
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if passed else 1


if __name__=='__main__':sys.exit(main())
