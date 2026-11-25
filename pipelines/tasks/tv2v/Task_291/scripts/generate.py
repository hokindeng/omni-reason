#!/usr/bin/env python3
"""Generate traditional Task_291 pairs without overwriting valid samples."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np

PROMPT = "Preserve the person's identity, facial details, speech motion, camera composition, and temporal timing. Draw a visible green tracking rectangle around the person's face/head only, excluding hair and body, and move it with the face in every frame. Do not blur, mask, or alter the background."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--raw-dir', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--pipeline-commit', required=True)
    ap.add_argument('--face-model', type=Path, default=Path(__file__).resolve().parents[1] / 'assets' / 'face_detection_yunet_2023mar.onnx')
    args = ap.parse_args()
    if len(args.pipeline_commit) != 40 or any(c not in '0123456789abcdef' for c in args.pipeline_commit):
        raise SystemExit('full lowercase commit required')
    manifest = json.loads(args.manifest.read_text())
    for item in manifest['samples']:
        out = args.output_dir / item['sample_id']; out.mkdir(parents=True, exist_ok=True)
        files = [out/n for n in ('input_video.mp4','target_video.mp4','prompt.txt','metadata.json')]
        if all(p.exists() and p.stat().st_size for p in files): continue
        source = args.raw_dir / (item['clip_id'] + '.mp4')
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened(): raise RuntimeError(f'cannot open {source}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width, height = int(cap.get(3)), int(cap.get(4))
        start = int(round(item['source_start_sec'] * fps)); end = int(round(item['source_end_sec'] * fps)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if start >= total or end > total: start, end = 0, total
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        writer = cv2.VideoWriter(str(out/'input_video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height)); frames=0
        while cap.get(cv2.CAP_PROP_POS_FRAMES) < end:
            ok, frame = cap.read()
            if not ok: break
            writer.write(frame); frames += 1
        cap.release(); writer.release()
        cap = cv2.VideoCapture(str(out/'input_video.mp4')); writer = cv2.VideoWriter(str(out/'target_video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height))
        detector = cv2.FaceDetectorYN.create(str(args.face_model), '', (width, height), 0.6, 0.3, 5000)
        ok_first, first = cap.read()
        if not ok_first:
            raise RuntimeError(f'cannot read first frame from {source}')
        detector.setInputSize((width, height))
        _, faces = detector.detect(first)
        b=item['bbox']; anchor=((b['left']+b['right'])*width/2, (b['top']+b['bottom'])*height/2)
        if faces is None or len(faces) == 0:
            l=max(0,int(b['left']*width)); t=max(0,int(b['top']*height)); r=min(width-1,int(b['right']*width)); bot=min(height-1,int(b['bottom']*height))
        else:
            face = min(faces, key=lambda f: ((f[0]+f[2]/2-anchor[0])**2 + (f[1]+f[3]/2-anchor[1])**2, -f[14]))
            l=max(0,int(face[0])); t=max(0,int(face[1])); r=min(width-1,int(face[0]+face[2])); bot=min(height-1,int(face[1]+face[3]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        previous = None
        while True:
            ok, frame=cap.read()
            if not ok: break
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if previous is not None:
                feature_mask=np.zeros_like(previous); feature_mask[t:bot+1,l:r+1]=255
                points=cv2.goodFeaturesToTrack(previous,maxCorners=80,qualityLevel=0.01,minDistance=7,blockSize=7,mask=feature_mask)
                if points is not None:
                    next_points,status,_=cv2.calcOpticalFlowPyrLK(previous,gray,points,None); valid=status.reshape(-1)==1
                    if valid.any():
                        dx,dy=map(float,np.median(next_points[valid,0]-points[valid,0],axis=0)); l=int(max(0,min(width-2,round(l+dx)))); r=int(max(l+1,min(width-1,round(r+dx)))); t=int(max(0,min(height-2,round(t+dy)))); bot=int(max(t+1,min(height-1,round(bot+dy))))
            previous=gray
            boxed=frame.copy(); cv2.rectangle(boxed,(l,t),(r,bot),(0,255,0),max(3,round(min(width,height)*0.008))); writer.write(boxed)
        cap.release(); writer.release(); (out/'prompt.txt').write_text(PROMPT+'\n')
        meta={'schema_version':'1.2','sample_id':item['sample_id'],'task':{'id':'Task_291','name':'celebv_hq_talking_head','modality':'v2v'},'source':{'dataset':'CelebV-HQ','split':'pilot','sample_id':item['clip_id'],'uri':item.get('source',{}).get('raw_uri',f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_291_celebv_hq_talking_head_data-pipeline/pilot/{item['clip_id']}.mp4")},'media':{'input':{'file':'input_video.mp4','width':width,'height':height,'fps':fps,'num_frames':frames},'target':{'file':'target_video.mp4','width':width,'height':height,'fps':fps,'num_frames':frames}},'pipeline':{'name':'task-291-talking-head-tracking-box-overlay','version':'0.3.0','commit':args.pipeline_commit},'optional':{'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'bbox':item['bbox'],'overlay':'green_tracking_rectangle','license_scope':'internal_noncommercial_only'},'identity':{'sample_fingerprint':''}}
        meta['identity']['sample_fingerprint']=hashlib.sha256(json.dumps({'task':meta['task'],'source':meta['source'],'optional':meta['optional']},ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest(); (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')

if __name__ == '__main__': main()
