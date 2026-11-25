#!/usr/bin/env python3
"""Deterministic Task469 producer for bounded Gate-A/Validation runs."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, tempfile, zipfile
from pathlib import Path
from src.source import window
from core.metadata_base import compute_sample_fingerprint, validate_sample_directory

TASK_ID='Task_469';TASK_NAME='reference_initialized_soccer_team_position_minimap_reconstruction'
RAW_URIS={
 'train':'s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_433_identity_aware_soccer_game_state_minimap_reconstruction_data-pipeline/SoccerNet/gamestate-2024/train.zip',
 'valid':'s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_433_identity_aware_soccer_game_state_minimap_reconstruction_data-pipeline/SoccerNet/gamestate-2024/valid.zip',
 'test':'s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_468_soccer_pitch_marking_semantic_video_reconstruction_data-pipeline/SoccerNet/gamestate-2024/test.zip',
}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def encode(frames,out,fps=25):
    out.parent.mkdir(parents=True,exist_ok=True)
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    for frame in frames: proc.stdin.write(frame.convert('RGB').tobytes())
    proc.stdin.close(); rc=proc.wait()
    if rc: raise RuntimeError('ffmpeg encode failed')
def candidates(path):
    rows=sorted([json.loads(x) for x in path.read_text().splitlines() if x.strip()],key=lambda x:x['ordinal'])
    if len({r['ordinal'] for r in rows}) != len(rows): raise ValueError('duplicate ordinal')
    return rows
def make_meta(sid,row,source,media,ref):
    task={'id':TASK_ID,'name':TASK_NAME,'modality':'rv2v'}
    source_meta={'dataset':'SoccerNet Game State Reconstruction 2024','split':row['split'],'sample_id':row['upstream_sample_id'],'uri':RAW_URIS[row['split']]}
    reference={'directory':'reference','assets':[{'path':'reference/initial-state.png','mime_type':'image/png','bytes':ref.stat().st_size,'sha256':sha(ref),'properties':{'width':1920,'height':540}}]}
    optional={'source_sequence':row['sequence'],'start_frame':row['start_frame'],'reference_frame_indices':[0],'window_frames':150,'scored_frame_indices':'1..149','labels':['attributes.team','attributes.role','bbox_image','bbox_pitch','track_id'],'track_id_policy':'join-only-not-visible'}
    logical={'task':task,'source':source_meta,'reference':reference,'optional':optional}
    fingerprint=hashlib.sha256(json.dumps(logical,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'schema_version':'1.0','sample_id':sid,'task':task,'source':source_meta,'media':{'input':media,'target':dict(media,file='target_video.mp4')},'reference':reference,'pipeline':{'name':TASK_NAME,'version':'0.1.0','commit':os.environ.get('TASK469_COMMIT','unknown')},'optional':optional,'identity':{'sample_fingerprint':fingerprint}}

def run(args):
 rows=candidates(args.candidates)[:args.num_samples] if args.num_samples else candidates(args.candidates)
 if args.dry_run:
  print(json.dumps({'status':'DRY_RUN_PASS','candidate_count':len(rows),'task':TASK_ID,'source_splits':sorted({r['split'] for r in rows})}));return
 if not args.source_root: raise SystemExit('--source-root required for generation')
 from PIL import Image
 from src.render import target_frame, reference_frame
 args.output_root.mkdir(parents=True,exist_ok=True)
 for row in rows:
  sid=f"{TASK_ID}_{TASK_NAME}_{row['ordinal']:09d}"; dest=args.output_root/sid
  if dest.exists():
   if not args.resume: raise FileExistsError(f'refusing overwrite: {dest}')
   validate_sample_directory(dest,expected_commit=os.environ['TASK469_COMMIT'])
   old=json.loads((dest/'metadata.json').read_text())
   if old['source']['sample_id']!=row['upstream_sample_id']: raise ValueError('resume source mismatch')
   inventory=json.loads((args.output_root/'.completed'/f'{sid}.json').read_text())
   if inventory!={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}: raise ValueError('resume payload drift')
   continue
  zpath=args.source_root/(row['split']+'.zip')
  with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory(dir=args.output_root,prefix='.task469-') as td:
   w=window(z,row['split'],row['sequence'],row['start_frame'],150)
   d=Path(td);(d/'reference').mkdir()
   input_frames=[]
   for f in w['frames']:
    im=Image.open(z.open(f['member']));input_frames.append(im.convert('RGB'));im.close()
   targets=[target_frame(f['rows']) for f in w['frames']]
   input_media=d/'input_video.mp4';target_media=d/'target_video.mp4'
   encode(input_frames,input_media);encode(targets,target_media)
   reference_frame(input_frames[0],w['frames'][0]['rows']).save(d/'reference/initial-state.png')
   prompt=('Use the frame-0 Reference to initialize the two team assignments, goalkeeper membership, pitch orientation, scale, and marker colors. Continue the fixed top-down soccer minimap frame by frame for the six-second input. Use blue and red for the two teams and gray for unassigned people. Do not render numbers, IDs, names, personal colors, trails, or future positions.')
   (d/'prompt.txt').write_text(prompt+'\n')
   probe=lambda p: json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(p)]))['streams'][0]
   q=probe(input_media);media={'file':'input_video.mp4','width':int(q['width']),'height':int(q['height']),'fps':25.0,'num_frames':int(q['nb_read_frames'])}
   meta=make_meta(sid,row,w,media,d/'reference/initial-state.png');(d/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
   from core.metadata_base import validate_metadata
   validate_metadata(meta,expected_commit=os.environ['TASK469_COMMIT'])
   d.rename(dest)
   validate_sample_directory(dest,expected_commit=os.environ['TASK469_COMMIT'])
   journal=args.output_root/'.completed';journal.mkdir(exist_ok=True)
   (journal/f'{sid}.json').write_text(json.dumps({str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()},sort_keys=True))
 print(json.dumps({'status':'SAMPLES_COMPLETE','sample_count':len(rows),'output_root':str(args.output_root)}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidates',type=Path,default=Path(__file__).parents[1]/'config/candidates.jsonl');p.add_argument('--source-root',type=Path);p.add_argument('--output-root',type=Path);p.add_argument('--num-samples',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args();run(a)
