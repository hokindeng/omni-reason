"""Validate complete publisher pairs; build independent TV2V four-file samples."""
from __future__ import annotations
import hashlib,json,os,shutil,subprocess,tempfile,time
from fractions import Fraction
from pathlib import Path
from core.base import compute_sample_fingerprint,validate_metadata
from src.config import TASK_ID,TASK_NAME,PIPELINE_VERSION,SOURCE_DATASET,UNIML_REVISION,RENDER_REVISION,PROMPT,MIN_FRAMES,MAX_COMPLETE_RENDER_FRAMES,MAX_SAMPLE_FRAMES,SEGMENT_FRAMES,MIN_TAIL_FRAMES

CORE={'input_video.mp4','target_video.mp4','prompt.txt','metadata.json'}
RAW=('skeleton.mp4','v000.mp4','v000.json')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def probe(path):
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames,duration','-of','json',str(path)]))
    if len(d['streams'])!=1:raise ValueError('Expected exactly one video stream')
    s=d['streams'][0];fps=Fraction(s['avg_frame_rate']);n=int(s['nb_read_frames'])
    if fps<=0 or n<=0:raise ValueError('Invalid video timing')
    # Fail on any decode error, even if ffprobe reports an apparently valid count.
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(path),'-map','0:v:0','-f','null','-'],check=True,capture_output=True)
    f=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)]))['frames']
    pts=[float(x['best_effort_timestamp_time']) for x in f]
    if len(pts)!=n or any(abs((p-pts[0])-i/float(fps))>0.00002 for i,p in enumerate(pts)):raise ValueError('Nonuniform or reordered frame timestamps')
    return {'width':int(s['width']),'height':int(s['height']),'fps':float(fps),'num_frames':n,'fps_rational':str(fps),'first_pts':pts[0],'last_pts':pts[-1]}

def motion(path):
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf','scale=64:64','-pix_fmt','gray','-f','rawvideo','-'])
    if len(data)%4096:raise ValueError('Partial decoded frame')
    frames=[data[i:i+4096] for i in range(0,len(data),4096)]
    hashes=[hashlib.sha256(x).hexdigest() for x in frames]
    m=max(sum(abs(a-b) for a,b in zip(x,y))/4096 for x,y in zip(frames,frames[1:])) if len(frames)>1 else 0
    if len(set(hashes))<2:raise ValueError('Frozen source video')
    return {'decoded_frames':len(frames),'unique_frame_count':len(set(hashes)),'max_adjacent_mad':m,'every_frame_sha256':hashes}

def segment_windows(num_frames):
    """Return deterministic [start, end) windows for one admitted source action."""
    if type(num_frames) is not int or num_frames < MIN_FRAMES:
        raise ValueError(f'Source action must contain at least {MIN_FRAMES} frames')
    if num_frames > MAX_COMPLETE_RENDER_FRAMES:
        raise ValueError('Incomplete or out-of-contract action')
    if num_frames <= MAX_SAMPLE_FRAMES:
        return [(0,num_frames)]
    lengths=[SEGMENT_FRAMES]*(num_frames//SEGMENT_FRAMES)
    remainder=num_frames%SEGMENT_FRAMES
    if remainder:
        if remainder<MIN_TAIL_FRAMES:
            lengths[-1]+=remainder
        else:
            lengths.append(remainder)
    windows=[];start=0
    for length in lengths:
        end=start+length;windows.append((start,end));start=end
    if start!=num_frames or any(not MIN_FRAMES<=end-start<=MAX_SAMPLE_FRAMES for start,end in windows):
        raise AssertionError('Segment policy produced an invalid frame window')
    return windows

def cut_video(source,destination,start,end):
    """Create a deterministic, frame-exact, lossless H.264 segment."""
    subprocess.run([
        'ffmpeg','-nostdin','-v','error','-xerror','-i',str(source),
        '-vf',f'trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS',
        '-an','-c:v','libx264','-preset','veryslow','-crf','0','-pix_fmt','yuv420p',
        '-threads','1','-movflags','+faststart','-map_metadata','-1',
        '-fflags','+bitexact','-flags:v','+bitexact',str(destination)
    ],check=True,capture_output=True)

def inspect_pair(record,source_dir,receipt=None):
    source_dir=Path(source_dir)
    if record['uniml_revision']!=UNIML_REVISION or record['render_revision']!=RENDER_REVISION:raise ValueError('Source revision drift')
    if not MIN_FRAMES<=record['frames']<=MAX_COMPLETE_RENDER_FRAMES:raise ValueError('Incomplete or out-of-contract action')
    hashes={n:sha(source_dir/n) for n in RAW}
    if receipt:
        for n in RAW:
            x=receipt['files'][n]
            if x['sha256']!=hashes[n] or x['bytes']!=(source_dir/n).stat().st_size or not x.get('version_id') or x.get('readback_verified') is not True:raise ValueError('Raw receipt mismatch: '+n)
    infos={n:probe(source_dir/n) for n in ('v000.mp4','skeleton.mp4')}
    for n,x in infos.items():
        if (x['num_frames'],x['fps'])!=(record['frames'],record['fps']):raise ValueError('Complete source timeline mismatch: '+n)
    a,b=infos.values()
    if abs(a['first_pts']-b['first_pts'])>0.00002 or abs(a['last_pts']-b['last_pts'])>0.00002:raise ValueError('Source timestamp alignment mismatch')
    camera=json.loads((source_dir/'v000.json').read_text());start=camera.get('frame_start');end=camera.get('frame_end')
    if type(start)is not int or type(end)is not int or end-start+1!=record['frames']:raise ValueError('Publisher inclusive frame interval mismatch')
    return {'media':infos,'sha256':hashes,'frame_start':start,'frame_end':end,'motion':{n:motion(source_dir/n) for n in infos}}

def validate_sample(directory,commit):
    directory=Path(directory)
    if {p.name for p in directory.iterdir()}!=CORE or any(not p.is_file() or not p.stat().st_size for p in directory.iterdir()):raise ValueError('Four-file contract failure')
    m=json.loads((directory/'metadata.json').read_text());validate_metadata(m,sample_id=directory.name,expected_commit=commit,require_1_2=True)
    if m['task']!={'id':TASK_ID,'name':TASK_NAME,'modality':'v2v'}:raise ValueError('Task identity mismatch')
    for role in ('input','target'):
        path=directory/(role+'_video.mp4');p=probe(path)
        if any(p[k]!=m['media'][role][k] for k in ('width','height','fps','num_frames')):raise ValueError('Metadata/media disagreement')
    if (directory/'prompt.txt').read_text()!=PROMPT:raise ValueError('Prompt contract mismatch')
    if set(m['optional']['payload_sha256'])!={'input_video.mp4','target_video.mp4','prompt.txt'}:raise ValueError('Payload hash inventory mismatch')
    for n,digest in m['optional']['payload_sha256'].items():
        if sha(directory/n)!=digest:raise ValueError('Payload drift')
    if m['media']['input']['num_frames']!=m['media']['target']['num_frames'] or m['media']['input']['fps']!=m['media']['target']['fps']:raise ValueError('Pair alignment failure')
    segment=m['optional']['source_segment'];start=segment['start_frame'];end=segment['end_frame_exclusive']
    if type(start)is not int or type(end)is not int or end<=start or segment['num_frames']!=end-start:raise ValueError('Invalid source segment')
    if segment['num_frames']!=m['media']['input']['num_frames'] or not MIN_FRAMES<=segment['num_frames']<=MAX_SAMPLE_FRAMES:raise ValueError('Segment frame-count contract failure')
    if segment['segment_index']<0 or segment['segment_index']>=segment['segment_count']:raise ValueError('Invalid segment index')
    if m['optional']['frame_start']!=m['optional']['source_action_frame_start']+start or m['optional']['frame_end_inclusive']!=m['optional']['source_action_frame_start']+end-1:raise ValueError('Publisher segment interval mismatch')
    return m

def generate_one(record,source_dir,out,commit,receipt,prompt=PROMPT):
    began=time.monotonic();out=Path(out);source_dir=Path(source_dir)
    facts=inspect_pair(record,source_dir,receipt)
    windows=segment_windows(record['frames']);results=[];out.mkdir(parents=True,exist_ok=True)
    for index,(start,end) in enumerate(windows):
        base=f"{TASK_ID}_{TASK_NAME}_{record['ordinal']:09d}"
        sample_id=base if len(windows)==1 else f"{base}_part{index+1:03d}"
        dest=out/sample_id
        if dest.exists():
            m=validate_sample(dest,commit)
            if m['optional']['source_sha256']!=facts['sha256'] or m['optional']['source_segment']!={'start_frame':start,'end_frame_exclusive':end,'num_frames':end-start,'segment_index':index,'segment_count':len(windows)} or (dest/'prompt.txt').read_text()!=prompt:raise ValueError('Existing sample source/segment/prompt differs')
            results.append({'sample_id':sample_id,'status':'verified-existing','frames':end-start,'seconds':time.monotonic()-began});continue
        with tempfile.TemporaryDirectory(prefix='.'+sample_id+'-',dir=out) as temp:
            d=Path(temp)/sample_id;d.mkdir()
            for role,source_name in [('input','v000.mp4'),('target','skeleton.mp4')]:
                target=d/(role+'_video.mp4')
                if start==0 and end==record['frames']:shutil.copyfile(source_dir/source_name,target)
                else:cut_video(source_dir/source_name,target,start,end)
                output_motion=motion(target)
                if output_motion['every_frame_sha256']!=facts['motion'][source_name]['every_frame_sha256'][start:end]:raise ValueError('Decoded segment content mismatch: '+source_name)
            (d/'prompt.txt').write_text(prompt)
            output_facts={role:probe(d/(role+'_video.mp4')) for role in ('input','target')}
            media={role:{'file':role+'_video.mp4',**{k:output_facts[role][k] for k in ('width','height','fps','num_frames')}} for role in ('input','target')}
            segment={'start_frame':start,'end_frame_exclusive':end,'num_frames':end-start,'segment_index':index,'segment_count':len(windows)}
            m={'schema_version':'1.2','sample_id':sample_id,'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'v2v'},'source':{'dataset':SOURCE_DATASET,'split':record['split'],'sample_id':record['clip'],'uri':receipt['prefix']},'media':media,'pipeline':{'name':TASK_NAME,'version':PIPELINE_VERSION,'commit':commit},'optional':{'asset_id':record['asset_id'],'publisher_category':record['category'],'source_action_frame_start':facts['frame_start'],'source_action_frame_end_inclusive':facts['frame_end'],'frame_start':facts['frame_start']+start,'frame_end_inclusive':facts['frame_start']+end-1,'source_segment':segment,'source_sha256':facts['sha256'],'retained_raw':{n:{k:receipt['files'][n][k] for k in ('uri','version_id','sha256','bytes')} for n in RAW},'payload_sha256':{n:sha(d/n) for n in ('input_video.mp4','target_video.mp4','prompt.txt')}},'identity':{}}
            m['identity']['sample_fingerprint']=compute_sample_fingerprint(m);(d/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');validate_sample(d,commit)
            if dest.exists():raise FileExistsError(dest)
            os.rename(d,dest)
        results.append({'sample_id':sample_id,'status':'created','frames':end-start,'seconds':time.monotonic()-began})
    return results
