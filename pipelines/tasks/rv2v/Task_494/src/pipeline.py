"""RoboNet complete-trajectory, reference-conditioned camera transfer."""
from __future__ import annotations
import hashlib
import io
import itertools
import json
from fractions import Fraction
from pathlib import Path, PurePosixPath
import av
import h5py
import numpy as np
from PIL import Image
from core.base import compute_sample_fingerprint, validate_sample_directory

TASK_ID = 'Task_494'
TASK_NAME = 'robot_multiview_reproduction'
VERSION = '1.0.0'
FPS = 6
# Pin conversion rounding; each reformat also explicitly uses one thread.
COLOR_FLAGS = (av.video.reformatter.Interpolation.BILINEAR | av.video.reformatter.Interpolation.ACCURATE_RND | av.video.reformatter.Interpolation.BITEXACT)
REFERENCE = 'reference/viewpoint.png'
PROMPT = ('Reproduce the complete robot interaction in the input video from the fixed camera viewpoint shown in the reference image. '
          'Preserve the identities of the robot and objects, the action progression, and the temporal order. '
          'Keep the reference viewpoint fixed throughout the output video.\n')
ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def load_inventory(path):
    binding=json.loads((ROOT/'reference/source.json').read_text())
    if sha(path)!=binding['sha256']: raise ValueError('Frozen inventory byte identity differs')
    data=json.loads(Path(path).read_text())
    if data['schema']!='task494-rv2v-inventory/1' or data['summary']['source_trajectory_count']!=162417: raise ValueError('Incomplete source census')
    if data['summary']['expected_full_units']!=binding['expected_full_units']: raise ValueError('Frozen census count differs')
    members=[];next_index=1
    for e in data['entries']:
        p=PurePosixPath(e['member']);members.append(e['member'])
        if p.is_absolute() or '..' in p.parts or p.parts[0]!='hdf5' or p.suffix!='.hdf5': raise ValueError('Unsafe source member')
        cs=e['cameras'];n=len(cs)
        if n<2 or [c['camera_index'] for c in cs]!=list(range(n)): raise ValueError('Camera inventory differs')
        if e['first_unit_index']!=next_index or e['pair_count']!=n*(n-1): raise ValueError('Pair index ordering differs')
        next_index+=e['pair_count']
        raw=e['raw']
        expected='s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_494_robot_history_to_immediate_future_video_data-pipeline/releases/'+data['archive_sha256']+'/'+e['member']
        if raw['uri']!=expected or not raw['version_id'] or raw['version_id']=='null': raise ValueError('Unversioned source')
    if members!=sorted(set(members)) or next_index-1!=binding['expected_full_units']:raise ValueError('Incomplete or duplicate candidate inventory')
    return data

def candidates(entries, indices=None, limit=None):
    if limit is not None and limit<1:raise ValueError('limit must be positive')
    wanted=None if indices is None else set(indices)
    if wanted is not None and (not wanted or any(type(i) is not int or i<1 for i in wanted)): raise ValueError('Invalid explicit indices')
    count=0;found=set()
    for e in entries:
        for offset,(i,j) in enumerate(itertools.permutations(range(len(e['cameras'])),2)):
            index=e['first_unit_index']+offset
            if wanted is None or index in wanted:
                yield index,e,i,j
                found.add(index);count+=1
                if limit is not None and count>=limit:return
    if wanted is not None and found!=wanted:raise ValueError('Unknown or rejected explicit index')

def decode_source(path,entry,i,j):
    if path.is_symlink() or sha(path)!=entry['raw']['sha256'] or path.stat().st_size!=entry['raw']['bytes']:raise ValueError('Raw source bytes differ')
    result={};times={}
    with h5py.File(path,'r') as src:
        n=len(entry['cameras'])
        if int(src['env'].attrs['n_cams'])!=n:raise ValueError('Camera count differs')
        for camera in (i,j):
            c=entry['cameras'][camera];ds=src[f'env/cam{camera}_video/frames'];fmt=ds.attrs.get('image_format',src['env/cam0_video/frames'].attrs['image_format'])
            if isinstance(fmt,bytes):fmt=fmt.decode()
            if fmt!=c['image_format'] or fmt not in ('RGB','BGR'):raise ValueError('Undeclared channel order')
            frames=[];pts=[]
            with av.open(io.BytesIO(ds[()].tobytes())) as inp:
                stream=inp.streams.video[0];stream.thread_type='SLICE';stream.codec_context.thread_count=1
                for f in inp.decode(stream):
                    rgb=f.to_ndarray(format='rgb24',interpolation=COLOR_FLAGS,threads=1)
                    frames.append(np.array(rgb[:,:,::-1] if fmt=='BGR' else rgb,copy=True,order='C'))
                    if f.pts is None:raise ValueError('Source timestamp missing')
                    pts.append(f.pts*f.time_base)
            if len(frames)!=c['T'] or int(ds.attrs['T'])!=c['T'] or c['T']!=int(src['env/state'].shape[0]):raise ValueError('Full frame alignment differs')
            if any(f.shape!=(c['height'],c['width'],3) for f in frames):raise ValueError('Source dimensions differ')
            if any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('Nonmonotonic source timestamps')
            result[camera]=frames;times[camera]=pts
    if times[i]!=times[j]:raise ValueError('Cross-camera encoded timestamps differ')
    return result,times[i]

def encode(path,frames):
    with av.open(str(path),'w',options={'movflags':'+faststart'}) as out:
        stream=out.add_stream('libx264',rate=FPS)
        stream.width=frames[0].shape[1];stream.height=frames[0].shape[0]
        stream.pix_fmt='yuv420p';stream.codec_context.thread_count=1;stream.options={'crf':'18','bf':'0','threads':'1'}
        for index,rgb in enumerate(frames):
            f=av.VideoFrame.from_ndarray(rgb,format='rgb24').reformat(format='yuv420p',interpolation=COLOR_FLAGS,threads=1);f.pts=index;f.time_base=Fraction(1,FPS)
            for p in stream.encode(f):out.mux(p)
        for p in stream.encode():out.mux(p)

def decoded(path):
    with av.open(str(path)) as inp:
        stream=inp.streams.video[0];stream.codec_context.thread_count=1;frames=list(inp.decode(stream))
        if stream.average_rate!=FPS or stream.duration*stream.time_base!=Fraction(len(frames),FPS):raise ValueError('Playback rate/duration differs')
        if [f.pts*f.time_base for f in frames]!=[Fraction(i,FPS) for i in range(len(frames))]:raise ValueError('Output timing differs')
        return [f.to_ndarray(format='rgb24',interpolation=COLOR_FLAGS,threads=1) for f in frames]

def build(root,source_path,index,entry,i,j,commit):
    frames,times=decode_source(source_path,entry,i,j)
    for role,cam in [('input',i),('target',j)]:encode(root/(role+'_video.mp4'),frames[cam])
    target=decoded(root/'target_video.mp4')
    (root/'reference').mkdir();Image.fromarray(target[0]).save(root/REFERENCE)
    (root/'prompt.txt').write_text(PROMPT,encoding='utf-8')
    raw=entry['raw'];group=raw['sha256']
    media=lambda role,cam:{'file':role+'_video.mp4','width':entry['cameras'][cam]['width'],'height':entry['cameras'][cam]['height'],'fps':float(FPS),'num_frames':len(frames[cam])}
    sid=f'{TASK_ID}_{TASK_NAME}_{index:09d}'
    m={'schema_version':'1.0','sample_id':sid,'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'rv2v'},
       'source':{'dataset':'RoboNet-v3','split':'test' if int(group[:8],16)%10==0 else 'train','sample_id':entry['member'],'uri':raw['uri']},
       'media':{'input':media('input',i),'target':media('target',j)},
       'reference':{'directory':'reference','assets':[{'path':REFERENCE,'mime_type':'image/png','bytes':(root/REFERENCE).stat().st_size,'sha256':sha(root/REFERENCE),'properties':{'width':target[0].shape[1],'height':target[0].shape[0]}}]},
       'pipeline':{'name':TASK_NAME,'version':VERSION,'commit':commit},
       'optional':{'input_camera':i,'target_camera':j,'robot':entry['robot'],'camera_configuration':entry['camera_configuration'],'source_sha256':raw['sha256'],'source_version_id':raw['version_id'],'split_group':group,'reference_target_frame_index':0,'evaluation_target_frame_range':[1,len(target)],'full_trajectory':True,'source_frame_range':[0,len(target)],'source_encoded_timestamps':[str(t) for t in times],'alignment':'same trajectory, state index, and equal encoded timestamps; hardware synchronization not asserted','target_viewpoint':'reference image; no calibrated pose claim','playback_fps_is_physical_sampling_rate':False,'input_sha256':sha(root/'input_video.mp4'),'target_sha256':sha(root/'target_video.mp4')},'identity':{}}
    m['identity']['sample_fingerprint']=compute_sample_fingerprint(m)
    (root/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return m

def validate(root,commit,expected=None):
    m=validate_sample_directory(root,expected_commit=commit)
    m=json.loads((root/'metadata.json').read_text())
    if m['task']!={'id':TASK_ID,'name':TASK_NAME,'modality':'rv2v'} or m['optional']['input_camera']==m['optional']['target_camera']:raise ValueError('Task/pair identity differs')
    if expected is not None and (m['sample_id'],m['source']['sample_id'],m['optional']['input_camera'],m['optional']['target_camera'])!=expected:raise ValueError('Resume pair differs')
    if (root/'prompt.txt').read_text()!=PROMPT:raise ValueError('Prompt differs')
    ds={role:decoded(root/(role+'_video.mp4')) for role in ('input','target')}
    for role,frames in ds.items():
        d=m['media'][role]
        if len(frames)!=d['num_frames'] or frames[0].shape!=(d['height'],d['width'],3) or sha(root/(role+'_video.mp4'))!=m['optional'][role+'_sha256']:raise ValueError('Payload identity differs')
    if len(ds['input'])!=len(ds['target']) or not np.array_equal(np.asarray(Image.open(root/REFERENCE)),ds['target'][0]):raise ValueError('Reference or temporal alignment differs')
    return m
