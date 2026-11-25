"""Byte-preserving native RV2V generation with deterministic, checked replay."""
import json,os,shutil,subprocess,tempfile
from fractions import Fraction
from pathlib import Path
from core.base import compute_sample_fingerprint,validate_sample_directory
from src.source import TASK_ID,TASK_NAME,RAW,REV,PROMPT,MANIFEST,sha,canonical,candidate_identity

def probe(path):
 cmd=['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames,codec_name,codec_tag_string:frame=best_effort_timestamp_time','-show_frames','-of','json',str(path)]
 d=json.loads(subprocess.check_output(cmd));s=d['streams'][0];fps=Fraction(s['avg_frame_rate'])
 props={'width':int(s['width']),'height':int(s['height']),'fps':float(fps),'num_frames':int(s['nb_read_frames'])}
 timestamps=[f['best_effort_timestamp_time'] for f in d['frames']]
 if len(timestamps)!=props['num_frames']:raise ValueError('missing frame timestamps')
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-map','0:v:0','-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 return props,timestamps,{'codec':s['codec_name'],'codec_tag':s.get('codec_tag_string')}
def load_cache(lock):
 d=json.loads(Path(lock).read_text())
 if d['revision']!=REV or d['source_inventory_sha256']!=sha(MANIFEST):raise ValueError('cache source binding mismatch')
 return d['members']
def generate(row,native,cache_lock,out_root,commit):
 members=load_cache(cache_lock);native=Path(native);sources={role:native/row[key] for role,key in [('input','content'),('reference','reference'),('target','target')]}
 properties={};times={};codecs={};hashes={}
 for role,path in sources.items():
  name=row[{'input':'content','reference':'reference','target':'target'}[role]];record=members[name]
  if path.is_symlink() or path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:raise ValueError('native member hash mismatch: '+name)
  hashes[role]=record['sha256'];properties[role],times[role],codecs[role]=probe(path)
 if times['input']!=times['target'] or times['reference']!=times['target']:raise ValueError('source-native temporal alignment failed; investigate before generation')
 sid=f'{TASK_ID}_{TASK_NAME}_{row["id"]:09d}';dest=Path(out_root)/sid
 ref={'path':'reference/camera_motion.mp4','mime_type':'video/mp4','bytes':sources['reference'].stat().st_size,'sha256':hashes['reference'],'properties':properties['reference']}
 m={'schema_version':'1.0','sample_id':sid,'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'rv2v'},'source':{'dataset':'KlingTeam/CameraClone-Dataset','split':'unspecified','sample_id':candidate_identity(row),'uri':RAW+'CamCloneDataset.csv'},'media':{role:{'file':role+'_video.mp4',**properties[role]} for role in ['input','target']},'reference':{'directory':'reference','assets':[ref]},'pipeline':{'name':TASK_NAME,'version':'0.1.1','commit':commit},'optional':{'source_revision':REV,'source_inventory_sha256':sha(MANIFEST),'source_csv_row_zero_based':row['csv_row'],'source_paths':{k:row[k] for k in ['content','reference','target']},'source_sha256':hashes,'source_batch':row['batch'],'transformation':'none; byte-identical complete native videos','pairing':'same content scene/action; target and reference share trajectory; content camera differs','prompt_sha256':__import__('hashlib').sha256(PROMPT.encode()).hexdigest()},'identity':{}}
 m['identity']['sample_fingerprint']=compute_sample_fingerprint(m)
 mapping={'input_video.mp4':'input','target_video.mp4':'target','reference/camera_motion.mp4':'reference'}
 if dest.exists():
  validate_sample_directory(dest,expected_commit=commit)
  if json.loads((dest/'metadata.json').read_text())!=m or (dest/'prompt.txt').read_text()!=PROMPT:raise ValueError('existing sample identity/prompt mismatch')
  if any(sha(dest/name)!=hashes[role] for name,role in mapping.items()):raise ValueError('existing media changed; refusing overwrite')
  return {'sample_id':sid,'candidate_id':row['id'],'status':'skipped','codecs':codecs}
 dest.parent.mkdir(parents=True,exist_ok=True)
 staging=Path(tempfile.mkdtemp(prefix='.pending-',dir=dest.parent));unit=staging/sid;unit.mkdir();(unit/'reference').mkdir()
 try:
  for name,role in mapping.items():shutil.copyfile(sources[role],unit/name)
  (unit/'prompt.txt').write_text(PROMPT);(unit/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
  validate_sample_directory(unit,expected_commit=commit)
  # Linux renameat2(RENAME_NOREPLACE) prevents a concurrent writer from being overwritten.
  import ctypes
  libc=ctypes.CDLL(None,use_errno=True)
  if libc.renameat2(-100,os.fsencode(unit),-100,os.fsencode(dest),1)!=0:raise OSError(ctypes.get_errno(),'atomic no-overwrite rename failed')
 finally:
  if staging.exists():shutil.rmtree(staging)
 return {'sample_id':sid,'candidate_id':row['id'],'status':'created','codecs':codecs}
