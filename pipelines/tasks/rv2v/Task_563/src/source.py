"""Source-native CameraClone pairing; all processing is performed on the EC2 worker."""
import csv,hashlib,json,re,sqlite3
from pathlib import Path

TASK_ID='Task_563'
TASK_NAME='reference_guided_camera_motion_transfer'
REV='80fd475dd0409076a74170837a370e88f332e5e9'
RAW='s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/CameraClone-Dataset/'+REV+'/'
PROMPT=('Recreate the scene and action in the input video using the camera movement shown in the reference video. '
        'Preserve the input scene, subjects, appearance, and action timing; change only the camera viewpoint and motion. '
        'For regions newly revealed by the camera motion that are not visible in the input video, infer and complete plausible content consistent with the observed scene, geometry, appearance, and temporal continuity. '
        'Do not transfer the reference scene or its subjects.\n')
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'source_manifests/raw-ingestion.json'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def inventory():
 data=json.loads(MANIFEST.read_text());assert data['revision']==REV and data['status']=='VERIFIED'
 return {x['key'].rsplit('/',1)[-1]:x for x in data['objects']}
def path_info(value):
 p=value.removeprefix('./')
 m=re.fullmatch(r'data/(\d+)/traj_(\d+)_(\d+)/scene(\d+)_(\d+)\.mp4',p)
 if not m or m[3]!=m[5]:raise ValueError('invalid source member '+value)
 return p,m.groups()
def pairing(row):
 t,tg=path_info(row['video_path']);c,cg=path_info(row['content_video_path']);r,rg=path_info(row['ref_video_path'])
 if not (tg[:3]==rg[:3] and tg[0]==cg[0] and tg[1]==cg[1] and tg[3]==cg[3] and tg[2]!=cg[2] and tg[3]!=rg[3]):raise ValueError('source pairing relationship failed')
 return c,r,t,tg[0]
def build_index(csv_path,db_path):
 expected=inventory()['CamCloneDataset.csv']['sha256']
 if sha(csv_path)!=expected:raise ValueError('CSV source hash mismatch')
 db_path=Path(db_path)
 if db_path.exists():
  db=sqlite3.connect(db_path);meta=dict(db.execute('select key,value from meta'))
  if meta.get('csv_sha256')!=expected or meta.get('complete')!='true':raise ValueError('unsealed or mismatched index')
  return db
 db_path.parent.mkdir(parents=True,exist_ok=True)
 db=sqlite3.connect(db_path)
 db.executescript('create table candidates(id integer primary key,csv_row integer,content text,reference text,target text,batch text,unique(content,reference,target));create table meta(key text primary key,value text);')
 count=duplicates=0
 try:
  with Path(csv_path).open(newline='') as f:
   for rownum,row in enumerate(csv.DictReader(f)):
    c,r,t,b=pairing(row)
    cursor=db.execute('insert or ignore into candidates values(?,?,?,?,?,?)',(count,rownum,c,r,t,b))
    if cursor.rowcount:count+=1
    else:duplicates+=1
  meta={'csv_sha256':expected,'revision':REV,'complete':'true','rows':str(count+duplicates),'candidates':str(count),'duplicate_triples':str(duplicates),'ordering':'first occurrence in source CSV, zero-based canonical index'}
  db.executemany('insert into meta values(?,?)',meta.items());db.commit()
 except Exception:
  db.rollback();db.close();raise
 return db
def select(db,indices=None,limit=None):
 db.row_factory=sqlite3.Row
 if indices is not None:
  if len(indices)!=len(set(indices)) or any(x<0 for x in indices):raise ValueError('invalid selection')
  rows=[db.execute('select * from candidates where id=?',(x,)).fetchone() for x in sorted(indices)]
  if any(x is None for x in rows):raise ValueError('unknown candidate')
 else:
  if limit is None or limit<1:raise ValueError('positive limit or explicit indices required')
  rows=db.execute('select * from candidates order by id limit ?',(limit,)).fetchall()
 return [dict(x) for x in rows]
def candidate_identity(row):
 return hashlib.sha256(canonical({k:row[k] for k in ['content','reference','target']}).encode()).hexdigest()
