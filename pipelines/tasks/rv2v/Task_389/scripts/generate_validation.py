import json,hashlib,subprocess,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT.parents[2]))
from reference.metadata_contract.core.base import compute_sample_fingerprint
META=Path(r'__OMNI_TASK389_WORKSPACE__/task389-metadata')
MEDIA=Path(r'__OMNI_TASK389_WORKSPACE__/task389-rv2v-media')
SEL=Path(r'__OMNI_TASK389_WORKSPACE__/task389-records/gatec_review_selection.json')
OUT=ROOT.parents[2]/'validation/task389-rv2v-gate-b'
OUT.mkdir(parents=True,exist_ok=True)
selection=json.loads(SEL.read_text(encoding='utf-8'))
# map source to canonical metadata sample
wanted_sources=[x['source'] for x in selection]
chosen=[]
for d in META.iterdir():
    p=d/'metadata.json'
    if not p.exists(): continue
    m=json.loads(p.read_text())
    if m.get('source',{}).get('sample_id') in wanted_sources:
        chosen.append((m['source']['sample_id'],m))
by_source={s:m for s,m in chosen}
ids=[]
for x in selection:
    m=by_source[x['source']]; ids.append(m['sample_id'])
# strong visual vocabulary, fixed byte-identical
vocab='''MOVEMENT\n- BEND/BOW\n- CROUCH/KNEEL\n- DANCE\n- FALL DOWN\n- GET UP\n- JUMP/LEAP\n- LIE/SLEEP\n- RUN/JOG\n- SIT\n- STAND\n- WALK\n\nOBJECT MANIPULATION\n- ANSWER PHONE\n- HOLDING OBJECT\n- CATCH OBJECT\n- CHOP\n- CLINK GLASS\n- CLOSE\n- COOK\n- CUT\n- DRESS/PUT ON CLOTHING\n- DRINK\n- DRIVE\n- EAT\n- ENTER\n- EXTRACT\n- HIT OBJECT\n- KICK OBJECT\n- LIFT/PICK UP\n- OPEN\n- PAINT\n- PLAY BOARD GAME\n- PLAY MUSICAL INSTRUMENT\n- PLAY WITH PETS\n- POINT TO OBJECT\n- PRESS\n- PULL OBJECT\n- PUSH OBJECT\n- PUT DOWN\n- READ\n- RIDE\n- SMOKE\n- STIR\n- TAKE A PHOTO\n- TEXT/LOOK AT CELLPHONE\n- THROW\n- TOUCHING OBJECT\n- TURN\n- WORK ON COMPUTER\n- WRITE\n\nPERSON INTERACTION\n- FIGHT/HIT PERSON\n- GIVING OBJECT\n- GRAB PERSON\n- HAND CLAP\n- HANDSHAKE\n- HAND WAVE\n- HUG\n- KICK PERSON\n- KISS\n- LIFT PERSON\n- PLAY WITH KIDS\n- PUSH PERSON\n- TAKING OBJECT\n\nDisplay only strong-visual actions. Excluded weak-visual action IDs: 37, 61, 74, 77, 79, 80.\n'''
vocab_bytes=vocab.encode(); vocab_sha=hashlib.sha256(vocab_bytes).hexdigest()
for sample_index,(x,meta_sel) in enumerate(zip(selection,ids),1):
    src, m=chosen[[s for s,_ in chosen].index(x['source'])]
    sid=m['sample_id']; srcdir=MEDIA/sid; out=OUT/sid; out.mkdir(parents=True,exist_ok=True); (out/'reference').mkdir(exist_ok=True)
    for fn in ('input_video.mp4','target_video.mp4'):
        source_file=srcdir/fn if (srcdir/fn).exists() else out/fn
        if not source_file.exists(): raise FileNotFoundError(source_file)
        if source_file.resolve()!= (out/fn).resolve(): shutil.copy2(source_file,out/fn)
    ann=m.get('optional',{}).get('frame_annotations',[])
    keyframes=[a for a in ann if a.get('official_keyframe_timestamp') is not None]
    frames=[int(a['frame_index']) for a in keyframes]; times=[round(float(a['frame_index'])/12.0,3) for a in keyframes]
    people=int(m.get('optional',{}).get('focal_person_count',2)); labels='/'.join(f'P{i}' for i in range(1,people+1))
    prompt=(f"For this 81-frame clip at 12 FPS, focal_identity_frame.png identifies the focal people as {labels}. action_vocabulary.txt defines the supported strong-visual action labels. output_layout_template.png defines the fixed target layout and display format. Update frames {frames}, corresponding to local times {times} seconds. Only at these update frames, locate the referenced focal people from the Input RGB, draw their bounding boxes, determine their visible supported actions from the Input RGB, and update the persistent right-side snapshot dashboard. Between update frames, show no bounding boxes and keep the most recent dashboard snapshot. If no supported strong-visual action is visible for a focal person, display 'NO STRONG-VISUAL LABEL'. Do not interpolate boxes, actions, or identity between update frames, and do not add people not identified in focal_identity_frame.png.")
    (out/'prompt.txt').write_text(prompt,encoding='utf-8')
    # Extract the earliest Target update frame containing every focal person,
    # then keep only its source/video canvas.  This preserves the renderer's
    # exact bbox pixels and removes the dashboard without re-rendering geometry.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        first=next(a for a in keyframes if all(any(int(b['focal_index'])==pi for b in a.get('focal_boxes',[])) for pi in range(1,people+1)))
        idx=int(first['frame_index']); framepng=Path(td)/'target-frame.png'
        subprocess.run([r'C:\Program Files (x86)\Lenovo\LegionZone\2.0.28.8182\SEGamingAI\services\editor\ffmpeg.exe','-hide_banner','-loglevel','error','-i',str(out/'target_video.mp4'),'-vf',f'select=eq(n\\,{idx})','-frames:v','1','-y',str(framepng)],check=True)
        target=Image.open(framepng).convert('RGB')
        canvas=m.get('optional',{}).get('source_canvas',{})
        cw,ch=int(canvas['width']),int(canvas['height'])
        if target.width < cw or target.height < ch:
            raise ValueError(f'{sid}: target frame smaller than source_canvas')
        target.crop((0,0,cw,ch)).save(out/'reference/focal_identity_frame.png',format='PNG',optimize=False)
    # Shared generic output-layout reference; no real people, actions, boxes,
    # timestamps, or target answers are present.
    layout=Image.new('RGB',(1280,720),(24,29,38)); ld=ImageDraw.Draw(layout)
    ld.rectangle((24,24,874,696),outline=(130,140,155),width=3); ld.text((48,42),'VIDEO AREA',fill='white')
    ld.rectangle((900,24,1256,696),fill=(37,44,56),outline=(160,170,185),width=3); ld.text((930,42),'SNAPSHOT DASHBOARD',fill='white')
    y=96
    for pi in range(1,4):
        ld.rectangle((924,y,1232,y+172),outline=(70,210,150),width=2); ld.text((944,y+14),f'P{pi}',fill='white'); ld.rectangle((944,y+48,1080,y+142),outline=(130,140,155),width=2); ld.text((1098,y+60),'ACTION',fill='white'); ld.text((1098,y+96),'+N',fill='white'); y+=190
    ld.text((48,665),'Example layout only — generic placeholders',fill=(210,215,220))
    layout.save(out/'reference/output_layout_template.png',format='PNG',optimize=False)
    (out/'reference/action_vocabulary.txt').write_bytes(vocab_bytes)
    # sanitize metadata: keep schedule and task/source, remove bbox/action identity payload from optional
    nm=json.loads(json.dumps(m))
    nm['schema_version']='1.0'
    nm['pipeline']={'name':'task389-rv2v-gate-b-validation','version':'1.0.0','commit':'24fa8265243ff899b202531d90a08e8698675370'}
    nm['task']['modality']='rv2v'
    opt=nm.get('optional',{})
    opt['frame_annotations']=[{'frame_index':int(a['frame_index']),'official_keyframe_timestamp':a.get('official_keyframe_timestamp'),'dashboard_snapshot_timestamp':a.get('dashboard_snapshot_timestamp')} for a in ann]
    opt['identity_reference_frame_index']=int(first['frame_index'])
    opt.pop('official_action_snapshots',None)
    opt.pop('annotation_sha256',None)
    nm['optional']=opt
    def ident(p,mime):
        return {'path':'reference/'+p.name,'mime_type':mime,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'properties':({'width':Image.open(p).width,'height':Image.open(p).height} if p.suffix=='.png' else {})}
    refs=[ident(out/'reference/action_vocabulary.txt','text/plain'),ident(out/'reference/focal_identity_frame.png','image/png'),ident(out/'reference/output_layout_template.png','image/png')]
    refs=sorted(refs,key=lambda x:x['path']); nm['reference']={'directory':'reference','assets':refs}
    nm={k:nm[k] for k in ('schema_version','sample_id','task','source','media','reference','pipeline','optional','identity')}
    nm['identity']['sample_fingerprint']=compute_sample_fingerprint(nm)
    (out/'metadata.json').write_text(json.dumps(nm,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(sid,frames,people)
(OUT/'vocabulary.sha256').write_text(vocab_sha+'\n')
(OUT/'selection.json').write_text(json.dumps({'samples':ids,'sources':wanted_sources},indent=2)+'\n')
