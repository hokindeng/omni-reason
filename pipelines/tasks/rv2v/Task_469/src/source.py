"""Minimal deterministic SoccerNet source adapter for Task469."""
from __future__ import annotations
import json, zipfile
from pathlib import PurePosixPath

ROLES={'player','goalkeeper','referee','other'}

def _member(z, suffix):
    hits=[n for n in z.namelist() if n.endswith(suffix)]
    if len(hits)!=1: raise ValueError(f'expected one member ending {suffix}, got {len(hits)}')
    return hits[0]

def load_labels(z, split, sequence):
    name=_member(z, f'{sequence}/Labels-GameState.json')
    d=json.loads(z.read(name)); images=sorted(d['images'], key=lambda x:x['file_name'])
    anns={}
    for a in d['annotations']:
        anns.setdefault(str(a['image_id']),[]).append(a)
    return name,d,images,anns

def rows_for_image(anns, image_id):
    rows=[]
    for a in anns.get(str(image_id),[]):
        if a.get('supercategory')!='object': continue
        attrs=a.get('attributes') or {}; role=attrs.get('role'); team=attrs.get('team')
        if role not in ROLES or team not in ('left','right',None): continue
        p=a.get('bbox_pitch') or {}; b=a.get('bbox_image') or {}
        x=p.get('x_bottom_middle'); y=p.get('y_bottom_middle')
        if x is None or y is None: continue
        if not all(isinstance(v,(int,float)) for v in (x,y)): continue
        rows.append({'role':role,'team':team,'x_pitch':float(x),'y_pitch':float(y),
                     'bbox_image':b,'track_id':str(a.get('track_id',a.get('id',''))),
                     'annotation_id':str(a.get('id',''))})
    return rows

def window(z, split, sequence, start, count=150):
    label_name,d,images,anns=load_labels(z,split,sequence)
    if start<0 or start+count>len(images): raise ValueError('window outside source sequence')
    chosen=images[start:start+count]
    frames=[]
    for im in chosen:
        file_name=im['file_name']
        hits=[n for n in z.namelist() if n.endswith(f'/{sequence}/{file_name}')]
        if not hits:
            base=file_name.split("/")[-1]
            suffix=f'{sequence}/img1/{base}'
            hits=[n for n in z.namelist() if n == suffix or n.endswith('/'+suffix)]
        if not hits:
            suffix=f'{sequence}/{file_name.split("/")[-1]}'
            hits=[n for n in z.namelist() if n == suffix or n.endswith('/'+suffix)]
        if len(hits)!=1: raise ValueError(f'image member not unique: {sequence}/{file_name}: {len(hits)}')
        frames.append({'image':im,'member':hits[0],'rows':rows_for_image(anns,im['image_id'])})
    required={(r['role'],r['team']) for f in frames for r in f['rows'] if r['role'] in ('player','goalkeeper')}
    first={(r['role'],r['team']) for r in frames[0]['rows']}
    if not {('player','left'),('player','right')}.issubset(first) or not required.issubset(first):
        raise ValueError('frame-0 team/goalkeeper Reference coverage incomplete')
    if any(not f['rows'] for f in frames): raise ValueError('empty target frame')
    return {'label_member' :label_name,'info':d.get('info',{}),'frames':frames}
