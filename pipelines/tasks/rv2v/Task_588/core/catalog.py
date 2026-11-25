"""Verify frozen candidate and source catalog identities before generation."""
from pathlib import Path
import json,hashlib,re

def load_catalog(root):
 root=Path(root);freeze=json.loads((root/'freeze.json').read_text());docs={}
 if freeze.get('schema')!='task588-source-freeze/1':raise ValueError('unsupported source freeze')
 for name,digest in freeze['files'].items():
  if Path(name).name!=name:raise ValueError('unsafe freeze filename')
  b=(root/name).read_bytes()
  if hashlib.sha256(b).hexdigest()!=digest:raise ValueError('frozen source identity drift: '+name)
  docs[name]=json.loads(b)
 rows=docs['candidates.json'];selection=docs['selection.json']['ordinals'];inventory=docs['source-inventory.json']
 if len(rows)!=freeze['candidate_count'] or [r['ordinal'] for r in rows]!=list(range(len(rows))):raise ValueError('candidate ordinal/count drift')
 keys=[(r['trajectory'],r['start_frame']) for r in rows]
 if len(set(keys))!=len(keys):raise ValueError('duplicate candidate')
 for r in rows:
  if r['trajectory'] not in inventory['records'] or r['start_frame']<0:raise ValueError('unknown source or invalid frame')
  env=r['trajectory'].split('/')[0];split='test' if int(hashlib.sha256(env.encode()).hexdigest()[:8],16)%5==0 else 'train'
  if r['split']!=split:raise ValueError('environment split drift')
 if len(set(selection))!=len(selection) or any(i<0 or i>=len(rows) for i in selection):raise ValueError('bad validation selection')
 if {rows[i]['split'] for i in selection}!={'train','test'}:raise ValueError('validation split coverage missing')
 return freeze,inventory,rows,selection

def selected_rows(rows,selection,full=False,num_samples=None):
 chosen=rows if full else [rows[i]for i in selection]
 if num_samples is not None:
  if not isinstance(num_samples,int)or num_samples<1 or num_samples>len(chosen):raise ValueError('invalid sample count')
  chosen=chosen[:num_samples]
 return chosen
