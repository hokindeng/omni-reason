#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path

def sha(p:Path)->str:
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--archive',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 files=[]
 for f in sorted(x for x in a.root.rglob('*') if x.is_file()): files.append({'path':f.relative_to(a.root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
 pairs={}
 for x in files:
  parts=x['path'].split('/')
  if len(parts)==3: pairs.setdefault('/'.join(parts[:2]),set()).add(parts[-1])
 expected={'device_calibration.json','framewise_info.jsonl'}
 bad={k:sorted(v) for k,v in pairs.items() if v!=expected}
 if bad or len(pairs)!=154 or len(files)!=309: raise ValueError({'bad_pairs':bad,'files':len(files),'recordings':len(pairs)})
 out={'schema_version':'task695-aligned-gaze-source-inventory/1','archive':{'bytes':a.archive.stat().st_size,'sha256':sha(a.archive)},'file_count':len(files),'recording_count':len(pairs),'files':files}
 out['inventory_digest']=hashlib.sha256(json.dumps(out,sort_keys=True,separators=(',',':')).encode()).hexdigest(); a.output.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({k:out[k] for k in ('inventory_digest','file_count','recording_count')},indent=2))
if __name__=='__main__': main()
