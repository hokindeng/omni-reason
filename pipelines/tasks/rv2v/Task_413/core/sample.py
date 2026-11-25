"""Create-only commit, payload integrity and logical fingerprint."""
import json, os
from pathlib import Path
from src.pipeline.config import REFERENCE_PATH
from src.pipeline.identity import canonical_digest, sha256_file
FILES=("input_video.mp4","target_video.mp4","prompt.txt","metadata.json",REFERENCE_PATH)
def fingerprint(metadata):
    return canonical_digest({k:metadata[k] for k in ("task","source","reference","optional")})
def verify_existing(path, expected):
    if path.is_symlink() or not path.is_dir(): return False
    actual={p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
    if actual != set(FILES) or any(p.is_symlink() for p in path.rglob("*")): return False
    if any((path/r).stat().st_size==0 for r in FILES): return False
    try:
        m=json.loads((path/"metadata.json").read_text())
        if m["identity"]["sample_fingerprint"]!=fingerprint(m): return False
        if m["optional"]["generation_identity"]!=expected: return False
        if any(sha256_file(path/r)!=h for r,h in m["optional"]["payload_sha256"].items()): return False
        a=m["reference"]["assets"][0]
        return a["sha256"]==sha256_file(path/REFERENCE_PATH) and a["bytes"]==(path/REFERENCE_PATH).stat().st_size
    except (ValueError,KeyError,TypeError): return False
def commit_sample(temp, destination):
    destination.mkdir()
    (destination/"reference").mkdir()
    for rel in FILES:
        os.link(temp/rel,destination/rel)
