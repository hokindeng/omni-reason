"""Verify an extracted Git archive against the actual hashed Git commit object.

No git executable or unverifiable claimed-clean flag is required. Every file,
executable bit and tree entry participates; extra files fail the tree digest.
"""
import hashlib, os, stat
from pathlib import Path
def git_object(kind, payload):
    return hashlib.sha1(kind.encode()+b" "+str(len(payload)).encode()+b"\0"+payload).digest()
def tree_hash(root):
    entries=[]
    for p in root.iterdir():
        info=p.lstat()
        if stat.S_ISDIR(info.st_mode):
            mode=b"40000";digest=tree_hash(p);sort_key=p.name.encode()+b"/"
        elif stat.S_ISREG(info.st_mode):
            mode=b"100755" if info.st_mode&0o111 else b"100644"
            digest=git_object("blob",p.read_bytes());sort_key=p.name.encode()
        elif stat.S_ISLNK(info.st_mode):
            mode=b"120000";digest=git_object("blob",os.readlink(p).encode());sort_key=p.name.encode()
        else: raise ValueError("unsupported archive entry: "+str(p))
        entries.append((sort_key,mode+b" "+p.name.encode()+b"\0"+digest))
    return git_object("tree",b"".join(v for _,v in sorted(entries)))
def verify_archive(root, commit, proof):
    payload=Path(proof).read_bytes()
    if git_object("commit",payload).hex()!=commit:
        raise ValueError("commit object SHA-1 mismatch")
    first=payload.splitlines()[0]
    if not first.startswith(b"tree ") or len(first)!=45: raise ValueError("commit tree header")
    actual=tree_hash(root).hex()
    if actual!=first[5:].decode():
        raise ValueError("archive is not a clean exact commit: tree mismatch")
    return {"commit":commit,"git_tree":actual,"clean_exact_archive":True}
