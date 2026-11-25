"""Atomic sample publication with process locking and strict resume."""
import contextlib
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def clean_commit(repository):
    commit=subprocess.check_output(['git','-C',str(repository),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(repository),'status','--porcelain'],text=True).strip():raise ValueError('Formal generation requires a clean exact commit')
    return commit

@contextlib.contextmanager
def output_lock(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if root.is_symlink():raise ValueError('Symlink output root')
    with (root.parent/('.'+root.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def publish(root,sample_id,builder,validator,resume=False):
    target=root/sample_id
    if target.is_symlink():raise ValueError('Symlink canonical sample')
    if target.exists():
        if not resume:raise FileExistsError('Canonical sample exists; use verified resume')
        validator(target);return 'verified-existing'
    temp=Path(tempfile.mkdtemp(prefix='.'+sample_id+'-',dir=root.parent))
    try:
        builder(temp)
        # Validator checks canonical directory basename as well as content.
        staged=temp/sample_id; staged.mkdir()
        for p in list(temp.iterdir()):
            if p!=staged:shutil.move(str(p),str(staged/p.name))
        validator(staged)
        if target.exists():raise FileExistsError('Concurrent canonical collision')
        os.rename(staged,target)
        return 'created'
    finally:shutil.rmtree(temp)
