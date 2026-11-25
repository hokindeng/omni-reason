"""Own one trainer process; stop requests await an actual full-save receipt."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
from .common import read,write_json
from .config import RuntimeConfig
from .control import submit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--heartbeat-seconds',type=float,default=2)
    p.add_argument('trainer',nargs=argparse.REMAINDER)
    a=p.parse_args();command=a.trainer[1:] if a.trainer and a.trainer[0]=='--' else a.trainer
    if not command:p.error('Specify the trainer command after --')
    run=Path(a.run);bundle=read(run/'bundle.json');cfg=RuntimeConfig.load(bundle['inputs']['runtime']['path'])
    stopping=False;request=None
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    if cfg.safety.heartbeat_path:
        write_json(cfg.safety.heartbeat_path,dict(time=time.time(),status='starting'),replace=True)
    process_group=dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else dict(start_new_session=True)
    process=subprocess.Popen(command,shell=False,**process_group)
    while process.poll() is None:
        if cfg.safety.heartbeat_path:
            write_json(cfg.safety.heartbeat_path,dict(time=time.time(),pid=process.pid,status='stop_requested' if stopping else 'running'),replace=True)
        if stopping and request is None:
            request=submit(run,'save-stop')
            print('Graceful stop requested; waiting for a complete full-state receipt.',flush=True)
        time.sleep(a.heartbeat_seconds)
    if request:
        receipt=run/'control/receipts'/f"{request['id']}.json"
        if not receipt.exists() or read(receipt)['status']!='complete':
            raise RuntimeError('Trainer exited without acknowledging the requested full save')
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__=='__main__':main()

