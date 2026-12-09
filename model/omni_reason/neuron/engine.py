"""Persistent, model-owned Trainium sampling and CPU conditioning processes."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time

from .runner import validate_case, write_json
from .topology import ChipLease, chip_ids, environment, topology


def timeout(name, default):
    """Seconds from an OMNI_NEURON_*_TIMEOUT override, read when each wait starts."""
    value=float(os.environ.get(name,default))
    if not value>0:raise ValueError(f'{name} must be a positive number of seconds')
    return value


class Engine:
    def __init__(self, assets, root, *, chips='0', decode_threads=6, cache=None, export=False, optimization='reuse'):
        self.assets=Path(assets).resolve();self.root=Path(root).resolve()
        self.ids=chip_ids(chips);self.decode_threads=decode_threads
        self.root.mkdir(parents=True,exist_ok=True)
        self.home=self.root/('session-'+secrets.token_hex(8));self.home.mkdir(mode=0o700)
        self.control=self.home/'sampling';self.condition_control=self.home/'conditioning'
        for path in (self.control,self.condition_control):
            for child in ('commands','results'):(path/child).mkdir(parents=True)
        (self.home/'jobs').mkdir()
        self.cache=Path(cache or self.root/'neuron-cache').resolve()
        self.env=environment(self.ids,decode_threads,self.cache)
        if optimization not in ('reuse','fast'):raise ValueError('optimization must be reuse or fast')
        self.env['OMNI_NEURON_OPTIMIZATION']=optimization
        # A training export (export.json) is verified against its own receipt; its
        # frozen components must still match the release pins (trained_model_files).
        self.export=bool(export) or (self.assets/'export.json').is_file()
        self.lease=ChipLease(self.ids)
        self.process=self.prepare_process=None
        self.log=self.condition_log=None;self.number=0
        self.request_lock=threading.Lock()

    def start(self):
        if self.process is not None:raise RuntimeError('Create a new Engine for a new process session')
        if sys.platform!='linux' or not all(Path(f'/dev/neuron{i}').is_char_device() for i in self.ids):
            raise RuntimeError('Run on a Linux Trainium2 host with the assigned Neuron devices')
        if importlib.util.find_spec('omni_reason.parallel') is None:
            raise RuntimeError('Install the complete omni-reason package for shared parallel helpers')
        self.lease.acquire()
        try:
            from omni_reason.assets import model_files,prepare_assets,resource,trained_model_files
            # Verify the assets before any device process loads them.
            if self.export:
                trained_model_files(self.assets)
            else:
                prepare_assets(self.assets,model_files(),resource('weights.json')['hf_runtime_commit'],
                               offline=True,verification_cache=self.cache/'assets.json')
            self.log=(self.home/'sampler.log').open('x')
            count=topology(self.env)['ranks']
            self.process=subprocess.Popen([sys.executable,'-m','torch.distributed.run','--standalone',
                f'--nproc_per_node={count}','--module','omni_reason.neuron.resident',
                '--assets',str(self.assets),'--control',str(self.control)],
                env=self.env,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
            self.wait(self.control/'ready.json',timeout('OMNI_NEURON_START_TIMEOUT',3600))
            self.condition_log=(self.home/'conditioning.log').open('x')
            env=dict(self.env,TORCH_DEVICE_BACKEND_AUTOLOAD='0')
            self.prepare_process=subprocess.Popen([sys.executable,'-m','omni_reason.neuron.conditioning',
                '--assets',str(self.assets),'--control',str(self.condition_control)],env=env,
                stdout=self.condition_log,stderr=subprocess.STDOUT,start_new_session=True)
            self.wait(self.condition_control/'ready.json',timeout('OMNI_NEURON_CONDITION_TIMEOUT',900),
                      check_conditioner=True)
        except BaseException:
            self.close();raise
        return self

    def check_health(self, *, check_conditioner=True):
        """Check live child processes; old readiness/result files are insufficient."""
        if not self.process or self.process.poll() is not None:
            raise RuntimeError(f'Trainium sampler exited; see {self.home}/sampler.log')
        if check_conditioner and (not self.prepare_process or self.prepare_process.poll() is not None):
            raise RuntimeError(f'CPU conditioning exited; see {self.home}/conditioning.log')

    def wait(self,path,timeout,check_conditioner=False,on_progress=None,progress_file=None):
        deadline=time.monotonic()+timeout;last=None
        while True:
            self.check_health(check_conditioner=check_conditioner)
            if path.exists():return json.loads(path.read_text())
            if time.monotonic()>deadline:raise TimeoutError('Trainium request timed out; logs retained')
            if on_progress and progress_file and progress_file.exists():
                current=json.loads(progress_file.read_text())
                if current!=last:on_progress(current);last=current
            time.sleep(.1)

    def run(self,case,on_progress=None):
        if not self.request_lock.acquire(blocking=False):
            raise RuntimeError('One request at a time per Engine; use independent workers for concurrency')
        try:return self._run(case,on_progress)
        finally:self.request_lock.release()

    def _run(self,case,on_progress=None):
        self.check_health()
        condition_limit=timeout('OMNI_NEURON_CONDITION_TIMEOUT',900)
        request_limit=timeout('OMNI_NEURON_REQUEST_TIMEOUT',3600)
        case=dict(case,id='task');validate_case(case,json.loads((self.assets/'model_index.json').read_text()))
        self.number+=1;work=self.home/'jobs'/f'{self.number:08d}';work.mkdir(mode=0o700)
        write_json(work/'cases.json',[case]);started=time.monotonic()
        if on_progress:on_progress({'phase':'preparing'})
        write_json(self.condition_control/'commands'/f'{self.number:08d}.json',{'work':str(work)})
        prepared=self.wait(self.condition_control/'results'/f'{self.number:08d}.json',condition_limit,
                           check_conditioner=True)
        if not prepared.get('ok'):raise ValueError('Request rejected during conditioning: '+prepared.get('error','unknown error'))
        prepare_seconds=time.monotonic()-started
        if on_progress:on_progress({'phase':'generating','step':0,'total':case['steps']})
        write_json(self.control/'commands'/f'{self.number:08d}.json',{'work':str(work)})
        self.wait(self.control/'results'/f'{self.number:08d}.json',request_limit,
                  check_conditioner=True,on_progress=on_progress,
                  progress_file=work/'progress.json')
        output=work/'outputs/task/sample.mp4';receipt=work/'outputs/task/receipt.json'
        result=json.loads(receipt.read_text())
        with output.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=result['output_sha256']:raise RuntimeError('Output hash changed')
        write_json(work/'engine-receipt.json',{'prepare_process_seconds':prepare_seconds,
            'processing_seconds':time.monotonic()-started,'sampler_pid':self.process.pid,
            'conditioner_pid':self.prepare_process.pid,'receipt':str(receipt),'output_sha256':actual,
            'chip_ids':self.ids,'topology':topology(self.env)})
        return {'result':str(output),'receipt':str(receipt),'engine_receipt':str(work/'engine-receipt.json')}

    def close(self):
        for process in (self.prepare_process,self.process):
            if process and process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait(timeout=15)
        self.lease.close()
        for stream in (self.log,self.condition_log):
            if stream and not stream.closed:stream.close()

    def __enter__(self):return self.start()
    def __exit__(self,*_):self.close()

