"""Real CPU Gloo idle regression; no weights, accelerator or model sampling."""
from datetime import timedelta
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from omni_reason.neuron.engine import Engine
from omni_reason.neuron.resident import commands


def idle_rank(rank, rendezvous, root, heartbeat, output):
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method='file://'+rendezvous,
                            rank=rank,world_size=2,timeout=timedelta(seconds=1))
    control=Path(root)/'sampling'
    def submit():
        time.sleep(3)
        for number in (1,2):
            (control/'commands'/f'{number:08d}.json').write_text(
                json.dumps({'work':str(Path(root)/'jobs'/str(number))}))
        (control/'commands'/'00000003.json').write_text('{"stop":true}')
    thread=None
    if rank==0:thread=threading.Thread(target=submit);thread.start()
    try:
        if heartbeat:
            seen=[number for number,work in commands(control,rank,dist,None,idle_heartbeat_seconds=.1)]
            output.put((rank,'ok',seen))
        else:
            # The prior protocol blocked rank 1 for the whole idle interval.
            value=[None]
            if rank==0:
                while not (control/'commands'/'00000001.json').exists():time.sleep(.05)
                value[0]={'work':'first'}
            dist.broadcast_object_list(value,src=0)
            output.put((rank,'unexpected_success',[]))
    except RuntimeError as exc:output.put((rank,'error',type(exc).__name__))
    finally:
        if thread:thread.join(5)
        dist.destroy_process_group()


class IdleHealth(unittest.TestCase):
    def exercise(self, heartbeat):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'sampling'/'commands').mkdir(parents=True)
            (root/'jobs').mkdir()
            context=mp.get_context('spawn');q=context.Queue()
            children=[context.Process(target=idle_rank,args=(rank,str(root/'rendezvous'),d,heartbeat,q)) for rank in (0,1)]
            try:
                for child in children:child.start()
                rows=[q.get(timeout=30) for _ in children]
                for child in children:child.join(10);self.assertEqual(child.exitcode,0)
                return rows
            finally:
                for child in children:
                    if child.is_alive():child.terminate();child.join(5)
                q.close()

    def test_old_idle_protocol_reproduces_timeout(self):
        self.assertTrue(all(row[1]=='error' for row in self.exercise(False)))

    def test_heartbeat_survives_idle_and_keeps_request_numbers(self):
        self.assertEqual(sorted(self.exercise(True)),[(0,'ok',[1,2]),(1,'ok',[1,2])])

    def engine(self):
        obj=object.__new__(Engine);obj.home=Path('/retained-session')
        obj.process=Mock();obj.process.poll.return_value=None
        obj.prepare_process=Mock();obj.prepare_process.poll.return_value=None
        return obj

    def test_both_processes_must_be_alive(self):
        for which in ('process','prepare_process'):
            with self.subTest(which=which):
                obj=self.engine();obj.check_health()
                getattr(obj,which).poll.return_value=1
                with self.assertRaises(RuntimeError):obj.check_health()
                with self.assertRaises(RuntimeError):obj._run({})

    def test_stale_ready_or_result_does_not_override_health(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ready.json';path.write_text('{"ready":true}')
            for which in ('process','prepare_process'):
                obj=self.engine();getattr(obj,which).poll.return_value=1
                with self.assertRaises(RuntimeError):obj.wait(path,1,check_conditioner=True)
            self.assertEqual(self.engine().wait(path,1,check_conditioner=True),{'ready':True})

if __name__=='__main__':unittest.main()
