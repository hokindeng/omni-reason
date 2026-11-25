"""Run the real training loop across a cold process restart on a tiny CPU model."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import torch
import yaml
from omni_reason_training.engine.entry import prepare
from omni_reason_training.engine.control import submit


class ColdRecovery(unittest.TestCase):
    def test_complete_state_matches_uninterrupted_training(self):
        torch.set_num_threads(1)
        torch.manual_seed(731)
        with tempfile.TemporaryDirectory(prefix='omni-training-recovery-') as tmp:
            root=Path(tmp);data=root/'inputs';data.mkdir();rows=[]
            for j in range(8):
                target=f'target-{j}.pt';source=f'source-{j}.pt';text=f'text-{j}.pt'
                torch.save(torch.randn(16,3,4,4),data/target)
                torch.save(torch.randn(16,3,4,4),data/source)
                torch.save(dict(video_prompt_embeds=torch.randn(5,64),prompt_attention_mask=torch.ones(5),text_format='connector'),data/text)
                rows.append(dict(id=f'fixture-{j}',task_family='fixture',video_path=target,text_path=text,sources=[dict(path=source,alignment='aligned')]))
            manifest=data/'train.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            cfg=dict(experiment_name='cold-resume',device='cpu',
                model=dict(dim=64,layers=2,heads=4,head_dim=16,in_channels=16,out_channels=16,caption_dim=64,text_refine='none'),
                data=dict(data_root=str(data),train_manifest=str(manifest),num_workers=0),
                parallel=dict(tp=1,sp=1,fsdp=1,compile=False),
                training=dict(dtype='float32',lr=0.001,warmup_steps=2,max_steps=6,batch_size=1,grad_accum=2,
                    save_every=0,log_every=1,gradient_checkpointing=False,text_dropout_p=0.2,seed=48,
                    per_task_sample_weight={'fixture':1.0},optimizer_mode='flat'))
            runtime=dict(checkpoint=dict(full_every=2,final_full=True,full_includes_weights=True),
                diagnostics=dict(projection_every=0,group_at_start=False,group_at_end=False,group_every_updates=0,drift_every=0,terminal_capture_attempts=0),
                selective_fsdp_pack=False,tp_replica_sync=False)
            config=root/'train.yaml';config.write_text(yaml.safe_dump(cfg))
            control=root/'runtime.json';control.write_text(json.dumps(runtime))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            def launch(folder,session,checkpoint=None,expected_error=None):
                args=[sys.executable,'-m','omni_reason_training.worker','--run',str(folder),'--session',session]
                if checkpoint:args+=['--checkpoint',str(checkpoint)]
                process=subprocess.run(args,env=env,capture_output=True,text=True,timeout=120)
                output=process.stdout[-2000:]+process.stderr[-4000:]
                if expected_error:
                    self.assertNotEqual(process.returncode,0,output)
                    self.assertIn(expected_error,output)
                else:
                    self.assertEqual(process.returncode,0,output)
            for leg in ('continuous','interrupted'):
                folder=root/leg
                prepare(folder,config,control)
                if leg=='interrupted':submit(folder,'save-stop',2,'acceptance-stop')
                launch(folder,'first')
                if leg=='interrupted':
                    receipt=json.loads((folder/'control/receipts/acceptance-stop.json').read_text())
                    self.assertEqual(receipt['completed_attempt'],2)
                    self.assertFalse((folder/'full-state/step-000000006').exists())
                    launch(folder,'resumed',folder/'full-state/step-000000002')
            def state(leg,step):
                full=root/leg/'full-state'/f'step-{step:09d}'
                receipt=json.loads((full/'complete.json').read_text())
                self.assertEqual(receipt['updates'],step)
                for record in receipt['ranks']:
                    self.assertEqual(hashlib.sha256((full/record['file']).read_bytes()).hexdigest(),record['sha256'])
                return torch.load(full/'rank-00000.pt',map_location='cpu',weights_only=True)
            a,b=state('continuous',6),state('interrupted',6)
            def equal(x,y,path):
                if isinstance(x,torch.Tensor):
                    self.assertEqual(x.dtype,y.dtype,path)
                    self.assertTrue(torch.equal(x,y),path)
                elif isinstance(x,dict):
                    self.assertEqual(x.keys(),y.keys(),path)
                    for key in x:equal(x[key],y[key],path+'/'+str(key))
                elif isinstance(x,(list,tuple)):
                    self.assertEqual(type(x),type(y),path);self.assertEqual(len(x),len(y),path)
                    for i,(p,q) in enumerate(zip(x,y)):equal(p,q,path+'/'+str(i))
                else:self.assertEqual(x,y,path)
            for field in ('model','opt','sched','all_rng','sampler','runtime','runtime_diagnostics','recovery','step','nan_skips','spike_skips'):
                equal(a[field],b[field],field)
            early=state('continuous',2)
            self.assertTrue(any(not torch.equal(a['model'][key],early['model'][key]) for key in a['model']))
            # A configuration mutation must fail before restarting an accepted run.
            config.write_text(config.read_text()+'\n# changed after preparation\n')
            launch(root/'interrupted','changed',root/'interrupted/full-state/step-000000002',
                   expected_error='Prepared input changed: train_config')


if __name__=='__main__':unittest.main()
