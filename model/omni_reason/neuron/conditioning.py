"""Resident CPU encoders with a bounded, process-local instruction cache."""
from collections import OrderedDict
import json
from pathlib import Path
import time


class Conditioner:
    def __init__(self, assets, cache_size=4):
        import torch
        from transformers import GemmaTokenizerFast, Gemma3TextConfig, Gemma3TextModel
        from omni_reason.components import OmniReasonVAE, OmniReasonConnectors
        from omni_reason._vendor.reason.data.encode import GemmaTextEncoder, patch_gemma_mask_value
        if not 1 <= cache_size <= 16:
            raise ValueError('Instruction cache must contain between 1 and 16 entries')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
        self.assets=Path(assets).resolve()
        self.cache_size=cache_size
        self.cache=OrderedDict()
        patch_gemma_mask_value()
        cfg=Gemma3TextConfig.from_pretrained(str(self.assets/'text_encoder'),local_files_only=True)
        self.text=Gemma3TextModel.from_pretrained(str(self.assets/'text_encoder'),config=cfg,
            torch_dtype=torch.bfloat16,local_files_only=True).eval().requires_grad_(False)
        if len(self.text.layers)!=cfg.num_hidden_layers:
            raise RuntimeError('Gemma layer/config mismatch')
        tokenizer=GemmaTokenizerFast.from_pretrained(str(self.assets/'tokenizer'),local_files_only=True)
        self.connectors=OmniReasonConnectors.from_pretrained(str(self.assets/'connectors'),
            torch_dtype=torch.bfloat16,local_files_only=True).eval().requires_grad_(False)
        self.encoder=GemmaTextEncoder.__new__(GemmaTextEncoder)
        self.encoder.model,self.encoder.tokenizer,self.encoder.connector=self.text,tokenizer,self.connectors
        self.encoder.device,self.encoder.pad_id=torch.device('cpu'),tokenizer.pad_token_id or 0
        self.vae=OmniReasonVAE.from_pretrained(str(self.assets/'vae'),torch_dtype=torch.bfloat16,
            local_files_only=True).eval().requires_grad_(False)
        self.config=json.loads((self.assets/'model_index.json').read_text())

    def prepare(self, work):
        import torch
        from omni_reason.neuron.runner import validate_case, write_json, sha256
        from omni_reason._vendor.reason.data.encode import encode_media
        from omni_reason._vendor.reason.data.packing import AlignmentType, Condition, RoleType, build_example, collate
        work=Path(work)
        cases=json.loads((work/'cases.json').read_text())
        if len(cases)!=1:raise ValueError('One isolated request per conditioning command')
        case=cases[0];validate_case(case,self.config)
        if case['id']!='task':raise ValueError('Unexpected task identity')
        out=work/'prepared'/'task';out.mkdir(parents=True,exist_ok=False)
        started=time.monotonic();hit=case['prompt'] in self.cache
        with torch.inference_mode():
            if hit:
                encoded=self.cache.pop(case['prompt'])
            else:
                encoded=self.encoder.encode(case['prompt'])
            self.cache[case['prompt']]=encoded
            while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
            text_seconds=time.monotonic()-started
            started=time.monotonic();conditions=[]
            from omni_reason.media_plan import case_plan
            windows=case_plan(case)
            for paths,role,alignment,window in [
                (case.get('references',[]),RoleType.REF,AlignmentType.UNALIGNED,windows['reference']),
                (case['sources'],RoleType.SOURCE,AlignmentType.ALIGNED,windows['source'])]:
                for path in paths:
                    latent=encode_media(self.vae,path,window['num_frames'],[(case['height'],case['width'])],
                                        fps=case['fps'],start=window['start'])
                    conditions.append(Condition(latent,role=role,alignment=alignment))
            shape=((case['frames']-1)//8+1,case['height']//32,case['width']//32)
            cfg=self.config
            example=build_example(torch.zeros(128,*shape),conditions,
                text=encoded['video_prompt_embeds'].float(),text_mask=encoded['prompt_attention_mask'].float(),
                fps=case['fps'],null_ref=tuple(cfg.get('null_ref',(8,14))),pad_to=cfg.get('pad_to') or None,
                pad_to_buckets=cfg.get('pad_to_buckets',[1008,2704,3696]),
                ref_offset_sec=cfg.get('ref_offset_sec',2.),offset_step=cfg.get('offset_step',1.))
            batch=collate([example])
            batch.context,batch.context_mask=self.connectors.refine(batch.context,batch.context_mask)
            tensors=vars(batch)
            for key,value in tensors.items():
                if isinstance(value,torch.Tensor):
                    if not torch.isfinite(value).all():raise ValueError('Nonfinite prepared tensor: '+key)
                    tensors[key]=value.detach().cpu()
            torch.save({'batch':tensors,'shape':shape},out/'batch.pt')
        receipt=dict(case=case,text_seconds=text_seconds,text_cache_hit=hit,
            media_and_connector_seconds=time.monotonic()-started,batch_sha256=sha256(out/'batch.pt'),
            source_sha256={p:sha256(p) for p in case['sources']+case.get('references',[])})
        write_json(out/'receipt.json',receipt)
        return receipt


def main():
    import argparse
    import os
    from omni_reason.neuron.runner import write_json
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True);args=p.parse_args()
    root=args.control.resolve().parent
    model=Conditioner(args.assets)
    write_json(args.control/'ready.json',{'ready':True,'pid':os.getpid(),'cache_size':model.cache_size})
    number=1
    while True:
        path=args.control/'commands'/f'{number:08d}.json'
        while not path.exists():time.sleep(.05)
        message=json.loads(path.read_text())
        if message.get('stop'):break
        work=Path(message['work'])
        if work.is_symlink() or not work.resolve().is_relative_to(root/'jobs'):
            raise ValueError('Conditioning request outside worker jobs')
        # A rejected request is reported to the Engine; the resident encoders stay up.
        try:
            model.prepare(work.resolve())
            result={'ok':True}
        except Exception as exc:
            result={'ok':False,'error':f'{type(exc).__name__}: {exc}'}
        write_json(args.control/'results'/f'{number:08d}.json',{**result,'work':str(work),'pid':os.getpid()})
        number+=1


if __name__=='__main__':main()
