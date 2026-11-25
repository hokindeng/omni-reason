"""Standard CUDA deployment reference, using installed Model components."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['standard'], default='standard')
    parser.add_argument('--cases', nargs='+', required=True)
    parser.add_argument('--warm', type=int, required=True)
    args = parser.parse_args()
    import torch
    from omni_reason import OmniReasonTransformer, OmniReasonScheduler
    from omni_reason._vendor.reason.data.packing import PackedBatch
    from omni_reason._vendor.reason.inference.pipeline import generate

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch._dynamo.config.recompile_limit = 128
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, mode=args.mode, warm_repetitions=args.warm,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), device_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                  settings=dict(steps=50, cfg=1.5, seed=42, precision='bfloat16', height=256, width=448),
                  timing='CUDA synchronized candidate construction plus generate(vae=None), matching E.2 timer boundaries',
                  loading_seconds=None, inputs={}, rows=[])
    write(args.output/'report.json', report)
    start = time.monotonic()
    model = OmniReasonTransformer.from_pretrained(args.assets/'transformer', torch_dtype=torch.bfloat16,
                                                  local_files_only=True).to('cuda').eval().requires_grad_(False)
    scheduler = OmniReasonScheduler.from_pretrained(args.assets/'scheduler', local_files_only=True)
    torch.cuda.synchronize()
    report['loading_seconds'] = time.monotonic()-start
    write(args.output/'report.json', report)
    with torch.inference_mode():
        for case in args.cases:
            prepared = args.prepared/case
            receipt = json.loads((prepared/'receipt.json').read_text())
            assert hashlib.sha256((prepared/'batch.pt').read_bytes()).hexdigest() == receipt['batch_sha256']
            data = torch.load(prepared/'batch.pt', map_location='cpu', weights_only=True)
            batch = PackedBatch(**data['batch'])
            shape = tuple(data['shape'])
            report['inputs'][case] = dict(receipt=receipt, shape=shape,
                                          tensors={k:dict(shape=list(v.shape), dtype=str(v.dtype), sha256=digest(v))
                                                   for k,v in vars(batch).items() if isinstance(v,torch.Tensor)})
            for key, value in vars(batch).items():
                if isinstance(value, torch.Tensor):
                    setattr(batch, key, value.to('cuda', dtype=torch.bfloat16 if key in ('tokens','context') else value.dtype))
            expected = None
            for repeat in range(args.warm+1):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_epoch = time.time()
                start = time.monotonic()
                candidate = model
                latent, _ = generate(candidate, None, batch, shape, steps=50, cfg_scale=1.5,
                                     seed=42, scheduler=scheduler)
                torch.cuda.synchronize()
                seconds = time.monotonic()-start
                finish_epoch = time.time()
                peak = torch.cuda.max_memory_allocated()
                latent = latent.detach().cpu()
                assert torch.isfinite(latent).all()
                sha = digest(latent)
                if expected is None:
                    expected = sha
                row = dict(case=case, repeat=repeat, warm=repeat>0, seconds=seconds,
                           started_at_epoch=start_epoch, finished_at_epoch=finish_epoch,
                           latent_sha256=sha, repeat_exact=sha==expected, peak_allocated_bytes=peak)
                assert row['repeat_exact'], row
                torch.save(latent, args.output/f'{case}-{repeat}-latent.pt')
                report['rows'].append(row)
                write(args.output/'report.json', report)
                print(json.dumps(row), flush=True)
                del latent, candidate
            del batch
    report['complete'] = True
    write(args.output/'report.json', report)


if __name__ == '__main__':
    main()
