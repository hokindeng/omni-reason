# Run Omni-Reason-1 on Ascend NPU (A3, experimental)

This is an initial two-card Ascend A3 bring-up of the native Omni-Reason-1
pipeline. It is not yet a complete or performance-tuned NPU backend. The
implementation was tested with 2 × Ascend 910B3 (64 GiB); the Gemma3 text
encoder and the VideoDiT are placed on the two NPUs, while the connectors and
the original fp32 VAE remain on CPU.

The CPU VAE is a deliberate workaround for a 3D-convolution problem on the
tested driver/CANN stack, described below. Use this path only if that tradeoff
is acceptable, and re-check the VAE on a newer Ascend environment.

## Tested environment

- 2 × Ascend 910B3, 64 GiB each
- Driver 24.1.0.3; CANN 9.0.0
- Python 3.10.12
- torch 2.10.0+cpu, torch_npu 2.10.0.post4
- diffusers 0.36.0, transformers 4.57.6
- Model: Omni-Reason-1 (13B video-to-video components)

The released components are used without re-training. Newer drivers/CANN may
fix some of the limitations below; they were not available for this test.

## Prepare

Use the model components and example inputs described in
[the model README](README.md). The runner reads `examples.json` from the model
directory, so point `--model-dir` at the directory containing the downloaded
components.

```bash
# Example: expose two A3 NPUs as logical npu:0 and npu:1
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONPATH="$PWD/model:$PYTHONPATH"

python model/npu_runner.py \
  --model-dir /path/to/Omni-Reason-1 \
  --example robot \
  --tag a3-npu \
  --steps 50 --frames 25 --height 256 --width 448 \
  --guidance 1.5 --seed 42 --optimization reuse \
  --warm
```

The runner writes `npu_runs/a3-npu-cold/` and `npu_runs/a3-npu-warm/` plus
`npu_runs/a3-npu-timings.json`. On the tested host, the 25-frame cold/warm
outputs were finite, non-black, and bit-identical for the same seed.

The text encoder uses eager attention and the DiT uses the additive-mask SDPA
path included in this change. The runner places the two models explicitly; it
does not use the CUDA offload path.

## Tested result

Settings: 25 frames, 448×256, 50 sampling steps, CFG 1.5, seed 42,
`optimization=reuse`.

| Request | Prepare | Generate | Total |
| --- | ---: | ---: | ---: |
| Cold | 58.44 s | 53.45 s | **111.89 s** |
| Warm (prompt cache) | 20.61 s | 52.60 s | **73.21 s** |

Peak NPU memory was 22.94 GiB on the text-encoder card and 24.99 GiB on the
DiT card. CPU VAE encode/decode took about 19.8 s / 20.3 s and connector
refinement about 27.8 s; these CPU stages dominate the latency. The 50-step DiT
sampling itself was about 33 s.

## Known limitations

- **3D-conv VAE on NPU:** on this host, a plain
  `torch.nn.Conv3d(48, 128, kernel_size=3, padding=1)` with a random
  `(1, 48, 25, 64, 112)` input produced an all-zero output for fp32 and bf16,
  while a smaller `(1, 48, 9, 16, 16)` input gave nonzero values. The model's
  VAE conv path shows the same issue and the NPU decoder returned zeros even
  for a correct CPU latent. The VAE therefore stays on CPU in this path.
- **SDPA masks:** on the tested stack, SDPA with no mask or a boolean mask
  failed (507057/507015), while an additive mask works. The DiT path in
  `attention.py` materialises boolean/bounds masks as additive masks on NPU;
  Gemma3 uses eager attention.
- The two cards are required for this tested placement. A single-card or
  offload configuration was not tested.
- This path does not implement NPU-specific kernels or a VAE fix; those remain
  follow-up work.

Discussion and current status: <https://github.com/hokindeng/omni-reason/issues/6>.
