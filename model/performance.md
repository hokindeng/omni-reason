# Choose inference performance settings

**“Choose a tested execution mode with a clear timing and output-fidelity scope.”**

[Model overview](README.md) · [CUDA tutorial](cuda.md) · [Trainium tutorial](trainium.md)

First generate an answer with the defaults in your hardware guide. The options
below change execution, not the released weights. Compare task correctness as
well as speed.

| Need | Start here |
| --- | --- |
| Reuse a loaded CUDA model and recent instructions | [CUDA Python API](cuda.md#run-multiple-videos) |
| Try optional CUDA acceleration | [Computation modes](#optional-cuda-computation-modes) |
| Try optional Trainium acceleration | [Trainium prefix reuse](#optional-trainium-prefix-reuse) |
| Keep a Trainium worker loaded or assign more chips | [Trainium layouts and Engine](trainium.md#assign-chips-explicitly) |
| Recompute hardware latency, throughput and fidelity | [Paper experiment](../experiments/setup/hardware-scaling/README.md) |

## CUDA instruction reuse

<details>
<summary>How much faster are repeated requests with the same instruction?</summary>

On an RTX PRO 6000, three paired requests had median times of **40.44 s without
text reuse and 9.63 s with reuse**, about **4.20×**. Both routes kept the pipeline
loaded and used CPU model offload. Timing includes input preparation, model
placement, 50-step generation, decoding and MP4 writing. Settings were 25 frames,
448 × 256, CFG 1.5 and seed 42, with 64 GiB host RAM and a 48 GiB GPU allocator budget.

The gain comes from skipping repeated text processing and transfers. Instructions
outside the cache still need encoding. The first request took 167.42 s and is excluded
from the medians. Restarting the CLI also loses the in-process cache; 4.20× is
not a promise for every input, device or execution mode.

</details>

<details>
<summary>How much faster is switching between recent tasks?</summary>

On 2026-11-16, a paired sequence alternated robot highlighting and reference-guided
colorization. The original pipeline retained only the last instruction; the
current pipeline retains four. Returning to a cached instruction with default
CPU offload gave these measured times:

| Request | Original | Four-instruction reuse |
| --- | ---: | ---: |
| Robot highlighting, 25 frames | 41.66 s | 9.64 s |
| Reference colorization, 49 frames | 60.30 s | 27.71 s |
| Robot highlighting, 97 frames | 70.33 s | 39.79 s |

Both routes used the same loaded weights. Timing includes input preparation,
placement, 50-step generation, decoding and MP4 writing; it excludes downloading
and loading the pipeline. The host had a 96 GB RTX PRO 6000 Blackwell, 128 GiB RAM
and four CPU threads. Offload used a 48 GiB allocator budget on that GPU; this is
not a new test on a physical 48 GB card. Settings were 448 × 256, BF16, CFG 1.5
and seed 42.

Resident and offload modes each ran one paired seven-request sequence. All 28
generations matched the unmodified version's raw pixels exactly. Each table cell
is one observation, not a median or latency distribution. New or evicted
instructions and a fresh CLI process do not receive this benefit. Consecutive
same-instruction reuse already existed. See the
[performance acceptance record](../tools/release/metadata/2026-11-16-model-inference.json).

</details>

## Optional CUDA computation modes

Use `--optimization fast` to reuse the clean conditioning prefix inside each
generation. For repeated work on the documented PyTorch 2.11 CUDA environment,
`--optimization compiled` also compiles transformer blocks and uses unmasked
attention where the target can attend every key:

```bash
work/model-env/bin/python model/run.py --example robot --frames 97 \
  --optimization fast --output work/robot-fast
```

The Python equivalent is `pipe(..., optimization="fast")` or
`pipe.generate_prepared(prepared, optimization="compiled")`. Each request owns
its prefix state; it is never reused across different videos or instructions.

| Mode | Behavior |
| --- | --- |
| `reuse` (default) | Shares fixed request inputs and identical work between the two CFG forwards; retains reference outputs in the verified cases |
| `reference` | Uses the original transformer computation for comparison |
| `fast` | Also skips recomputing the unconditional, step-invariant conditioning prefix |
| `compiled` | Adds kernel compilation and the validated unmasked target attention path |

Fast and compiled modes retain the weights, 50-step sampler and CFG settings.
Different matrix shapes and fused kernels change floating-point rounding, so
their pixels need not match reference mode. Inspect task correctness; use
`reference` when comparing with historical inference. These modes do not alter
the paper's recorded benchmark results.

Compiled output can also differ between resident and CPU-offload placement at
the same seed. The reference-colorization check observed this difference, while
default `reuse` remained exact; repeated compiled offload runs matched each
other. Do not use a compiled output hash as a cross-placement identity guarantee.
The fresh compiled CLI also differed from the loaded Python pipeline in that
case. Exact reproduction should use `reference` and a fixed environment.

On 2026-11-16, one RTX PRO 6000 Blackwell 96 GB gave these warm medians for model
sampling plus request setup only. Encoding, VAE decoding, file writing, loading
weights and first-shape compilation are excluded.

| Fixed example | Reference | Fast | Compiled |
| --- | ---: | ---: | ---: |
| Robot, 25 frames | 9.39 s | 7.81 s | 6.78 s |
| Reference colorization, 49 frames | 26.72 s | 19.30 s | 16.51 s |
| Robot, 97 frames | 38.36 s | 28.90 s | 24.80 s |

Each cell is the median of two warm runs after one initial run, at 448 × 256,
BF16, 50 steps, CFG 1.5 and seed 42. Compilation can make the first request
slower; the cost depends on shapes and retained compiler caches. Choose `fast`
for an initial run without compilation, and compare `compiled` for repeated
shapes. A fresh CLI loses in-memory state; these timings are not end-to-end
latency promises. Resident mode needs more than a 48 GB card for these tests.

The quality regression covers eight Mini tasks and two seeds, using 97-frame
windows. Default `reuse` matched all 16 reference outputs exactly. Optional fast
modes changed pixels; sampled frame reviews retained the main scene structure,
but included visible object-position drift in the viewpoint task. They are
experimental options, not a claim of unchanged task accuracy. See the
[compute acceptance record](../tools/release/metadata/2026-11-16-model-compute.json)
for raw timings, installed-package checks and numerical differences.


## Optional Trainium prefix reuse

On one Trainium2 chip, `--optimization fast` applies the same idea as the CUDA `fast` mode: the
unconditioned CFG pass computes the clean conditioning prefix once, keeps each block's prefix keys and
values, and afterwards runs only the target rows against them. It is opt-in and single-chip only
(with two or more chips CFG already runs on separate chips); `reuse` stays the default.

```bash
bash model/neuron.sh "$PWD/work/trainium" 0 --example colorization --optimization fast \
  --output /work/colorization-fast
```

Measured on one trn2 chip (TP4, LNC2, 50 steps, CFG 1.5, warm), sampling time per request:

| Request | Tokens | `reuse` | `fast` |
| --- | ---: | ---: | ---: |
| 25 frames | 1,008 | 12.05 s | 10.21 s |
| 49 frames + video reference | 2,704 | 32.63 s | 24.52 s |
| 97 frames | 3,696 | 47.87 s | 38.52 s |

As with the CUDA modes, the different matrix shapes change floating-point rounding, so pixels need not
match `reuse`; inspect task correctness.

## Read timing in context

CUDA cache measurements below a loaded pipeline, CUDA sampling measurements and
Trainium scaling measurements have different timing boundaries. Do not compare
their seconds as if they were the same end-to-end request. The hardware study
provides its own fixed CUDA reference and shared measurement protocol.
