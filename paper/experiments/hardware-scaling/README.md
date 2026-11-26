# Trainium2 inference: scaling and GPU comparison

**“Choose a Trainium2 deployment using measured latency, throughput and output fidelity, and compare it with standard GPU inference.”**

This directory reproduces **Appendices E.2 and E.3** from the recorded measurements.
E.2 varies the chips assigned to a request within one 16-chip Trainium2 host.
E.3 compares that full host with one NVIDIA RTX PRO 6000 Blackwell Server GPU.
Both studies use the same checkpoint, input conditions, seeds, BF16 precision,
50 sampling steps, CFG 1.5 and 256 × 448 resolution.

All times measure **accelerator-synchronized sampling with warm caches**,
including per-request compute setup. CPU conditioning, VAE decoding, model
loading, queue wait and first-time compilation are outside this timing scope.

## E.2 · Scale within a Trainium2 host

Assigning more chips lowers single-request latency. For 97 frames, the five-run
comparison falls from **47.829 s on one chip to 6.623 s on sixteen chips**
(7.22× faster). Under the same total 16-chip budget, **eight two-chip workers**
give the highest measured throughput: **17.31 videos/minute**.

![Trainium2 latency, fixed-capacity throughput and compute use](scaling.svg)

The three panels show single-request latency, total 97-frame throughput, and
occupied chip-seconds per request. Latency uses five warm runs per layout;
compute use comes from the separate 20-run comparison. Two chips preserve all
16 tested single-chip outputs exactly; larger context-parallel layouts trade
some output fidelity for lower latency.

## E.3 · Compare Trainium2 with a GPU

One **trn2.48xlarge instance with 16 Trainium2 chips** samples faster than one
**RTX PRO 6000 Blackwell GPU** with PyTorch 2.11, CUDA 13.0 and eager BF16:
**2.7×** for 25 frames, **5.0×** for 49 frames with a reference, and **5.8×** for
97 frames. These are whole-host versus single-GPU measurements, not a per-chip comparison.

![One 16-chip Trainium2 host versus one GPU: five-warm-run sampling latency](trainium-vs-gpu.svg)

This comparison uses the same five-run observations as E.2. The 97-frame
Trainium mean is 6.623 s here; the separate 20-run mean is 6.397 s.

## Recompute the tables and figures

From the repository root, with ordinary CPU Python:

```bash
python paper/experiments/hardware-scaling/reproduce.py --output work/hardware-scaling
```

The command verifies the checked-in input identities and writes `summary.json`
and `tables.md`. Add `--plot` in an environment with matplotlib and numpy to
produce `scaling` and `trainium-vs-gpu` figures in SVG, PDF and PNG formats.
An existing output directory is retained;
choose a new path for each reproduction. The script selects five warm pilot
invocations and the first two complete 97-frame sessions (20 warm calls per
layout). Additional third-session observations remain in the records and do not
enter that balanced comparison.

| File | What it supplies |
| --- | --- |
| `measurements.csv` | Individual invocations, including initial calls and additional sessions |
| `quality.csv` | 64 paired output-fidelity measurements |
| `config.json` | Fixed model, input and implementation identities; timing scope |
| `raw-reports.json` | Per-rank scientific records |
| `reproduce.py`, `plot.py` | CPU aggregation and the two figure renderers |

## Interpret the measurements

TP is four logical ranks per chip under LNC2. One chip runs CFG branches
sequentially. Two chips run them in parallel. Four/eight/sixteen chips additionally
use CP2/4/8. The observed tradeoff is between faster individual requests and
higher aggregate throughput from smaller independent workers. Eight two-chip
workers are the highest-throughput tested partition of the same 16-chip host.

The two-chip layout preserves all sixteen tested baseline outputs exactly.
CP layouts introduce output differences; inspect the paired MAE and recorded
visual examples before choosing them. View translation shows visible framing
and geometry changes, especially at sixteen chips with seed43. These are fidelity
measurements against the one-chip output, separate from the paper's task-success
evaluation. Runtime hashes also verify repeatability within each tested layout.

The cost calculation uses the historical Ohio Capacity Block rate of
USD 35.7608 per whole-instance hour, checked on 16 November 2026, divided by
measured saturated throughput. It is a compute-use comparison for that rented
16-chip instance; provisioned idle time, CPU serving, storage and network have
separate costs. Obtain a current quote when making a deployment decision.

## Run new measurements

Follow the [Trainium installation guide](../../../model/trainium.md) first, or
the [CUDA guide](../../../model/cuda.md).
`run.py` calls the installed Model implementation and saves a new, separate result
set. It never rents hardware or changes the recorded paper data. One invocation
requires an explicit chip assignment; parallel workers must have disjoint ranges.
The stable application entry and CPU/accelerator stage boundary are documented
in the Model guide. New software/runtime versions can produce different timing
and floating-point results; retain the emitted identities with new measurements.

After the Model guide has prepared `work/trainium/model-assets`, use the same
tested container for the three experiment stages. From the repository root:

```bash
mkdir -p /tmp/omni-neuron-$(id -u)
devices=()
for device in /dev/neuron[0-9]*; do
  [[ -c "$device" ]] && devices+=(--device "$device")
done
measure() {
  docker run --init --ipc=host --network=host --ulimit memlock=-1 \
    --user "$(id -u):$(id -g)" "${devices[@]}" \
    -e HOME=/work -e OMNI_NEURON_LOCK_DIR=/locks \
    -v "/tmp/omni-neuron-$(id -u):/locks" \
    -v "$PWD:/source:ro" -v "$PWD/work/trainium:/work" \
    --entrypoint python omni-reason-neuron:1.0.0 \
    /source/paper/experiments/hardware-scaling/run.py "$@" \
    --assets /work/model-assets
}
measure prepare --work /work/scaling-inputs
measure trainium --work /work/scaling-inputs --output /work/scaling-one \
  --chip-ids 0 --warm 5
measure trainium --work /work/scaling-inputs --output /work/scaling-two \
  --chip-ids 0,1 --warm 5 --baseline-output /work/scaling-one
measure trainium --work /work/scaling-inputs --output /work/scaling-eight \
  --chip-ids 0,1,2,3,4,5,6,7 --advanced-cp --warm 5 \
  --baseline-output /work/scaling-one
```

The device descriptors support Neuron discovery; the exact assigned logical-core
range and shared leases select the chips that execute the experiment. Choose
only chips assigned to this experiment. Each output directory records one initial
invocation plus the requested warm repetitions, all-rank hashes and synchronized
timings. `--baseline-output` compares latents with the prior one-chip run; without
it the report checks repeatability against its own first invocation. Decoded-pixel
fidelity additionally requires the fixed CPU decoder used in the recorded study.

For concurrent workers, launch independent `measure trainium` processes with
disjoint `--chip-ids`, separate output paths, and the same fresh `--sync-dir`.
Set `--sync-parties` to the worker count and `--replica` to each index starting at
zero. For the paper's 16-chip budget, use eight aligned pairs, four aligned groups
of four, two groups of eight, or one group of sixteen. Run one layout at a time.

For standard CUDA, install the CUDA environment, transfer the same CPU-prepared
directory by its recorded hashes to the GPU host, and run:

```bash
python paper/experiments/hardware-scaling/run.py cuda \
  --assets work/model-assets --work work/scaling-inputs \
  --output work/scaling-cuda --warm 5
```

The checked-in results remain fixed; these commands write new measurements.

Large generated-media evidence is referenced by the versioned `download.json`.
After following the [S3 access guide](../../../docs/access.md), run:

```bash
python toolkit/run.py fetch paper/experiments/hardware-scaling/download.json --output work/hardware-evidence
```

Task inputs follow the original Benchmark/Model licenses and access conditions.
