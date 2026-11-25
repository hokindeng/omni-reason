# Understand the experiments

**“Identify the models, settings and saved judgments behind each reported experiment.”**

Follow these records from the [paper results](../results/tables.md) to their
corresponding outputs, measurements and settings.

## Three kinds of evidence

| Evidence | What it establishes | Location |
| --- | --- | --- |
| Generated outputs | Which video belongs to which model, experiment and sample | [Recorded-output catalog](../inference/catalog.md) |
| Judgments and measurements | How the reported aggregates are computed | [Numerical reproduction](../results/README.md) |
| Model/run identities | Checkpoint identities, Judge runs and experiment bindings | [Experiment index](index.json) |

The experiment index joins records; media locations come from the inference
catalog. Its model labels describe the evaluated configurations, not every
version or interface offered by a model provider.

## Read the settings with the result

- **Main:** 170 task types used in fine-tuning; 850 separately prepared
  evaluation samples. A task requires at least three explicit sample passes.
- **Transfer:** 170 other task types; 849 source samples. The recorded models
  each produced 827 outputs; 22 unsupported cases remain visible.
- **Mini:** 141 common samples in the paper comparison, drawn from the
  170-sample downloadable Mini.
- **Training/data scale:** checkpoint and sample-draw identities distinguish
  progression from independent data-scale experiments.
- **External benchmarks:** V2VBench, VACE and VBench retain their own cases,
  metrics and exclusions.

Main generation used 50 steps and CFG 1.5; paired external generation used
30 steps and CFG 3. Check each downloaded group's configuration when extending
the analysis. Numerical reproduction reuses saved judgments; it is not a new
online evaluation.

## Reproduce the hardware study

[Trainium2 scaling and GPU comparison](hardware-scaling/README.md) reproduces
Appendices E.2 and E.3: chip-count scaling, fixed 16-chip throughput and output
fidelity, followed by the whole-host comparison with one GPU. Its measurements are independent of
the task-success and historical training-run records below.

## Training and reproducibility records

[Original training sources](training/README.md) preserve the final model's
configurations and lifecycle code. They explain the historical implementation;
they do not include encoded training inputs, the exact sampled training
manifest or optimizer/RNG state.

[Reproducibility notes](reproduction.md) describe initialization, implementation
identities and known provenance limits. Full run/checkpoint identifiers live
in the machine-readable index instead of being repeated in every tutorial.
For supported inference with the released model, use [model/](../../model/README.md).
