# Explore the paper results

**“Explore the paper’s recorded video answers, compare models and reproduce
the reported numbers.”**

The results show one video model completing more than 100 visual tasks. Use
the examples and tables below to inspect the supporting evidence.

Watch the model illuminate a circuit in sequence and remove rain. These clips use
the original recorded answers, with their matching inputs and instructions.

<!-- media:paper:start -->
**Light the bulbs in order** — Close the switch, then illuminate the five connected bulbs in order from the battery.

<a href="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/circuit-reasoning.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/circuit-reasoning-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/circuit-reasoning-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/circuit-reasoning-dark.webp"><img src="../assets/showcase/circuit-reasoning-light.webp" alt="Light the bulbs in order" width="100%"></picture></a>

**Remove rain from a moving scene** — Remove simulated rain while preserving the scene and motion. Recorded Transfer example.

<a href="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/rain-removal.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/rain-removal-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/rain-removal-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/rain-removal-dark.webp"><img src="../assets/showcase/rain-removal-light.webp" alt="Remove rain from a moving scene" width="100%"></picture></a>

[Media credits](../assets/CREDITS.md)

<!-- media:paper:end -->

## Start with the results

Read the [complete comparison tables](results/tables.md) for Full/Main, Mini and
Transfer. Full/Main measures task completion: a task passes when at least
three of its five examples explicitly pass. The paper's Mini comparison uses
141 common samples; downloadable Benchmark Mini contains 170.

## Go deeper

| Your goal | Guide | What you get |
| --- | --- | --- |
| Inspect a model's answers | [Recorded outputs](inference/README.md) | Selected videos and their sample identities |
| Check the reported numbers | [Reproduce results](results/README.md) | A readable report and machine-readable aggregates |
| Understand the experiment | [Experiment settings](experiments/README.md) | Model identities, protocols and original training records |
| Choose a Trainium layout | [Hardware scaling](experiments/hardware-scaling/README.md) | Measured latency, throughput and output fidelity, with CUDA reference |

```text
paper/
├── inference/    Recorded-output guide and experiment-group catalog
├── results/      Result tables, numerical inputs and CPU reproduction
└── experiments/  Model/run bindings, protocols, training records and hardware study
```

Videos and the numerical archive live in S3 under
`releases/v1.0.0/inference/` and `releases/v1.0.0/results/`.
This directory contains their guides, indexes and reproduction code.
To generate a new answer, follow the [model tutorial](../model/README.md);
to score your own outputs, follow [evaluation](../benchmark/evaluate.md).
