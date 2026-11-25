# Classical algorithm execution trace visualization

**“Continue an algorithm's visible execution state to its output, using a separate demonstration and visual legend as references.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_241` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Causal, Counterfactual & Rule Reasoning (`Q2`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-241) |
| Benchmark set | Transfer |
| Model inputs | Execution-prefix video, instruction, demonstration video and probe-legend image |
| Data source | CLRS-30, `CLRS30_v1.0.0`; loader contract `dm-clrs==2.0.3` |
| This implementation | `0.4.0`; 960 × 540 at 12 FPS |
| Final data inventory | 29,582 samples; see the [task catalog](../../../../data/tasks.md) |

## Example

For binary search, the [recorded algorithm definition](design/2026-08-10-algorithm-semantics.json) states:

> Return the first sorted-array index whose value is greater than or equal to the target.

The input shows the keys, target and current search bounds up to a specific recorded step. The target continues that same trace until convergence. The reference demonstration uses another binary-search record; the legend explains the visual probes. Values from the reference are not answers for the current input.

This is a source-defined example, not a new generated preview. Obtain the actual Transfer clips through the [Benchmark guide](../../../../benchmark/README.md), then inspect the task from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_241
```

## Task definition

Preserve the current algorithm state and follow its specified transitions, tie-breaking and output rules. Continue from the visible boundary; do not restart, substitute values or invent another valid trajectory. The prompt describes algorithm semantics and the observed boundary without revealing future instance-specific states.

The reference has two distinct roles: `algorithm_demo.mp4` demonstrates the same algorithm on a different record, while `probe_legend.png` defines the visual representation.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the demonstration and legend to continue a valid, coherent algorithm execution from its current visible state through to the output.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

1. [Load and validate CLRS records](src/pipeline/source.py), checking the publisher probe names and stages against the fixed [30-algorithm schema](src/pipeline/config.py).
2. [Reserve eight reference records per algorithm](src/pipeline/pairing.py). Exclude short trajectories and reference collisions from targets; choose a same-algorithm reference with distinct input tensors.
3. [Choose a deterministic semantic cut](src/pipeline/timeline.py) at 35%, 50% or 65% of a trajectory, and construct explicit frame-to-state maps.
4. [Render](src/pipeline/render.py) the observed prefix, continuation, complete reference demonstration and probe legend. Five algorithms use detailed views; the others use schema-bound probe views.
5. [Build the instruction](src/pipeline/semantics.py) from the [algorithm semantics](design/2026-08-10-algorithm-semantics.json), visible boundary and reference roles.
6. [Write and verify the sample](src/pipeline/pipeline.py), including source record IDs, reference separation, frame maps and prompt identity.

The frozen admission calculation starts from 30,000 publisher records and admits 29,582 targets after trajectory and reference-reservation checks. The demonstration records are excluded from targets.

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for Final samples or the [Benchmark guide](../../../../benchmark/README.md) for Transfer.

**Study or run the original pipeline.** Export a separate workspace using the [configuration guide](../../configuration/README.md), setting `__OMNI_RV2V_BUCKET__` for source metadata. Install [requirements.txt](requirements.txt) in an isolated environment.

You need the complete original CLRS-30 data layout and its raw-file manifest. Even bounded generation checks all 30 algorithms' publisher counts and builds their reference banks. The checkout must be clean for the standard CLI path; inputs, reports and output belong outside it.

From the exported task directory, after preparing those resources:

```bash
python scripts/generate.py --raw-root /path/to/clrs-30 \
  --raw-manifest /path/to/raw-manifest.json \
  --output-dir /path/to/new-output --split train \
  --gate-b-preview --num-samples 5 \
  --receipt-output /path/to/new-receipt.json
```

The existing flag `--gate-b-preview` selects representative original records; it does not publish them. `--pairs` can instead select explicit `algorithm:record_index` pairs that satisfy reference separation. Full generation additionally requires the original full-selection manifest. For new algorithm tasks, use the supported [template workflow](../../../templates/README.md).

## Output and configuration

```text
Task_241_classical_algorithm_execution_trace_visualization_<index>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
  reference/
    algorithm_demo.mp4
    probe_legend.png
```

Input and target have 48 frames each (4 seconds); the demonstration has 96 frames (8 seconds). The target includes an explicitly declared boundary overlap and then the unseen suffix. Metadata retains frame maps, algorithm/record identities, source probes, cut ratio and reference-isolation checks. Frame counts and probe schemas are fixed method parameters.

## Verification and provenance

The retained [tests](tests/test_pipeline.py) and [contract checks](tests/test_gate_a_contract.py) cover pairing, timelines, sample structure and frozen semantics. These checks do not demonstrate a new complete CLRS production run. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.
