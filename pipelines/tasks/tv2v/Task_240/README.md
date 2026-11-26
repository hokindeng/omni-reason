# Scientific plot reasoning visualization

**“Turn a scientific chart into a readable video that shows the evidence and arithmetic for a quantitative comparison.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_240` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Causal, Counterfactual & Rule Reasoning (`Q2`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-240) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | PlotQA v2 |
| Pipeline version | `0.4.0` |
| Final data inventory | 90,309 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Question: {question}
> Create a reasoning visualization using a readability-enhanced rendering of the source chart. Enlarge its title, axis titles, tick labels, legend text, and numbers while preserving every plotted value, data mark, and quantitative relationship. Begin with a clean view of the enhanced chart. Start each evidence trace at the relevant legend swatch, then highlight the relevant axis label and exact plotted operand(s). Add restrained guide lines and source-derived numeric callouts. Finish with one concise arithmetic expression and the answer. Do not add facts that are not present in the chart, and do not show free-form chain-of-thought.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_240
```

## Task definition

Preserve the chart values and show the selected data points and computed difference faithfully. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert the source chart into a faithful, readable visualization video that shows the data-reading evidence and difference calculation.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The PlotQA adapter pairs official chart annotations with questions and resolves a deterministic quantitative trace. Rendering improves source typography and overlays the evidence/calculation sequence, with full-census identities kept separately.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Generate PlotQA chart videos with deterministic numeric evidence overlays. — `format_sample_id`, `build_raw_identity`, `validate_raw_manifest`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | Official PlotQA pairing and deterministic quantitative-trace resolution. — `JSONNaNNormalizer`, `canonical_sha256`, `load_annotations`, `load_qas` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic, compact PlotQA evidence-trace renderer. — `pad_even`, `enlarge_source_typography`, `render_frame`, `target_frames` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/full.py](src/pipeline/full.py) | Deterministic all-split census and global ordinal contract for Task 240 Full. — `census_split`, `build_full_census`, `validate_full_census` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_240`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--raw-manifest` | Task-specific source/selection identity file |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Media constants declared by this source: `FPS: 12`, `FRAME_COUNT: 96`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes split census accounts for every plot and binds raw identity; full census assigns unique global ordinals across splits. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
