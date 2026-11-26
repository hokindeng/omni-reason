# Industrial egocentric temporal gap repair with exocentric video reference

**“Repair a missing interval in an industrial egocentric video using a synchronized exocentric reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_303` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Temporal Gaps & Object Completion (`R3`) |
| Observed scene domains | Industry and engineering (`IND`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-303) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.5.0-workflow-3.5.1-canonical-sample-id` |
| Final data inventory | 23 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/generation.py](src/pipeline/generation.py):

> Using the synchronized third-person reference video, restore the missing interval in this first-person industrial procedure. Preserve the first-person viewpoint, hand-object interaction, object state, and temporal order. Procedure: {action}.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_303
```

## Task definition

Fill the temporal gap with the same operation while preserving the visible context and timing. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Restore the missing interval of an egocentric industrial-operation video using the synchronized third-person reference.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A source-identity manifest defines candidate windows. The planner selects cases without changing media; generation verifies raw sources and constructs the masked egocentric input, synchronized external reference and intact target.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/generation.py](src/pipeline/generation.py) | Deterministic local Validation generation and audit helpers. — `Window`, `verify_raw_sources`, `load_windows`, `select_validation` |
| [src/pipeline/start_plan.py](src/pipeline/start_plan.py) | Deterministic candidate and Validation planning for Task 303. — `read_manifest`, `build_plan` |
| [scripts/generate.py](scripts/generate.py) | Task 303 plan and local formal-Validation generation entry point. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_303`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--output-root` | Destination for samples or a generation record |
| `--ego-source` | Prepared input, model or cache location required by this implementation |
| `--exo-source` | Prepared input, model or cache location required by this implementation |
| `--selection` | Task-specific source/selection identity file |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
  reference/            Task-specific conditioning assets
```

Reference paths declared by this source: `reference/reference_video.mp4`, `reference_video.mp4`.

Media constants declared by this source: `FPS: 30`, `FRAME_COUNT: 180`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_gate_b_publication.py](tests/test_gate_b_publication.py), [tests/test_start_plan.py](tests/test_start_plan.py). Their scope includes task scoped s3 prefix parser; sha256 checksum encoding matches aws wire format; browser video contract accepts avc1 high; browser video contract rejects lossless high444. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
