# Temporal rewrite

**“Reorder a robot's multi-step operation into the instructed action sequence while preserving its initial scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:S-269` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Inverse Processes & Order Reconstruction (`Q1`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-s-269) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.4.1` |
| Final data inventory | 17,037 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Reorder a robot's multi-step operation into the instructed action sequence while preserving its initial scene.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:S-269
```

## Task definition

The new order must remain physically executable and reach the intended states without changing unrelated resources. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reorder the robot's multistep manipulation into the instructed sequence while preserving the original scene and initial state.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The CALVIN adapter loads action primitives and candidate episodes. A conservative resource graph admits operations that begin/end with an empty gripper and affect disjoint resources; simulator replay and the task oracle reject invalid reorderings.

| Implementation | What to inspect |
| --- | --- |
| [src/generator/pipeline.py](src/generator/pipeline.py) | End-to-end Task 30 candidate replay, packaging, and resume logic. — `InsufficientCandidatesError`, `encode_video`, `generate_candidate`, `generate_scaled_candidate` |
| [src/generator/contract.py](src/generator/contract.py) | Task 30 metadata writer and task-specific four-file validation. — `raw_source_record`, `canonical_json`, `compute_sample_fingerprint`, `action_order_signature` |
| [src/generator/dataset.py](src/generator/dataset.py) | Deterministic CALVIN annotation, action-primitive, and candidate loading. — `Segment`, `Candidate`, `ScaledCandidate`, `load_segments` |
| [src/generator/replay.py](src/generator/replay.py) | CALVIN simulator adapter and fail-closed arbitrary-order replay engine. — `Runtime`, `CalvinRuntime`, `PhaseAudit`, `BranchResult` |
| [src/generator/task_graph.py](src/generator/task_graph.py) | Conservative CALVIN task-resource graph for reversible temporal rewrites. — `TaskSpec`, `classify_pair`, `is_reversible`, `classify_task_set` |

The retained producer calls this method Task30 internally, while the release catalog key is tv2v:S-269. These are source and release identifiers for the same exported entry; do not rename or merge them based only on the numeric label.

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:S-269`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dataset-root` | Prepared input, model or cache location required by this implementation |
| `--output-dir` | Destination for samples or a generation record |
| `--max-source-gap-frames` | Prepared input, model or cache location required by this implementation |
| `--max-source-span-frames` | Prepared input, model or cache location required by this implementation |
| `--manifest-only` | Task-specific source/selection identity file |
| `--manifest-out` | Task-specific source/selection identity file |
| `--validate-output` | Destination for samples or a generation record |

This method requires the pinned CALVIN simulator/runtime and its task oracle. Reordering action labels without replay does not establish physical feasibility.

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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_generator.py](tests/test_generator.py). Their scope includes formal commit supports sealed export and rejects false head; runtime pins official led button reset fix. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
