# Urban traffic flow nowcasting

**“Forecast the next hour of city traffic from an observed hour and its map legend.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_488` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Natural & System-State Forecasting (`D3`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-488) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 684,621 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Forecast the next hour of city traffic from an observed hour and its map legend.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_488
```

## Task definition

Keep the traffic-grid coordinates and legend semantics fixed while predicting the future interval. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict the next hour of urban traffic conditions from the traffic legend and the observed hour-long traffic-map sequence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A compact daily census expands into stable windows that do not cross midnight. The renderer builds map frames and a legend reference; generation binds source identities and supports bounded, verified sample transport.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `config`, `json_bytes`, `get_bytes`, `source` |
| [src/pipeline/renderer.py](src/pipeline/renderer.py) | `legend`, `render`, `reference_bytes` |
| [src/pipeline/config.py](src/pipeline/config.py) | Load the single versioned rendering and generation configuration. — `load_config` |
| [src/pipeline/population.py](src/pipeline/population.py) | Compact day census expanded lazily into stable, non-cross-midnight windows. — `WindowPopulation`, `WindowSubset`, `audit_sequence_deduplication`, `assign_observation_groups` |
| [src/pipeline/s3_sink.py](src/pipeline/s3_sink.py) | Version-pinned create-only S3 sample transport with bounded scratch space. — `parse_destination`, `read_exact`, `object_head`, `put_verified` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_488`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [src/pipeline/pipeline.py](src/pipeline/pipeline.py); from the exported task directory, inspect its options with:

```bash
python src/pipeline/pipeline.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--manifest` | Task-specific source/selection identity file |
| `--s3-output` | Destination for samples or a generation record |
| `--output` | Destination for samples or a generation record |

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

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_population.py](tests/test_population.py), [tests/test_rv2v.py](tests/test_rv2v.py). Their scope includes shifted duplicate removed and unique continuation retained; unique sequence cannot reuse frames from another split; fixed legend and direction semantics; reference changes identity commit does not. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
