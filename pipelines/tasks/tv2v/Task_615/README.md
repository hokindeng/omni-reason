# Video gamma transfer mismatch correction

**“Correct a gamma or transfer-function mismatch that makes video too dark or washed out.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_615` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Photometric & Color Correction (`R4`) |
| Observed scene domains | Sports and exercise (`SPT`); Nature and Earth observation (`ENV`); Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-615) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | OpenVid-1M stock subset |
| Final data inventory | 6,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/config.py#L102) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Correct a gamma or transfer-function mismatch that makes video too dark or washed out. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Correct excessive darkness or washout caused by a gamma or transfer-function mismatch, restoring natural tonal structure and color.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The OpenVid stock-subset census binds original clips. The renderer creates deterministic transfer-mismatch/restoration pairs and checks source inventory identity.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `SourceError`, `_unsigned_inventory`, `validate_source_inventory`, `build_source_inventory`.
2. Transformation and rendering: [src/pipeline/transform.py](src/pipeline/transform.py). Entry points include `probe_source`, `normalize_source`, `_encode_h264`, `render_pair`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `GenerateOptions`, `load_census`, `_selected_rows`, `bind_census_to_source_inventory`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_615
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--census`](scripts/generate.py#L37) | Required |
| [`--raw-root`](scripts/generate.py#L38) | Required; source location or input identity |
| [`--source-inventory`](scripts/generate.py#L39) | Optional; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L40) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L41) | Optional; limit selected samples |

Original production paths may require pinned source versions, a clean exported code revision and access to the declared storage. Use the [template tutorial](../../../templates/README.md) to define a new task using your own material.

## Output and configuration

The formal sample layout is:

```text
<sample-id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
