# Reference guided analogical chess puzzle solving

**“Transfer a tactical idea from a reference chess puzzle to the current board and show the complete solving line.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_452` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Causal, Counterfactual & Rule Reasoning (`Q2`) |
| Observed scene domains | Video and board games (`GAM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-452) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.0.0-gate-b` |
| Final data inventory | 100,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Transfer a tactical idea from a reference chess puzzle to the current board and show the complete solving line.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_452
```

## Task definition

Follow legal alternating moves for the current position, using the reference as a tactical analogy rather than copying its coordinates. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Transfer the reference game's tactical idea to the current chess problem and demonstrate the full solving variation for both sides in video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Lichess adapter parses puzzle positions and legally replays move sequences. Pair selection fixes reference/target puzzle identities and splits; board rasterization and timeline encoding generate deterministic videos.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Lichess Raw parsing, legal replay, split assignment, and pair formation. — `Puzzle`, `iter_rows`, `parse_puzzle`, `pair_record` |
| [src/render.py](src/render.py) | Deterministic board rasterization and H.264 encoding. — `render_board`, `timeline`, `encode_video` |
| [src/config.py](src/config.py) | Frozen Task 452 constants. |
| [src/output.py](src/output.py) | Canonical sample generation and fail-closed resume behavior. — `sample_id`, `generate_one`, `generate_validation`, `reconstruct_and_compare` |
| [src/selection.py](src/selection.py) | sample selection and integrity checks. — `canonical_digest`, `choose_gate_b`, `validate_selection`, `load_selection` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_452`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` (required) | Destination for samples or a generation record |
| `--commit` (required) | Actual producing checkout identity |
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

Media constants declared by this source: `WIDTH: 512`, `HEIGHT: 512`, `FPS: 12`, `NUM_FRAMES: 48`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes sample id is task bound; setup move is not part of target solution. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
