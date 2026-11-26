# Sports analysis

**“Overlay player identities and movement directions on sports video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_10` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-10) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Final data inventory | 856 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Overlay player identities and movement directions on sports video.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_10
```

## Task definition

Maintain each player's identity and align markers with their observed position and recent motion. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay identity-consistent player tracking and motion-direction markers on each frame of a sports video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Source-specific SkillCorner, SoccerTrack and SportsMOT renderers share a frozen tracking-overlay specification. An exhaustive eligibility preflight filters candidates before the original frames and corresponding tracking annotations are rendered.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task 10 raw-to-V2V generation and eligibility-preflight pipeline. — `validate_task_sample`, `build_parser` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Source-specific input plan and preflight-frozen eligible identities for Task 10 v4. — `PlannedCandidate`, `Candidate`, `enumerate_candidate_plan`, `enumerate_candidates` |
| [src/pipeline/render.py](src/pipeline/render.py) | Source-specific deterministic tracking_overlay_v3 renderers for Task 10. — `IneligibleCandidateError`, `probe_video`, `render_skillcorner`, `render_soccertrack` |
| [src/pipeline/config.py](src/pipeline/config.py) | Stable Task 10 paths and rendering parameters. — `PipelineConfig`, `sample_id` |
| [src/pipeline/preflight.py](src/pipeline/preflight.py) | Read-only exhaustive eligibility preflight for the frozen Task 10 slots. — `run_preflight` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_10`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/verify.py](scripts/verify.py); from the exported task directory, inspect its options with:

```bash
python scripts/verify.py --help
```

This implementation uses its task-specific configuration and source manifests; inspect the linked entry before supplying data.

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

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
