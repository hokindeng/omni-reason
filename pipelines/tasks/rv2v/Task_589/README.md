# Reference initialized dance footwork top view reconstruction

**“Reconstruct both ankle-center trajectories from dance video in the fixed top-view reference frame.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_589` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-589) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 14,415 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/render.py](src/render.py):

> Use the reference image to initialize the left and right ankle positions in the fixed top view. Reconstruct both ankle centers throughout the input dance video: blue for the left ankle and orange for the right. Keep the reference viewpoint, scale, and origin fixed. Show each ankle position and its trailing half-second path; preserve the input frame order and duration. The markers represent ankle centers, not foot orientation or contact.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_589
```

## Task definition

Keep the reference scale and origin fixed, using blue for the left ankle and orange for the right, with half-second trails. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reconstruct both ankle centers' motion from dance video as a fixed overhead point-trail animation in the reference coordinate system.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The renderer maps source ankle positions into one first-frame coordinate system and draws successive positions and short trails. The markers represent ankle centers, not foot orientation or contact labels.

| Implementation | What to inspect |
| --- | --- |
| [src/render.py](src/render.py) | Fixed first-frame coordinate system for ankle-center reconstruction. — `screen_positions`, `frame` |
| [scripts/generate.py](scripts/generate.py) | Build source-bound engineering samples; Stage publication is separate. — `command`, `clean_commit`, `encode`, `media` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_589`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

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

Included checks: [tests/test_catalog.py](tests/test_catalog.py), [tests/test_render.py](tests/test_render.py). Their scope includes first n keeps global ids and validation order; frozen source tampering fails before catalog use; reference has no future dependence; translation invariance and motion scale. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
