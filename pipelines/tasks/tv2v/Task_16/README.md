# Scene novel view generation

**“Complete a sparse ordered sequence of indoor viewpoints into a dense walkthrough.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_16` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Novel-view & Camera-path Synthesis (`V1`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-16) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.0.3` |
| Final data inventory | 6,772 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Given this video of {n} ordered sparse observations from one real indoor camera traversal, generate the {f}-frame dense traversal between them at 10 fps. Preserve the same scene geometry, object identity, layout, materials, and lighting; do not add, remove, or move scene content. Only the sparse RGB video is provided—no camera poses or separate reference media are available.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_16
```

## Task definition

Preserve scene identity and spatial continuity along the camera path. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Complete an ordered set of sparse indoor views into a dense camera traversal that preserves the original scene.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Source adapters and verified caches assemble sparse-to-dense camera-path pairs. A candidate ledger records acceptance/exclusions; retained rendered-scene and RE10K branches document distinct acquisition and camera-timestamp routes.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Approved Task 16 sparse-to-dense RealEstate10K pipeline. — `sample_id_for_ordinal`, `SceneNovelViewPipeline`, `prepare_screening`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | RealEstate10K archive inventory and strict pose-record parsing. — `SourceCandidate`, `RealEstate10KArchive`, `member_names`, `parse_candidate` |
| [src/pipeline/media.py](src/pipeline/media.py) | Exact source download, decoded-frame probing, extraction, and encoding. — `DecodedVideo`, `RetrievedVideo`, `retrieve_video`, `download_video` |
| [src/pipeline/cache.py](src/pipeline/cache.py) | Verified full-source cache entries for Task 16 retrieval handoff. — `SourceCacheEntry`, `load_source_cache_entry`, `publish_source_cache_entry` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 16 configuration approved at source. — `QualityThresholds`, `PrivacyThresholds` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_16`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` | Local path or guarded Validation/Final S3 URI |
| `--num-samples` | Process the first N deterministic train candidates |
| `--source-cache-root` | Verified full-source cache root; required by required cache policy |
| `--source-cache-policy` | Use existing direct retrieval, or require an exact verified cache entry |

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

Media constants declared by this source: `FPS: 10`, `FPS: 10`, `WIDTH: 640`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_source_cache.py](tests/test_source_cache.py). Their scope includes publish and load exact full source; required cache hit does not retrieve. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
