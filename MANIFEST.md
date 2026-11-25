# Release indexes

Start with the [download directory](docs/downloads.md) for human-readable locations.
The version catalog is `s3://omni-reason-1/releases/v1.0.0/release.json`; it selects
payloads, exact source archives and checksums. Older objects retained in S3 are
not automatically part of that selected release.

| File | Meaning |
| --- | --- |
| `tools/release/versions/v1.0.0/release.json` | Release scope and references to maintained inputs; no duplicate payload snapshot |
| `paper/experiments/index.json` | Models, benchmark views and experiment bindings |
| `pipelines/tasks/registry.json` | 340 final task implementations and their upstream identities |
| `source-resources.json` | Optional large source/scalar resources and accepted archives |

`tools/release/metadata/delivery-files.jsonl` verifies complete delivered files, including the
optional source resources used by standalone task exports. It excludes itself
to avoid circular hashes. The Git commit identifies the exact source revision;
the S3 version catalog pins published archives by checksum.

Benchmark Mini has 170 samples; 141 is the paper's common-model comparison.
Current task/source identities are preserved independently of the presentation
and navigation of this repository.

The skill discovery entry is a relative symbolic link to its maintained source
under `pipelines/templates/skills/`. Its manifest record hashes the link target text and
declares its type; regular-file records hash file bytes. Complete source archives
preserve that internal link and are verified by reading every archive member.

## One maintained source per fact

| Fact | Maintained source | Derived or referring views |
| --- | --- | --- |
| Task names, counts and code locations | `data/task-catalog.json` | English/Chinese task directories |
| Task meaning, capability/sub-capability, observed domains and input conditions | `data/tasks.jsonl` | Task-guide classifications, Chinese task directory and format readers |
| Source identities, recorded terms and task attribution | `data/sources.json` | English/Chinese source directory and task-guide source links; does not grant S3 permission |
| Task Core used for judging | `benchmark/judge/plugins/core/src/videoeval_core/packs/task-cores.json` | Fixed `benchmark/judge/task-cores.json` snapshot; checked against task semantics |
| English presentation of Task Core | `benchmark/judge/task-cores.en.json`, bound to the Core snapshot hash | Generated Task Core sections in task READMEs; the judging input remains unchanged |
| Production implementation identity | `pipelines/tasks/registry.json` | Task export; joined by `task_key` |
| Fixed benchmark membership | `benchmark/task-splits.json` and view indexes | Data catalog checks, evaluation preparation |
| Recorded output groups | `paper/inference/indexes/catalog.json`, a frozen S3 catalog copy | English/Chinese group directories |
| Paper measurements | `paper/results/manifest.json` and its bound inputs | Recomputed aggregates, summary, tables and homepage/HF result blocks |
| Hardware scaling measurements | `paper/experiments/hardware-scaling/config.json`, `measurements.csv`, `quality.csv` | E.2 scaling, throughput and fidelity; E.3 whole-host versus GPU comparison; separate from task-success measurements |
| Model/run names and identities | `paper/experiments/index.json` | Result labels and joins to inference groups |
| Runnable training implementation and starter recipe | `training/omni_reason_training/` and `training/configs/trainium.yaml` | Training guide and model export interface; original paper records stay frozen |
| Citation | `CITATION.cff` | Citation page and BibTeX |
| Python dependencies of the source checkout | Root `pyproject.toml` and `setup.py` | Editable source install; the published `omni-reason` package is built in the separate `omni-reason-cli` repository |
| Published package and hosted client | `omni-reason-cli` repository | `omni-reason` on PyPI; pins a commit of this repository |
| Shared inference/training helpers | `model/omni_reason/parallel/` and `model/omni_reason/weights.py` | CUDA/Neuron inference and source-based training |
| Video presentation, instructions and selected upstream sample identities | `assets/showcase/manifest.json` | Homepage/module video entries, HF video block, Chinese playback page and media credits joined with the source catalog |

The task catalogs describe complementary fields, not independent task rosters.
Shared task keys, splits and implementation paths must agree. A paper input
snapshot retains its original bytes even when a live download index evolves.

Run `python3 tools/release/render_docs.py --check` to check generated views.
After verified numerical changes, update `paper/results/recomputed.json` from
the reproduction output, then run the renderer. For the local Chinese authoring
tree, add `--review-root ../review-zh`; it is not another code checkout.

Each module README owns its entry and links complete workflow tutorials. Model
keeps separate CUDA and Trainium tutorials, with shared assets and defaults. The homepage introduces value
and directs readers to it; HF cards keep a brief resource-specific entry.
Chinese prose is the author-review source, with matching English publication
text. Code, scientific inputs and hosted payload manifests determine factual
behavior; neither language independently redefines them.
