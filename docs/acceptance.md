# Tested scope and reproducibility

The repository provides several distinct workflows. The checks below verify
their stated behavior; they do not establish a new full-corpus regeneration or
new model benchmark result.

## Public user workflows

| Workflow | Verified behavior | Limits |
| --- | --- | --- |
| Installed commands | Fresh EC2 environments; exact wheel/source hashes, one command with optional workflow dependencies, real selected downloads and Mini 170 / common 141 preparation | Command packaging and CPU software checks; accelerator execution is covered separately below; no external applicant approval or hosted generation in this check |
| Data toolkit | CPU generation, reading, validation, deterministic extension, transfer and aggregation, checked on Python 3.12 (supported: 3.11+) | These checks cover the documented formats and examples, not every new task's semantic correctness |
| Data download | Fresh environment; five real TV2V and five real RV2V samples fetched from their original S3 versions, including all five Reference assets, then read and validated | These ten samples do not validate every original media object |
| Benchmark download | Mini, Main and Transfer through the task downloader: all 510 task packages verified and extracted; all 170 / 850 / 849 samples read with metadata, media and Reference checks; repeated downloads reuse verified files | These are fixed released samples, not new model evaluations |
| Controlled access | A temporary scoped reader downloaded approved Data and Benchmark tasks; an unapproved Data task was denied; preflight probes exact object versions | Manual review grants access; the CLI does not grant permissions |
| Original-task exports | All 340 task directories exported with verified files and explicit settings; standalone tests exercised for Tasks 31, 119, 234, 279, 486, 538, 241 and 698 | Required raw inputs remain separate; this is not full-corpus generation |
| Own-video tutorial | TV2V time reversal and RV2V reference-conditioned playback; 5 to 20 samples, reuse, missing-file recovery, semantic negative controls and full export/readback | Inputs are clearly identified generated development clips |
| Independent skill use | New spatial-rotation tasks implemented from empty scaffolds; TV2V/RV2V 5 to 20, reference changes the answer, incorrect transforms rejected, export/readback | Separate implementation from the tutorial; representative decoded frames inspected |
| Evaluation adapter | Fixed Mini 170 and common 141 identities; Full indexes fetched and checked automatically; explicit task subsets, output/hash binding, native Judge conversion and coverage reports | Subset results remain labeled as subsets; offline fixture decisions are not model measurements |
| Native Judge integration | Fresh installation; two real saved example outputs imported, staged and exported through the native runtime; pending decisions remain unjudged through aggregation and HTML reporting | No new scoring API calls; live judging needs the user's configured API access |
| Model first run and Reference input | Fixed Task 264 input binding and actual CUDA generation; custom Big Buck Bunny reference-conditioned colorization; complete 25-frame videos decoded | The custom film example is outside Benchmark membership; selected-frame observations are not new scores |
| Installed accelerator inference | The same unified wheel runs 25-frame robot and 49-frame reference examples on CUDA and Trainium; the documented Neuron container builds and runs without the training source; single-chip and two-chip outputs fully decode | Selected execution checks, not a new benchmark evaluation or a repeat of full-size training |
| Trainium fine-tuning and recovery | Full model on 16 Trainium2 chips / 64 workers; continuous six updates exactly match a cold 2+4 restart across model, optimizer, schedule, RNG, sampler and recovery state; exported weights generate a fully decoded CUDA video | Eight original synthetic video pairs / 32 training records; tests the mechanism, not convergence, held-out quality or reproduction of paper training |
| One-host Trainium path | The training guide's commands on one `trn2.48xlarge` without a GPU: CPU encoding, six updates on 16 chips, export, and a fully decoded 25-frame answer from the exported model on one chip | The included synthetic example; cold recovery was not repeated in this run |
| Paper-result reproduction | One command downloads and verifies all 25 bound inputs; fresh, repeat and offline use pass on Python 3.12 (supported: 3.11+) | Existing observations; no pixel rescoring or bootstrap rerun |
| Recorded-output task selection | Main, Mini and Transfer selections across Omni-Reason-1, Base and a closed model; 17 output videos fully decoded, with matching Benchmark input read and verified reuse | Selected task packages, not regeneration or new scoring |
| Maintained facts and generated views | 340 task identities/splits/implementation paths agree; 54 experiment bindings resolve to S3 groups; task classification/Core sections, catalogs, results and citation views are generated consistently | Links and consistency checks supplement, rather than replace, reading and use |

The [validation guide](validation.md) lists the local commands for the toolkit,
download, evaluation-adapter, task-export, model-example and own-video checks,
source/view consistency and paper reproduction's archive/output protection.
Full numerical reproduction additionally needs the authorized results archive;
it does not run a scoring API.

A separate Python 3.12 CPU job installs the source package and uses the training source,
then checks component serialization, complete cold recovery, sharded initialization
and export. It needs no model downloads or cloud credentials; full-size device
execution remains a separate validation.

Training uses a public-dependency Neuron container and the actual inherited
training objective, optimizer and parallel implementation. Its CPU checks also
match the unchanged original final trainer after six updates. The full-size
device check verifies all 64 checkpoint shards and 1,462 exported transformer
tensors; 1,252 tensors differ from initialization and all are finite. The
exported model's 25-frame, 448 × 256 CUDA answer uses the same input, prompt,
seed and generation settings as its before-training comparison. These short
runs do not establish better task quality. Historical encoded data and paper
optimizer states are excluded. The new exported weights do not replace the
published model.

## Retained release asset and runtime verification

| Component | Verified scope |
| --- | --- |
| Formal samples | 1,020 metadata records compared with the original validators; selected real TV2V/RV2V samples downloaded and read |
| Final indexes | All 603 compressed index parts parsed: 340 tasks and 30,655,520 sample directories |
| Benchmark media | Full/Main 850, Full/Transfer 849 and Mini 170 prepared and verified across 25 shards |
| Recorded inference | 39,356 paper outputs and 13,220 external outputs; 91 verified shards |
| Model | All 27 component assets and 3 example inputs verified by size and SHA-256; robot and Reference examples generate complete videos; installed-package checks cover serialization, defaults, offline assets and output protection |
| Production pipelines | 340 final task implementations; Task 119 has whole-scene and Carla-window modes in one directory. Bounded synthetic media checks cover encoding, reuse, mixed-mode rejection and corrupted-output rejection; all 1,500 released window metadata records were checked |

The current CUDA examples cover robot highlighting and reference-guided film
colorization. Their [case record](../assets/examples/cuda-sources.json) includes
sample identities, outputs, hashes and generation settings. Boundaries and fine
details can differ from the input or target. None of these checks
reproduces the Neuron paper scores. Arbitrary video lengths, resolutions and
other hardware are outside that validation.

The Final index checks are not a new decode of all 81.11 TB of source media.
Production pipeline source review and standalone export are not complete
regeneration of all task datasets.

## Download and visual checks

The formal S3 paths were tested for Data samples, all three Benchmark views,
the 141 recorded Omni-Reason-1 Mini outputs, paper-result inputs and optional
task resources. Downloads were checked against their bound content identities,
then extracted or restored through the documented tools. All 1,869 Benchmark
samples passed the public reader; all 141 inference videos matched their index
hashes. Exact-version source transfer, conflict rejection and continuation also
retain their earlier checks.

Successful access with the tested identity does not grant access to another
account. Obtain the required [resource access](access.md).
Archive extraction rejects traversal, absolute paths, symlinks and existing
output directories. Sample search rejects broken links as well as directory
links and does not hide an invalid selected sample.

The Data guide's `tv2v:Task_264` and `rv2v:Task_251` illustrations use real benchmark inputs
and data targets. The homepage overview explains the model interface and data
formats; its linked videos show recorded model outputs.
Template/skill previews show development fixtures. Each is labeled with its
purpose and source. Selected-frame review is not a full-clip human acceptance.

Exact encoded bytes depend on the pinned media runtime. Cross-platform byte
identity and the correctness of arbitrary newly defined tasks are not claimed.
