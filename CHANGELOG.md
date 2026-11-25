# Release notes

## v1.1.0

- Data and Benchmark samples are downloaded with the `omni-reason` command, which is now a
  separate package that talks only to Platform. One sign-in covers generation and downloads.
- Run modules with their own scripts: `model/run.py`, `training/run.py`, `benchmark/evaluate.py`
  and `toolkit/run.py`. The root `omni` launcher is gone.
- Recorded outputs still need AWS permission and use `toolkit/run.py download-outputs`.

## v1.0.4 (omni-reason package)

- `omni-reason benchmark` accepts a Platform download credential:
  `benchmark login` and `--access-file`, the same way `data` does.
- Data and Benchmark are obtained on Platform (platform.omni-reason.com/data and
  /bench). Hugging Face hosts the model only. No dependency changes.

## v1.0.3 (omni-reason package)

- Install instructions name a version that exists; Platform is described as open
  sign-up; Data applications point to platform.omni-reason.com/data-access.
- Only the command-line help text changes in the code; no dependency changes.

## v1.0.2 (omni-reason package)

- Package links point to public pages only: Documentation is the Platform
  docs; model, data and benchmark guides point to their Hugging Face pages.
- No code or dependency changes. (1.0.1 cannot be reused on PyPI; it was
  uploaded and deleted on 2026-11-20.)

## v1.0.0

- Omni-Reason-Data: Final indexes covering 340 tasks and 30,655,520 sample pairs.
- Omni-Reason-Bench: Full/Main 850, Full/Transfer 849 and a complete Mini 170 view.
- Omni-Reason-1: fixed component weights, Trainium and CUDA inference, and
  video/reference inputs through one model interface.
- Complete pinned Hugging Face runtime assets and examples, with one model entry
  for automatic downloads, offline reuse and user-provided video/reference inputs.
- All 340 task pipelines, reusable templates, data toolkit and public agent skill.
- Recorded inference, experiment configurations and offline paper-result reproduction.
- One lightweight `omni-reason` installation for Platform, local inference,
  Data and Benchmark workflows, with optional dependencies selected by use.
- Source-based Trainium fine-tuning, complete-state recovery and weight export.
- Goal-based model, training, data, benchmark, pipeline and paper guides.

The 141-sample Mini comparison remains separate from Benchmark Mini 170.
Source experiment dates and identities are preserved in their original records.
Hosted resource availability is listed in [downloads](docs/downloads.md).
