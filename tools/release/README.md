# Release maintenance

**“Regenerate shared documentation and assemble versioned source packages from their maintained inputs.”**

For a first run, start with the repository's [workflow guides](../../docs/getting-started.md).

Run `python -m pip install -e .` to import the model, data and benchmark modules
from a checkout. It installs `omni-reason-source` and adds no command. The root
`setup.py` copies the paper's canonical common-Mini index only into the build output.
Training remains a source/container workflow and shares the model's parallel
and weight-loading helpers. Do not include media, checkpoints or test evidence
in a Python wheel.

The `omni-reason` package is built and published from the separate
`omni-reason-cli` repository, which pins a commit of this one and packages its
model, data and benchmark modules with the hosted client.

Release at accepted milestones, not after every edit or commit. Develop and
test unpublished candidates together before assigning the next public version.
The Python package version is independent of the model weights and data release.
Documentation and presentation may change without a package release; changes to
shipped code or package metadata belong in the next accepted release.
Published distributions are immutable. Keep one current installation route and
retain verified retired artifacts in the private release archive.

`render_docs.py` generates task/output directories, result tables, homepage/HF
result blocks and the citation page from their maintained sources.
Source/terms pages and task-guide links come from `data/sources.json`; access
approval is a separate decision about the requested material and use.
It also generates capability/sub-capability, observed-domain rows and Task Core
sections in all 340 task READMEs. The rest of each guide remains authored prose.
Core translations are bound to the exact judging snapshot; regeneration rejects
roster or definition mismatches. Classification membership comes from `data/tasks.jsonl`.
Homepages show the Main ranking and brief Mini/Transfer results, then link to
the full result page. Complete comparison tables live only on that page, with
every capability in one table per evaluation setting. Both views use the same
numerical aggregates.
Run with `--check` to detect drift. Fact ownership is defined once in
[MANIFEST.md](../../MANIFEST.md).

`render_docs.py` also generates the Main ranking from
`paper/results/recomputed.json`: native page text for model names and counts,
with one small decorative bar per row on a common 0–170 scale.
GitHub, HF and Chinese review use these same aggregates. Mini and Transfer
appear as short summaries; the full tables retain all settings and capabilities.
`CITATION.cff` supplies the visible BibTeX blocks, including all authors.

`render_media.py` builds video entries and the optional local Chinese playback
page from `assets/showcase/manifest.json`. Run it after changing media selection
or presentation URLs, using `--check` to detect drift. The source clips and
their source identities are shared across GitHub, HF and Chinese review.
The homepage contains one compact interface/data overview and a theme-aware
tour; module guides show their relevant video examples in the same treatment.
GitHub uses transparent animations with video links and reduced-motion stills.
The homepage tour and module examples loop without a separate replay link.
HF uses page-theme wrappers around muted looping video players with controls
and an MP4 source fallback. Preview branches are not maintained pages.
Tour selections and tutorial examples are separate entries in that same
manifest. This lets the homepage select its clearest cases without changing
the fixed inputs users run. The tour poster is extracted from the finished video.

Overview images have a shared maximum presentation width. Full comparison tables
use one section per evaluation setting on the standalone result page.

Selected sample origins in the media manifest join the source catalog to generate
English and Chinese media credits. These credits describe attribution and terms;
they do not grant access or clear unresolved rights.

- `huggingface/`: the Hugging Face model card source, maintained with GitHub docs.
- `versions/`: declared release scopes; hosted object identities remain in S3 catalogs.
- `metadata/`: original source identities, delivered-file checksums and dependency records.

Changing a local source file does not publish a new HF page or replace an S3
archive. Archive member names in `source-resources.json` refer to immutable
existing packages and may differ from the current checkout layout.
