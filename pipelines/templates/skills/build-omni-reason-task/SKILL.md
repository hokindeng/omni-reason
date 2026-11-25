---
name: build-omni-reason-task
description: Build or adapt a TV2V or RV2V dataset in the Omni-Reason format from a task definition and user-authorized inputs. Use for new task generation, decoded-media semantic checks, previews, extension and export; not model inference, whole-paper reproduction or publication.
---

# Build an Omni-Reason task

Find the checkout containing `omni`, `pipelines/templates/` and `toolkit/`.
Read the [template guide](../../README.md) and [interface](../../format.md).
Use the user's workspace and authorized inputs. CLI and agent workflows share
the same implementation.

## Define the behavior

Specify Input, instruction, correct Target, invariants and failure cases.
For RV2V, define Reference's contribution and an alternate Reference that
changes the correct answer. The [own-video examples](../../own-videos.md)
are references; do not substitute them for the requested transformation.

## Implement and exercise

1. Run `python3 toolkit/run.py doctor`, then `init-task --modality tv2v|rv2v --output PATH`.
   Edit `TASK`, `configure`, `build_sample` and `check_semantics` together.
2. Put parameters and paths in `config.json`. For existing media, declare the
   complete intended input list and actual source fields before the first run.
   The loader checks bytes and resolves paths; it does not acquire media.
3. Run `plan CONFIG`, generate a small representative batch with `run CONFIG`,
   then check with `run CONFIG --validate-only`.
4. Inspect decoded media, not only generator-written labels. Include meaningful
   wrong outputs, preservation failures and RV2V reference dependence.
   Preview the saved media; record visual observations separately from checks.
5. Extend the unchanged configuration; earlier samples must remain fixed.
   Changes to code, parameters, inputs or encoder need a new output directory.
   Use `--resume-incomplete` only for missing files with surviving-byte checks.
6. Export and read back elsewhere. JSONL is an index; TAR includes media.
   For semantic readback, copy the config, change only output to the extracted
   dataset and run `--validate-only`.

Deliver code, config, source manifest, commands, examples, preview and actual
verification results. State what was exercised. Do not attach historical
production identities to newly generated samples.

This is a public adaptation of our task-building workflow, not a claim that all
original tasks used this exact skill. Acquisition, paid APIs, cloud changes and
publication require applicable user authorization.
