# Component licenses

**License scope: our original contributions use Apache-2.0; third-party material
retains its original terms.** This covers only the rights the project can license in its own code,
documentation, task implementations and model/data contributions. It does not
relicense underlying media, inherited code, pretrained weights or provider outputs.

| Component | Terms and scope |
| --- | --- |
| Project-authored contributions to model, training, data tools, evaluation, pipelines, templates, skill and documentation | [Apache-2.0](https://github.com/hokindeng/omni-reason/blob/main/toolkit/LICENSE); original third-party portions retain their terms |
| LTX-derived transformer, video VAE and text-conditioning connectors | [LTX-2 Community License Agreement](https://github.com/hokindeng/omni-reason/blob/main/model/omni_reason/resources/licenses/LICENSE-LTX.txt), including its derivative-distribution conditions, restrictions and attachments |
| Gemma 3 text encoder and tokenizer | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy); copies and modification notices accompany the model |
| Inherited runtime code | Retained [license](https://github.com/hokindeng/omni-reason/blob/main/model/omni_reason/_vendor/LICENSE-LTX) and [runtime notice](https://github.com/hokindeng/omni-reason/blob/main/model/omni_reason/_vendor/NOTICE.md); do not infer code terms from a model card |
| Source datasets, images, videos, annotations and other assets | The applicable source terms, including version, subset, attribution, use and redistribution limits |
| Documentation examples and presentation media | [Per-sample media credits](https://github.com/hokindeng/omni-reason/blob/main/assets/CREDITS.md); transformations do not remove source conditions |
| Roboto Mono bundled with Task 654 | Copyright 2015 The Roboto Mono Project Authors; [SIL Open Font License 1.1](https://github.com/hokindeng/omni-reason/blob/main/pipelines/tasks/tv2v/Task_654/assets/OFL.txt) |
| Other dependencies and third-party/API outputs | Their component or provider terms; retain the notices and consult the [toolkit dependency references](https://github.com/hokindeng/omni-reason/blob/main/toolkit/THIRD_PARTY_NOTICES.md) |

Keep applicable licenses, attribution and notices when copying or modifying a
component. Formatting data or bundling runtime components does not remove the
conditions attached to the original material.

The complete model is not exclusively Apache-2.0-licensed weights. LTX-derived
components and Gemma retain their respective agreements. The model downloader,
pipeline saves and training exports carry a `NOTICE` and `licenses/` directory.
Keep these files with the components when sharing them.

## Data and Benchmark applications and resource conditions

Apply for Data and Benchmark on
[Platform](https://platform.omni-reason.com/data). Where the original provider
requires authorization, obtain it first, then apply. We verify permitted use and
delivery before granting read-only download access.
Unresolved sources are not treated as permissive; source-only acquisition
requirements remain in effect.

Follow the [access guide](https://github.com/hokindeng/omni-reason/blob/main/docs/access.md).
Find each task's sources and recorded terms in the
[source directory](https://github.com/hokindeng/omni-reason/blob/main/data/sources.md).
Approval for selected Data material does not cover every source in a task.
Recorded inference uses its separate S3 access route; its applicable source
terms still apply. Technical
download access is not an additional license.
