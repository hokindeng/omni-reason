# Components and method credit

This toolkit contains project-authored tools, adaptations of project methods,
tests and documentation under Apache-2.0. Original task implementations are in
[pipelines/tasks](../pipelines/tasks/README.md). Dataset media, model weights and
dependency binaries are obtained separately under their applicable terms.

The shared sample layout and formal compatibility follow the project's TV2V and
RV2V metadata contracts. The guide and skill adapt its task-development,
semantic-checking, first-N/resume and media-review methods. This is not the
complete historical production system; no claim is made that all 340 tasks used
one skill revision. The independent validator implementation preserves those
format semantics.

Dependencies are installed by the user and are not part of this source package:

| Component | Use | Terms/reference |
|---|---|---|
| Python 3.11+ / standard library | Runtime and local tools | https://docs.python.org/3/license.html |
| FFmpeg/ffprobe | Media encoding, decoding and inspection | https://ffmpeg.org/legal.html |
| libx264 in the user's FFmpeg | Procedural example encoding | https://www.videolan.org/developers/x264.html |
| AWS CLI, optional | Explicit S3 transfers | https://github.com/aws/aws-cli/blob/develop/LICENSE.txt |

FFmpeg terms depend on its build and enabled components. A future distributed
binary/container requires its own dependency inventory. No such build is
redistributed here.

Apache-2.0 covers the project's original contributions. It does not replace
third-party code, data, model-weight or API-output conditions. See the repository
[component license guide](../docs/licenses.md) for the boundary between project
contributions and externally sourced material.
