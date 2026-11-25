# Access and setup

Data and Benchmark are requested on Platform:
[platform.omni-reason.com/data](https://platform.omni-reason.com/data) and
[platform.omni-reason.com/bench](https://platform.omni-reason.com/bench). Recorded
experiment media and paper numerical inputs require S3 access. For model weights and the model's own examples, start with the
[HF model and running guide](../model/README.md).

## Request Data or Benchmark access

**Applications are personal and reviewed against the sources in your selected
tasks. Data and Benchmark use the same process, with one application for each.
Recorded inference, model downloads and hosted generation do not use it.**

Sign in to Platform with a free account, choose tasks on the Data or Benchmark
page, and give your full name, affiliation, intended use and any permission
reference a source needs. The account email is the applicant email. An independent
researcher may state that affiliation. Include upstream permission references
only where the source requires them. Do not post personal details, authorization
documents or credentials in a public GitHub issue.

Find your task in the [source and license directory](../data/sources.md).

**Access is granted for an approved set of resources and uses, after checking
the applicable source terms.** Our code license does not replace those terms.

| Source terms for the requested material | Before applying |
| --- | --- |
| Permissive terms that cover the requested material and intended use | Apply with your selection and use; no separate upstream permission is required where the existing license already grants it. Attribution and other license conditions still apply. |
| Terms requiring source approval, an agreement or restricted access | First obtain the required authorization from the original provider, then apply. Include a non-sensitive reference to that authorization; share supporting documents privately when requested. |
| Unclear terms, unavailable permission or a request outside the permitted scope | Contact us to clarify the scope. Access remains pending until the required permission and delivery route are established. |

We check both your intended use and whether the source terms permit us to deliver
the requested material to you. Permission to use a dataset does not necessarily
authorize redistribution by us. If acquisition must be directly from the original
provider, obtain it there and use our [pipelines](../pipelines/README.md) to work
with your authorized inputs.

The review returns approval, a request for additional information or a decision
explaining why access cannot be granted. Partial approval lists the approved
tasks and sample scope separately from anything still pending. The approval
page shows the exact scope, download-access expiry, the credential claim
button and the download guide. Approval is personal; it does not grant an
entire institution access. Download-access expiry is separate from the source's
terms governing use of data already obtained.

Some tasks combine several sources. Approval covers only the permitted sources,
versions and samples; it does not automatically cover the entire task. A package
containing unapproved material is not granted as a whole.

Share account/principal details privately when the team requests them. Never
post passwords, access keys, session tokens or signed download URLs in an issue.
Use your organization's AWS login/role, or the temporary access method provided
by the team. Do not embed credentials in code.

Data access must cover the release indexes **and the corresponding original
sample versions** in `tv2v-data` or `rv2v-data`.
Grants are read-only and limited to the approved resources. Resource availability
and applicable component terms are described in [terms](../LICENSES.md).

## Access other resources

Recorded model outputs need AWS permission from us: write to hokind@andrew.cmu.edu
with the models and tasks you need, then use the AWS identity we supply. They are not
on Platform, and a Data or Benchmark approval does not open them. Applicable source
conditions still apply.
Paper numerical reproduction needs the selected archive under `releases/v1.0.0/results/`;
it does not require access to the source dataset buckets or model weights.

## Prepare the environment

For numerical reproduction only, use the [CPU result guide](../paper/results/README.md);
it needs Python and boto3, without FFmpeg or Judge installation.

Data and Benchmark retrieval need Python 3.11+ and, for reading the samples, FFmpeg/ffprobe.
Keep this environment separate from model inference and Trainium training.
New evaluations use the [Judge environment](../benchmark/judge/README.md) with
your own API access; Omni-Reason does not provide a hosted Judge service.
From the repository root, on Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg python3-venv
python3 -m venv work/data-env
source work/data-env/bin/activate
python -m pip install -r data/requirements.txt
python toolkit/run.py doctor
```

### Download approved Data and Benchmark samples

Sign in once with the account that was approved, then check and download:

```bash
omni-reason login
omni-reason data check-access --task tv2v:Task_152
omni-reason data download --task tv2v:Task_152 --limit-per-task 1 \
  --output work/selected-data --execute

omni-reason benchmark download --split mini --task tv2v:Task_264 \
  --output work/benchmark-mini --execute
```

Choose tasks within your approved scope. Platform supplies short-lived links
automatically; downloads come directly from S3. No AWS account is needed. A
successful check returns `status: PASS`: it reads selected manifests and probes
the first Data sample's files or the selected Benchmark packages, saves no
media, and does not check the entire corpus or grant access.

### AWS access for recorded outputs

Configure the AWS identity we supply, using the method we send you.
Examples use a profile named `omni-release`; substitute your profile name.
An EC2 instance with an authorized role uses the default credential chain:
omit `--profile omni-release`. The release bucket is in `us-east-2`.

Continue to [Data](../data/README.md), [Benchmark](../benchmark/README.md), or
[recorded outputs](../paper/inference/README.md).

## Troubleshooting

| Diagnostic | Next step |
| --- | --- |
| Missing boto3 | Install it in the same environment used to run `omni` |
| Missing profile/credentials | Configure the granted identity or use the EC2 role |
| Expired login/token | Refresh access, then repeat the same command |
| Access denied | Ask the team to check the approved scope and exact object/version; Data needs source-bucket access too |
| Personal Data credential expired or withdrawn | Sign in to your application and request a new review; do not substitute a Platform password |
| Resource/version unavailable | Report the URI and error code; do not substitute another sample |
| Interrupted transfer | Repeat the same command to continue |
| Hash or existing-file conflict | Preserve the file and report the conflict |

For assistance, include the command with credentials removed, task/view,
reported resource URI, error code and whether you use an organizational network
endpoint. Never attach credentials. [Report an issue](https://github.com/hokindeng/omni-reason/issues).
