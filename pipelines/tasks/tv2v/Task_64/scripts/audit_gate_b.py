#!/usr/bin/env python3
"""Audit and render Task 64's exact-head Gate B review packet."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit, validate_sample
from core.base import EXPECTED_FILES
from src.pipeline.config import (
    MINIMUM_LUMA_PSNR_DB,
    MINIMUM_LUMA_SSIM,
    MINIMUM_RGB_PSNR_DB,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from src.pipeline.eligibility import (
    evaluate_candidate,
    load_manifest,
)
from src.pipeline.pipeline import TaskPipeline, _decision
from src.pipeline.source import MoviAReader
from src.pipeline.video import (
    decode_video,
    render_pair,
    round_trip_metrics,
    validate_encoded_video,
)

MINIMUM_REVIEW_SAMPLES = 6
MAXIMUM_REVIEW_SAMPLES = 8


def expected_validation_s3_uri(
    pr_number: int,
    head_sha: str,
    generation_run_id: str | None,
) -> str:
    root = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/"
    if generation_run_id is None:
        return f"{root}pr-{pr_number}/{head_sha}/gate-b/"
    if not re.fullmatch(r"[0-9a-f]{64}", generation_run_id):
        raise ValueError(
            "--generation-run-id must be a 64-character lowercase SHA-256 digest"
        )
    return f"{root}runs/{generation_run_id}/gate-b/"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--samples-root", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--quality-scan", type=Path, required=True)
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--generation-run-id")
    parser.add_argument("--validation-s3-uri", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--verify-s3", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.head_sha):
        parser.error("--head-sha must be a full lowercase 40-character Git SHA")
    if args.pr_number <= 0:
        parser.error("--pr-number must be positive")
    try:
        expected_uri = expected_validation_s3_uri(
            args.pr_number,
            args.head_sha,
            args.generation_run_id,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.validation_s3_uri.rstrip("/") + "/" != expected_uri:
        parser.error(
            "--validation-s3-uri is not the exact Task 64 Validation prefix"
        )
    observed_head = resolve_clean_commit(REPOSITORY_ROOT)
    if observed_head != args.head_sha:
        parser.error("--head-sha differs from the current repository head")
    return args


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_s3(client, bucket: str, key: str) -> str:
    digest = hashlib.sha256()
    body = client.get_object(Bucket=bucket, Key=key)["Body"]
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def ffmpeg_version() -> str:
    output = subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not output:
        raise ValueError("ffmpeg -version returned no output")
    return output[0]


def file_records(directory: Path) -> dict[str, dict[str, int | str]]:
    return {
        filename: {
            "bytes": (directory / filename).stat().st_size,
            "sha256": sha256_path(directory / filename),
        }
        for filename in sorted(EXPECTED_FILES)
    }


def verify_s3_sample(
    client,
    bucket: str,
    root_prefix: str,
    sample_id: str,
    files: dict[str, dict[str, int | str]],
) -> None:
    sample_prefix = f"{root_prefix.rstrip('/')}/{sample_id}/"
    listed = client.list_objects_v2(Bucket=bucket, Prefix=sample_prefix).get(
        "Contents", []
    )
    observed_keys = {item["Key"] for item in listed}
    expected_keys = {f"{sample_prefix}{filename}" for filename in EXPECTED_FILES}
    if observed_keys != expected_keys:
        raise ValueError(
            f"{sample_id}: S3 four-file layout differs: "
            f"{sorted(observed_keys ^ expected_keys)}"
        )
    for filename, record in files.items():
        key = f"{sample_prefix}{filename}"
        if sha256_s3(client, bucket, key) != record["sha256"]:
            raise ValueError(f"{sample_id}: S3 hash differs for {filename}")


def render_html(report: dict) -> str:
    sections: list[str] = []
    for sample in report["samples"]:
        metadata = html.escape(
            json.dumps(sample["metadata"], ensure_ascii=False, indent=2)
        )
        metrics = sample["round_trip_metrics"]
        sections.append(
            f"""
<section>
  <h2>{html.escape(sample["sample_id"])}</h2>
  <p><b>Source:</b> {html.escape(sample["source_sample_id"])}<br>
     <b>Stratum:</b> {html.escape(sample["stratum"])}<br>
     <b>Selection reason:</b> {html.escape(sample["selection_reason"])}<br>
     <b>Automated result:</b> PASS — exact four-file layout, canonical Metadata
     Contract v1.2 with exact producing commit, exact Prompt, source/preflight reconstruction,
     media contract,
     local hashes{", and matching Validation S3 hashes" if report["s3_verified"] else ""}.<br>
     <b>Round-trip minima:</b> INPUT {metrics["input_minimum_bt601_luma_psnr_db"]:.2f}
     dB BT.601-luma PSNR / {metrics["input_minimum_bt601_luma_ssim"]:.6f}
     BT.601-luma SSIM; TARGET
     {metrics["target_minimum_bt601_luma_psnr_db"]:.2f} dB BT.601-luma PSNR /
     {metrics["target_minimum_bt601_luma_ssim"]:.6f} BT.601-luma SSIM.<br>
     <b>RGB PSNR diagnostic:</b> INPUT {metrics["input_minimum_rgb_psnr_db"]:.2f} dB;
     TARGET {metrics["target_minimum_rgb_psnr_db"]:.2f} dB.</p>
  <div class="videos">
    <figure><figcaption>INPUT — object removed only in frames 8–16</figcaption>
      <video controls loop src="{html.escape(sample["sample_id"])}/input_video.mp4"></video>
    </figure>
    <figure><figcaption>TARGET — untouched paired MOVi-A rollout</figcaption>
      <video controls loop src="{html.escape(sample["sample_id"])}/target_video.mp4"></video>
    </figure>
  </div>
  <p><b>Exact Prompt:</b> {html.escape(sample["prompt"])}</p>
  <p><b>Watch for:</b> {html.escape(sample["viewing_cues"])}</p>
  <details><summary>Complete raw metadata.json</summary><pre>{metadata}</pre></details>
</section>"""
        )
    summary = report["preflight_summary"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task 64 Gate B review</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1280px;margin:2rem auto;padding:0 1rem;color:#17202a}}
.videos{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}}
figure{{margin:0}} video{{width:100%;background:#111;image-rendering:auto}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f7;padding:1rem}}
section{{border-top:1px solid #ccd1d1;padding:1.5rem 0}}
code{{overflow-wrap:anywhere}} .warning{{background:#fff4d6;padding:1rem;border-left:4px solid #d68910}}
@media(max-width:760px){{.videos{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Task_64 — Object Permanence Repair · Gate B</h1>
<p><b>Repository:</b> example-org/tv2v-reasoning · <b>PR:</b> #{report["pr_number"]}<br>
<b>Exact head:</b> <code>{report["head_sha"]}</code><br>
<b>Pipeline version:</b> {html.escape(report["pipeline_version"])}<br>
<b>Validation prefix:</b> <code>{html.escape(report["validation_s3_uri"])}</code><br>
<b>FFmpeg:</b> {html.escape(report["ffmpeg_version"])}</p>
<p><b>Encoding quality contract:</b> CRF 8 H.264 High/yuv420p; every INPUT and TARGET
must reach at least {MINIMUM_LUMA_PSNR_DB:g} dB BT.601-luma PSNR and
{MINIMUM_LUMA_SSIM:g} BT.601-luma SSIM against its deterministic pre-encode render.
RGB PSNR is retained as a diagnostic because yuv420p deliberately subsamples chroma; it is not
a 40 dB acceptance gate. A {MINIMUM_RGB_PSNR_DB:g} dB secondary RGB safeguard still rejects
material chroma damage.</p>
<p><b>Exact-head full-corpus encoding audit:</b> PASS over
{report["quality_scan"]["processed"]:,}/{report["quality_scan"]["expected_eligible"]:,}
eligible units. Worst INPUT/TARGET luma PSNR:
{report["quality_scan"]["summary"]["input"]["minimum_bt601_luma_psnr_db"]:.2f}/
{report["quality_scan"]["summary"]["target"]["minimum_bt601_luma_psnr_db"]:.2f} dB;
worst luma SSIM:
{report["quality_scan"]["summary"]["input"]["minimum_bt601_luma_ssim"]:.6f}/
{report["quality_scan"]["summary"]["target"]["minimum_bt601_luma_ssim"]:.6f}.
Diagnostic RGB PSNR below 40 dB:
{report["quality_scan"]["summary"]["input"]["rgb_psnr_below_40_diagnostic_count"]:,}
INPUT /
{report["quality_scan"]["summary"]["target"]["rgb_psnr_below_40_diagnostic_count"]:,}
TARGET; below the 35 dB safeguard:
{report["quality_scan"]["summary"]["input"]["rgb_psnr_below_contract_count"]:,}
INPUT /
{report["quality_scan"]["summary"]["target"]["rgb_psnr_below_contract_count"]:,}
TARGET.</p>
<p><b>Full-corpus preflight:</b> {summary["total_candidates"]:,} candidates;
{summary["eligible"]:,} eligible; {summary["excluded"]:,} excluded.
Train: {summary["by_split"]["train"]["eligible"]:,} eligible /
{summary["by_split"]["train"]["candidates"]:,}; validation:
{summary["by_split"]["validation"]["eligible"]:,} /
{summary["by_split"]["validation"]["candidates"]:,}.
Exclusions: <code>{html.escape(json.dumps(summary["exclusions_by_reason"], sort_keys=True))}</code>.</p>
<p><b>Gate B packet:</b> {report["sample_count"]} data units /
{report["payload_object_count"]} four-file payload objects /
{report["payload_bytes"]:,} payload bytes plus
{report["auxiliary_object_count"]} separately counted audit objects. Projected full payload:
{report["projected_full_payload_bytes"]:,} bytes, using the packet mean as an estimate.
Validation is not Final or training data.</p>
<p class="warning"><b>Resolution and supervision limitation:</b> retained RGB and segmentation are
128×128. The official downsampled builder preserves the original 256×256
<code>instances.visibility</code> counts; metadata shows those source counts separately from the
actual 128×128 selected-mask counts. TARGET is a reproducible paired clean rollout, not proof that
the hidden trajectory or pixels are uniquely inferable from INPUT.</p>
<p><b>Owner decision requested:</b> inspect every video pair, exact Prompt, complete metadata,
selection reason, and automated result below. Return PASS/FAIL with any sample-specific finding.
Owner PASS does not replace independent Gate B approval.</p>
{"".join(sections)}
</body></html>
"""


def main() -> None:
    args = arguments()
    manifest = load_manifest(args.dataset_root, args.manifest)
    manifest_sha256 = sha256_path(args.manifest)
    quality_scan = json.loads(args.quality_scan.read_text(encoding="utf-8"))
    if (
        quality_scan.get("head_sha") != args.head_sha
        or quality_scan.get("manifest_sha256") != manifest_sha256
        or quality_scan.get("expected_eligible") != manifest["summary"]["eligible"]
        or quality_scan.get("processed") != manifest["summary"]["eligible"]
        or quality_scan.get("complete") is not True
        or quality_scan.get("summary", {}).get("quality_contract_pass") is not True
        or quality_scan.get("summary", {}).get("quality_contract_failure_count") != 0
        or quality_scan.get("quality_contract")
        != {
            "color_space": "bt601_luma",
            "minimum_rgb_psnr_db": MINIMUM_RGB_PSNR_DB,
            "minimum_luma_psnr_db": MINIMUM_LUMA_PSNR_DB,
            "minimum_luma_ssim": MINIMUM_LUMA_SSIM,
            "rgb_psnr_role": "secondary_chroma_safeguard",
        }
    ):
        raise ValueError("full-corpus encoding-quality audit is incomplete or mismatched")
    selection_payload = json.loads(args.selection_file.read_text(encoding="utf-8"))
    if selection_payload.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Gate B selection is not bound to the exact preflight manifest")
    selection = selection_payload["candidates"]
    if not MINIMUM_REVIEW_SAMPLES <= len(selection) <= MAXIMUM_REVIEW_SAMPLES:
        raise ValueError("Gate B selection must contain 6–8 candidates")
    selected_indices = [int(item["output_index"]) for item in selection]
    if len(selected_indices) != len(set(selected_indices)):
        raise ValueError("Gate B selection contains duplicate output indices")

    eligible_by_index = {
        int(item["output_index"]): _decision(item)
        for item in manifest["candidates"]
        if item["status"] == "eligible"
    }
    for entry in selection:
        index = int(entry["output_index"])
        decision = eligible_by_index.get(index)
        if decision is None:
            raise ValueError(f"selected output index is not eligible: {index}")
        if entry["source_sample_id"] != (
            f"movi_a/{decision.split}/{decision.video_name}"
        ):
            raise ValueError(f"selection source identity differs at output {index}")

    parsed = urlparse(args.validation_s3_uri)
    s3_client = None
    if args.verify_s3:
        import boto3

        s3_client = boto3.client("s3", region_name="us-east-2")

    pipeline = TaskPipeline(
        PipelineConfig(
            dataset_root=args.dataset_root,
            output_root=args.samples_root,
            manifest_path=args.manifest,
            pipeline_commit=args.head_sha,
        )
    )
    wanted = {
        (eligible_by_index[index].split, eligible_by_index[index].dataset_index): (
            eligible_by_index[index],
            next(item for item in selection if int(item["output_index"]) == index),
        )
        for index in selected_indices
    }
    samples: list[dict] = []
    reader = MoviAReader(args.dataset_root)
    for split in ("train", "validation"):
        split_indices = {
            dataset_index
            for candidate_split, dataset_index in wanted
            if candidate_split == split
        }
        if not split_indices:
            continue
        for example in reader.iter_examples(split, include_video=True):
            key = (split, example.dataset_index)
            if key in wanted:
                decision, entry = wanted[key]
                observed_decision = evaluate_candidate(example)
                observed_decision = observed_decision.__class__(
                    **{
                        **observed_decision.__dict__,
                        "output_index": decision.output_index,
                    }
                )
                if observed_decision != decision:
                    raise ValueError(
                        f"source/preflight decision differs: {split}/{example.video_name}"
                    )
                rendered = render_pair(
                    example.video,
                    example.segmentations,
                    decision,
                )
                sample_id = f"{TASK_ID}_{TASK_NAME}_{decision.output_index:09d}"
                directory = args.samples_root / sample_id
                pipeline._validate_existing(
                    example,
                    decision,
                    rendered,
                    directory,
                    manifest_sha256,
                )
                validate_sample(directory, expected_commit=args.head_sha)
                validate_encoded_video(directory / "input_video.mp4")
                validate_encoded_video(directory / "target_video.mp4")
                prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
                if prompt != PROMPT + "\n":
                    raise ValueError(f"{sample_id}: Prompt bytes differ")
                metadata = json.loads(
                    (directory / "metadata.json").read_text(encoding="utf-8")
                )
                if metadata["pipeline"]["commit"] != args.head_sha:
                    raise ValueError(
                        f"{sample_id}: pipeline.commit differs from exact head"
                    )
                files = file_records(directory)
                if s3_client is not None:
                    verify_s3_sample(
                        s3_client,
                        parsed.netloc,
                        parsed.path.strip("/"),
                        sample_id,
                        files,
                    )
                input_metrics = round_trip_metrics(
                    directory / "input_video.mp4",
                    rendered.input_frames,
                )
                target_metrics = round_trip_metrics(
                    directory / "target_video.mp4",
                    rendered.target_frames,
                )
                input_decoded = decode_video(directory / "input_video.mp4")
                target_decoded = decode_video(directory / "target_video.mp4")
                if (input_decoded == target_decoded).all():
                    raise ValueError(
                        f"{sample_id}: INPUT and TARGET decode identically"
                    )
                samples.append(
                    {
                        "sample_id": sample_id,
                        "output_index": decision.output_index,
                        "source_sample_id": metadata["source"]["sample_id"],
                        "stratum": entry["stratum"],
                        "selection_reason": entry["selection_reason"],
                        "viewing_cues": entry["viewing_cues"],
                        "prompt": prompt.strip(),
                        "metadata": metadata,
                        "round_trip_metrics": {
                            "input_minimum_rgb_psnr_db": (
                                input_metrics.minimum_rgb_psnr_db
                            ),
                            "input_minimum_bt601_luma_psnr_db": (
                                input_metrics.minimum_bt601_luma_psnr_db
                            ),
                            "input_minimum_bt601_luma_ssim": (
                                input_metrics.minimum_bt601_luma_ssim
                            ),
                            "target_minimum_rgb_psnr_db": (
                                target_metrics.minimum_rgb_psnr_db
                            ),
                            "target_minimum_bt601_luma_psnr_db": (
                                target_metrics.minimum_bt601_luma_psnr_db
                            ),
                            "target_minimum_bt601_luma_ssim": (
                                target_metrics.minimum_bt601_luma_ssim
                            ),
                        },
                        "files": files,
                    }
                )
            if example.dataset_index >= max(split_indices):
                break
    if len(samples) != len(selection):
        raise RuntimeError(
            f"review source retrieval incomplete: {len(samples)} != {len(selection)}"
        )
    samples.sort(key=lambda item: item["output_index"])
    payload_bytes = sum(
        int(record["bytes"])
        for sample in samples
        for record in sample["files"].values()
    )
    sample_mean = payload_bytes / len(samples)
    eligible_count = int(manifest["summary"]["eligible"])
    report = {
        "schema_version": "task64-gate-b-audit/1.0",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "pr_number": args.pr_number,
        "head_sha": args.head_sha,
        "generation_run_id": args.generation_run_id,
        "pipeline_version": PIPELINE_VERSION,
        "validation_s3_uri": args.validation_s3_uri.rstrip("/") + "/",
        "manifest_sha256": manifest_sha256,
        "ffmpeg_version": ffmpeg_version(),
        "round_trip_metric_definition": {
            "rgb_psnr": (
                "secondary 35 dB chroma safeguard and diagnostic distribution; "
                "per-frame RGB over all channels; minimum across 24 frames"
            ),
            "luma_psnr": (
                "acceptance gate; per-frame BT.601 luma; minimum across 24 frames"
            ),
            "luma_ssim": (
                "acceptance gate; per-frame BT.601 luma; minimum across 24 frames"
            ),
        },
        "quality_scan": {
            key: quality_scan[key]
            for key in (
                "schema_version",
                "head_sha",
                "manifest_sha256",
                "expected_eligible",
                "processed",
                "complete",
                "quality_contract",
                "summary",
            )
        },
        "quality_scan_sha256": sha256_path(args.quality_scan),
        "s3_verified": bool(args.verify_s3),
        "preflight_summary": manifest["summary"],
        "sample_count": len(samples),
        "payload_object_count": len(samples) * len(EXPECTED_FILES),
        "payload_bytes": payload_bytes,
        "auxiliary_object_count": 7 if args.generation_run_id else 4,
        "auxiliary_object_names": (
            [
                "dependency-lock.txt",
                "encoding_quality_audit.json",
                "gate_b_audit.json",
                "gate_b_selection.json",
                "generation-run-manifest.json",
                "payload-sha256.txt",
                "preflight.json",
            ]
            if args.generation_run_id
            else [
                "encoding_quality_audit.json",
                "gate_b_audit.json",
                "gate_b_review.html",
                "gate_b_selection.json",
            ]
        ),
        "projected_full_payload_bytes": round(sample_mean * eligible_count),
        "samples": samples,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    quality_scan_path = args.out_dir / "encoding_quality_audit.json"
    if args.quality_scan.resolve() != quality_scan_path.resolve():
        shutil.copyfile(args.quality_scan, quality_scan_path)
    selection_path = args.out_dir / "gate_b_selection.json"
    if args.selection_file.resolve() != selection_path.resolve():
        shutil.copyfile(args.selection_file, selection_path)
    json_path = args.out_dir / "gate_b_audit.json"
    html_path = args.out_dir / "gate_b_review.html"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    html_path.write_text(render_html(report), encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "head_sha",
                    "manifest_sha256",
                    "sample_count",
                    "payload_object_count",
                    "payload_bytes",
                    "auxiliary_object_count",
                    "projected_full_payload_bytes",
                    "s3_verified",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
