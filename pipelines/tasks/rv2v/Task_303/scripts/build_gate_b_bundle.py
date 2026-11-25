#!/usr/bin/env python3
"""Build Task 303's exact-head Workflow 3.5 Gate B review bundle."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_REPOSITORY_PATH = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from core import validate_sample_directory  # noqa: E402
from src.pipeline.generation import probe_browser_video, probe_video, sha256_file  # noqa: E402
from src.pipeline.start_plan import PIPELINE_VERSION, TASK_ID, TASK_NAME  # noqa: E402
CORE_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
REFERENCE_PATH = "reference/reference_video.mp4"

VIDEO_SOURCE_PATTERN = re.compile(
    r'(<video\b[^>]*\bpreload=)"metadata"(\s+)src="([^"]+)"'
)

LAZY_MEDIA_SCRIPT = r"""
<script>
(() => {
  "use strict";
  const videos = [...document.querySelectorAll("video[data-media-src]")];
  const hydrate = video => {
    if (!video || video.getAttribute("src")) return;
    const source = video.dataset.mediaSrc;
    if (!source) return;
    video.setAttribute("src", source);
    video.load();
  };
  const hydrateRelated = video => {
    const role = video.dataset.role;
    if (role !== "input" && role !== "target") {
      hydrate(video);
      return;
    }
    videos.filter(candidate =>
      candidate.dataset.sampleId === video.dataset.sampleId
      && (candidate.dataset.role === "input" || candidate.dataset.role === "target")
    ).forEach(hydrate);
  };
  videos.forEach(video => {
    video.addEventListener("pointerdown", () => hydrateRelated(video), {passive: true});
    video.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") hydrateRelated(video);
    });
  });
  document.addEventListener("click", event => {
    const button = event.target.closest("[data-start-sample]");
    if (!button) return;
    videos.filter(video =>
      video.dataset.sampleId === button.dataset.startSample
      && (video.dataset.role === "input" || video.dataset.role === "target")
    ).forEach(hydrate);
  }, true);
  window.rv2vLoadMedia = mediaId => {
    const video = videos.find(candidate => candidate.dataset.mediaId === mediaId);
    hydrateRelated(video);
    return Boolean(video?.getAttribute("src"));
  };
})();
</script>
"""


def optimize_review_html(rendered: str) -> str:
    """Defer every video request until the reviewer interacts with that sample."""
    expected_videos = rendered.count("<video")
    if expected_videos <= 0:
        raise ValueError("trusted review HTML contains no videos")
    optimized, replacements = VIDEO_SOURCE_PATTERN.subn(
        r'\1"none"\2data-media-src="\3"', rendered
    )
    if replacements != expected_videos:
        raise ValueError(
            f"lazy-media rewrite covered {replacements} of {expected_videos} videos"
        )
    if "</body>" not in optimized:
        raise ValueError("trusted review HTML has no closing body element")
    optimized = optimized.replace("</body>", LAZY_MEDIA_SCRIPT + "</body>", 1)
    if optimized.count('preload="none"') != expected_videos:
        raise ValueError("lazy-media preload contract differs")
    if optimized.count("data-media-src=") != expected_videos:
        raise ValueError("lazy-media source contract differs")
    return optimized


def load_trusted_stage(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"trusted Stage tool is unavailable: {path}")
    spec = importlib.util.spec_from_file_location("rv2v_trusted_stage", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load trusted Stage tool: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.WORKFLOW_RELEASE != "engineering-workflow/3.5.1":
        raise ValueError("trusted Stage tool is not Workflow 3.5.1")
    return module


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def file_identity(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--generation-run", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--quality-audit", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--pull-request", type=int, default=36)
    parser.add_argument("--human-evaluator-login", default="human-reviewer")
    parser.add_argument("--head-branch", default="human-reviewer/pipeline/task-303/gate-b")
    parser.add_argument("--base-branch", default="dev")
    parser.add_argument("--trusted-stage-tool", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stage = load_trusted_stage(args.trusted_stage_tool)
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite output root: {args.output_root}")
    if not args.base_url.startswith("https://"):
        raise ValueError("review asset base URL must use HTTPS")
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    base_sha = subprocess.run(
        ["git", "rev-parse", "origin/dev"], cwd=REPOSITORY_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    generation_run = json.loads(args.generation_run.read_text(encoding="utf-8"))
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    quality_audit = json.loads(args.quality_audit.read_text(encoding="utf-8"))
    producing_commit = generation_run["identity"]["code_commit"]
    producing_tree = generation_run["identity"]["task_tree_sha256"]
    stage.validate_generation_run_manifest(
        generation_run,
        expected_stage="gate-b",
        expected_work_type="pipeline",
        expected_task={"id": TASK_ID, "name": TASK_NAME, "root": TASK_REPOSITORY_PATH},
        expected_commit=producing_commit,
        expected_tree_sha256=producing_tree,
    )
    if not stage.git_is_ancestor(REPOSITORY_ROOT, producing_commit, head_commit):
        raise ValueError("producing commit is not an ancestor of exact PR head")
    for commit in (producing_commit, head_commit):
        if stage.git_tree_digest(REPOSITORY_ROOT, commit, TASK_REPOSITORY_PATH) != producing_tree:
            raise ValueError("Task 303 tree differs across exact PR lineage")
    if (
        audit.get("pass") is not True
        or audit.get("validation_prefix") != generation_run["outputs"]["s3_prefix"]
        or audit.get("producing_commit") != producing_commit
        or audit.get("machine_failed_unit_count") != 0
        or audit.get("formal_validation_unit_count") != 8
        or audit.get("payload_object_count") != 40
        or audit.get("second_invocation_created_object_count") != 0
    ):
        raise ValueError("S3 audit identity or PASS status differs")
    audit_sha256 = sha256_file(args.audit_report)
    if (
        generation_run["outputs"]["inventory_sha256"] != audit_sha256
        or generation_run["reproducibility"]["audit_sha256"] != audit_sha256
    ):
        raise ValueError("generation run does not bind the supplied audit")
    audit_objects = {item["relative"]: item for item in audit["objects"]}
    quality_audit_sha256 = sha256_file(args.quality_audit)
    if (
        quality_audit.get("schema_version") != "task-303-local-validation-audit/2"
        or quality_audit.get("pass") is not True
        or quality_audit.get("expected_commit") != producing_commit
        or quality_audit.get("formal_validation_unit_count") != 8
        or generation_run["invocation"]["config"].get("quality_audit_sha256") != quality_audit_sha256
    ):
        raise ValueError("quality audit identity or PASS status differs")
    quality_by_sample = {item["sample_id"]: item for item in quality_audit["samples"]}
    sample_roots = sorted(path for path in args.validation_root.iterdir() if path.is_dir())
    if len(sample_roots) != 8:
        raise ValueError("Gate B evidence requires exactly eight sample directories")

    evidence_samples: list[dict[str, Any]] = []
    reviewed_payload_bytes = 0
    for sample_root in sample_roots:
        validate_sample_directory(sample_root, expected_commit=producing_commit)
        metadata_path = sample_root / "metadata.json"
        metadata_text = metadata_path.read_text(encoding="utf-8")
        metadata = json.loads(metadata_text)
        prompt = (sample_root / "prompt.txt").read_text(encoding="utf-8")
        files = {name: file_identity(sample_root / name) for name in CORE_FILES}
        reference_identity = file_identity(sample_root / REFERENCE_PATH)
        for relative, identity in {**files, REFERENCE_PATH: reference_identity}.items():
            audited = audit_objects.get(f"{sample_root.name}/{relative}")
            if audited is None or any(audited[key] != identity[key] for key in ("bytes", "sha256")):
                raise ValueError(f"local/S3 audit identity differs: {sample_root.name}/{relative}")
        input_probe = probe_video(sample_root / "input_video.mp4")
        target_probe = probe_video(sample_root / "target_video.mp4")
        reference_probe = probe_video(sample_root / REFERENCE_PATH)
        delivery_probe = probe_browser_video(sample_root / "input_video.mp4")
        quality = quality_by_sample.get(sample_root.name)
        if quality is None or quality.get("pass") is not True:
            raise ValueError(f"quality audit sample differs: {sample_root.name}")
        if input_probe != target_probe or target_probe["num_frames"] != 180:
            raise ValueError(f"Input/Target timeline differs: {sample_root.name}")
        if reference_probe["num_frames"] != 180 or reference_probe["fps"] != 30:
            raise ValueError(f"Reference timeline differs: {sample_root.name}")
        reviewed_payload_bytes += sum(item["bytes"] for item in files.values())
        reviewed_payload_bytes += reference_identity["bytes"]
        base = args.base_url.rstrip("/") + f"/assets/{sample_root.name}"
        evidence_samples.append({
            "sample_id": sample_root.name,
            "strata": metadata["optional"]["strata"],
            "selection_reason": (
                f"Coverage-backed {metadata['optional']['window_alignment']}-aligned window for "
                f"{metadata['optional']['action']}"
            ),
            "viewing_cues": [
                "Start synchronized playback and confirm all three videos cover the same six seconds.",
                "Confirm Input hides only frames [68,92) while Target retains the complete ego action.",
                "Confirm the exocentric Reference reveals the missing action without changing the requested first-person Target viewpoint.",
            ],
            "source": {key: metadata["source"][key] for key in ("dataset", "sample_id", "uri")},
            "prompt": prompt,
            "metadata": metadata,
            "metadata_text": metadata_text,
            "files": files,
            "media": {
                "input": {"url": f"{base}/input_video.mp4", **files["input_video.mp4"], **input_probe},
                "target": {"url": f"{base}/target_video.mp4", **files["target_video.mp4"], **target_probe},
            },
            "references": [{
                **metadata["reference"]["assets"][0],
                "url": f"{base}/{REFERENCE_PATH}",
                "presentation_kind": "video",
            }],
            "automated_checks": [
                {
                    "id": "canonical-five-part-unit",
                    "status": "PASS",
                    "summary": "Metadata 1.0, core files, Reference identity, and sample fingerprint are valid.",
                    "evidence": {"sample_fingerprint": metadata["identity"]["sample_fingerprint"]},
                },
                {
                    "id": "synchronized-six-second-timeline",
                    "status": "PASS",
                    "summary": "Input, Reference, and Target contain 180 frames at 30 FPS for one synchronized source interval.",
                    "evidence": {"source_window_seconds": metadata["optional"]["source_window_seconds"]},
                },
                {
                    "id": "declared-temporal-gap",
                    "status": "PASS",
                    "summary": "Input keeps a constant 24-frame black gap and remains at least 45 dB PSNR from Target outside frames [68,92).",
                    "evidence": {
                        **metadata["optional"]["temporal_gap"],
                        "minimum_outside_gap_psnr_db": quality["outside_gap_minimum_psnr_db"],
                        "minimum_required_psnr_db": quality["outside_gap_minimum_psnr_threshold_db"],
                    },
                },
                {
                    "id": "browser-compatible-video",
                    "status": "PASS",
                    "summary": "Input, Target, and Reference use browser-compatible avc1 H.264/MP4 delivery.",
                    "evidence": {
                        "input_profile": delivery_probe["profile"],
                        "input_codec_tag": delivery_probe["codec_tag"],
                        "input_pixel_format": delivery_probe["pixel_format"],
                        "quality_audit_sha256": quality_audit_sha256,
                    },
                },
                {
                    "id": "versioned-s3-readback",
                    "status": "PASS",
                    "summary": "All five payload objects have checksum-verified S3 VersionIds and exact byte readback.",
                    "evidence": {"payload_object_count": 5},
                },
            ],
        })

    evidence = stage.seal_evidence({
        "schema_version": "rv2v-stage-evidence/2",
        "workflow": "engineering-workflow/3.5.0",
        "stage": "gate-b",
        "work_type": "pipeline",
        "human_evaluator_login": args.human_evaluator_login,
        "task": {"id": TASK_ID, "name": TASK_NAME, "root": TASK_REPOSITORY_PATH},
        "pull_request": {
            "repository": "example-org/rv2v-reasoning",
            "number": args.pull_request,
            "base_branch": args.base_branch,
            "base_sha": base_sha,
            "head_branch": args.head_branch,
            "head_commit": head_commit,
        },
        "code": {
            "producing_commit": producing_commit,
            "full_generation": {
                "status": "not-applicable",
                "reason": "Gate B validates bounded formal Validation before Full generation.",
                "commit": None,
                "task_root": None,
                "tree_sha256": None,
            },
            "pipeline_name": "task-303-temporal-gap-repair",
            "pipeline_version": PIPELINE_VERSION,
            "relevant_paths": [TASK_REPOSITORY_PATH],
            "relevant_tree_sha256": producing_tree,
        },
        "data": {
            "scope": "validation",
            "s3_prefix": generation_run["outputs"]["s3_prefix"],
            "review_s3_prefix": generation_run["outputs"]["s3_prefix"],
            "sample_count": 8,
            "core_object_count": 32,
            "reference_object_count": 8,
            "payload_object_count": 40,
            "payload_bytes": audit["payload_bytes"],
            "auxiliary_object_count": 0,
            "review_sample_count": 8,
            "review_reference_object_count": 8,
            "review_payload_bytes": reviewed_payload_bytes,
            "expected_full_units": {
                "count": 24,
                "derivation": "The frozen pair-43 action census contains 24 distinct six-second windows under design/gate_b_selection.json.",
            },
            "dataset_identity": None,
        },
        "generation_run": generation_run,
        "samples": evidence_samples,
        "coverage": stage.aggregate_coverage(evidence_samples),
        "automated_checks": [
            {
                "id": "pinned-enigma-source-identity",
                "status": "PASS",
                "summary": "The full ego, exo, and annotation SHA-256 values match the pinned ENIGMA-360 source record.",
                "evidence": {"source_inventory_sha256": generation_run["identity"]["source_inventory_sha256"]},
            },
            {
                "id": "browser-playback-compatibility",
                "status": "PASS",
                "summary": "All 24 review videos passed the avc1 H.264/MP4 browser-delivery contract.",
                "evidence": {"quality_audit_sha256": quality_audit_sha256, "video_count": 24},
            },
            {
                "id": "formal-validation-readback",
                "status": "PASS",
                "summary": "All eight formal Validation units and 40 payload objects passed exact versioned S3 readback.",
                "evidence": {
                    "payload_bytes": audit["payload_bytes"],
                    "versioned_object_count": audit["version_inventory"]["versioned_object_count"],
                },
            },
            {
                "id": "resume-no-overwrite",
                "status": "PASS",
                "summary": "A second complete invocation created zero objects and retained all exact VersionIds.",
                "evidence": audit["version_inventory"],
            },
        ],
        "presentation": {
            "title": "RV2V Task 303 — Egocentric Temporal-Gap Repair Gate B",
            "task_summary": "Restore a hidden interval in an egocentric industrial action using the synchronized exocentric ENIGMA-360 Reference. Source terms: CC BY-NC 4.0; noncommercial review with attribution and transformation notice.",
            "privacy_mode": "public",
            "playback_mode": "synchronized",
            "review_question": "Is the 24-frame gap meaningful and solvable from the synchronized exocentric Reference while the Target remains a coherent first-person continuation with correct hand-object state and temporal order?",
        },
        "audit": {
            "scope": "source",
            "source_or_full_unit_count": 24,
            "machine_audited_unit_count": audit["machine_audited_unit_count"],
            "machine_passed_unit_count": audit["machine_passed_unit_count"],
            "machine_failed_unit_count": audit["machine_failed_unit_count"],
            "formal_validation_unit_count": 8,
            "human_reviewed_unit_count": 8,
            "report_uri": generation_run["reproducibility"]["audit_uri"],
            "sha256": audit_sha256,
        },
        "generated_at_utc": utc_now(),
        "evidence_digest": "0" * 64,
    })
    args.output_root.mkdir(parents=True)
    evidence_path = args.output_root / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered = optimize_review_html(stage.render_html(evidence))
    html_path = args.output_root / "review.html"
    html_path.write_text(rendered, encoding="utf-8")
    records = stage.resource_records(evidence)
    summary = {
        "schema_version": "task-303-gate-b-bundle/1",
        "official": False,
        "reason": "exact-head bundle built; hosted-byte verification and publication receipt pending",
        "generation_run_id": generation_run["generation_run_id"],
        "evidence_digest": stage.evidence_identity(evidence),
        "reviewed_sample_count": len(evidence_samples),
        "html_bytes": len(rendered.encode("utf-8")),
        "html_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "resource_count": len(records),
        "resources_sha256": stage.digest_json(records),
    }
    (args.output_root / "bundle-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
