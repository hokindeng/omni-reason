#!/usr/bin/env python3
"""Task 10 raw-to-V2V generation and eligibility-preflight pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core import (
    TaskSample,
    compute_sample_fingerprint,
    publish_sample,
    resolve_clean_commit,
    sample_exists,
    validate_sample,
    video_metadata,
    write_sample,
)

from .config import DEFAULT_CONFIG
from .preflight import run_preflight
from .render import (
    IDENTITY_RULE,
    IneligibleCandidateError,
    probe_video,
    render_candidate,
)
from .render_spec import DATASET_BY_SOURCE, prompt_for_source, render_spec_for_source
from .s3io import make_s3_client
from .sources import (
    EXPECTED_PLAN_COUNT,
    Candidate,
    PlannedCandidate,
    candidate_manifest,
    enumerate_candidate_plan,
    enumerate_candidates,
)

FORBIDDEN_PII_KEYS = {"first_name", "last_name", "short_name", "birthday"}
TOP_LEVEL_METADATA_ORDER = (
    "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_uri(candidate: PlannedCandidate | Candidate) -> str:
    if candidate.source == "skillcorner":
        member = f"{candidate.member_prefix}/{candidate.unit_id}_tracking_extrapolated.jsonl"
    elif candidate.source == "soccertrack":
        member = f"{candidate.member_prefix}/videos/{candidate.unit_id}.mp4"
    else:
        member = f"{candidate.member_prefix}/img1/000001.jpg"
    return f"{candidate.archive_uri}#{member}"


def _annotation_uri(candidate: PlannedCandidate | Candidate) -> str:
    if candidate.source == "skillcorner":
        member = f"{candidate.member_prefix}/{candidate.unit_id}_tracking_extrapolated.jsonl"
    elif candidate.source == "soccertrack":
        member = f"{candidate.member_prefix}/annotations/{candidate.unit_id}.csv"
    else:
        member = f"{candidate.member_prefix}/gt/gt.txt"
    return f"{candidate.archive_uri}#{member}"


def _source_sample_id(candidate: PlannedCandidate | Candidate, start: int) -> str:
    end = start + DEFAULT_CONFIG.max_frames - 1
    return f"{candidate.unit_id}__frames_{start:06d}_{end:06d}"


def _metadata(
    candidate: Candidate,
    rendered: dict[str, Any],
    sample_id: str,
    producing_commit: str,
) -> dict[str, Any]:
    expected_spec = render_spec_for_source(candidate.source, candidate.split)
    expected_prompt = prompt_for_source(candidate.source, candidate.split)
    if rendered.get("render_spec") != expected_spec or rendered.get("prompt") != expected_prompt:
        raise ValueError("renderer output disagrees with the approved Task 10 RenderSpec")
    input_media = video_metadata(rendered["input_video"])
    target_media = video_metadata(rendered["target_video"])
    start = int(rendered["window_start_frame"])
    task = {
        "id": DEFAULT_CONFIG.task_id,
        "name": DEFAULT_CONFIG.task_name,
        "modality": "v2v",
    }
    source = {
        "dataset": rendered["source_dataset"],
        "split": candidate.split,
        "sample_id": _source_sample_id(candidate, start),
        "uri": _source_uri(candidate),
    }
    optional = {
        "source_provenance": {
            "annotation_uri": _annotation_uri(candidate),
            "license": rendered["source_license"],
        },
        "window": {
            "start_frame": start,
            "end_frame": start + DEFAULT_CONFIG.max_frames - 1,
            "num_frames": DEFAULT_CONFIG.max_frames,
            "window_index": int(rendered.get("window_index", 0)),
            "stride_frames": DEFAULT_CONFIG.max_frames,
        },
        "identity_canonicalization": rendered["identity_canonicalization"],
        "render_spec": expected_spec,
        "annotations": {
            "kind": rendered["annotation_kind"],
            "rendered_instances": int(rendered["annotation_count"]),
        },
    }
    if rendered.get("source_geometry") is not None:
        optional["source_geometry"] = rendered["source_geometry"]
    if rendered.get("crop") is not None:
        optional["crop"] = rendered["crop"]
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {"file": "input_video.mp4", **input_media},
            "target": {"file": "target_video.mp4", **target_media},
        },
        "pipeline": {
            "name": "Task_10_sports_analysis_data-pipeline",
            "version": DEFAULT_CONFIG.pipeline_version,
            "commit": producing_commit,
        },
        "optional": optional,
    }
    metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
    return metadata


def _contains_forbidden_pii_key(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(FORBIDDEN_PII_KEYS & {str(key).lower() for key in value}) or any(
            _contains_forbidden_pii_key(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_pii_key(item) for item in value)
    return False


def _require_exact_key_order(value: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    if tuple(value) != keys:
        raise ValueError(f"{context} keys must be in canonical order {list(keys)}")


def _validate_canonical_metadata_profile(metadata: dict[str, Any]) -> None:
    """Enforce the workflow 2.0.0 canonical serialized presentation."""
    _require_exact_key_order(metadata, TOP_LEVEL_METADATA_ORDER, "metadata")
    _require_exact_key_order(metadata["task"], ("id", "name", "modality"), "metadata.task")
    _require_exact_key_order(
        metadata["source"], ("dataset", "split", "sample_id", "uri"), "metadata.source"
    )
    _require_exact_key_order(metadata["media"], ("input", "target"), "metadata.media")
    for role in ("input", "target"):
        _require_exact_key_order(
            metadata["media"][role],
            ("file", "width", "height", "fps", "num_frames"),
            f"metadata.media.{role}",
        )
    _require_exact_key_order(
        metadata["pipeline"], ("name", "version", "commit"), "metadata.pipeline"
    )
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must always be an object")
    _require_exact_key_order(
        metadata["identity"], ("sample_fingerprint",), "metadata.identity"
    )


def _validate_task_metadata_and_prompt(
    metadata: dict[str, Any],
    prompt: str,
    *,
    expected_commit: str | None = None,
) -> str:
    _validate_canonical_metadata_profile(metadata)
    if metadata["task"] != {
        "id": DEFAULT_CONFIG.task_id,
        "name": DEFAULT_CONFIG.task_name,
        "modality": "v2v",
    }:
        raise ValueError("metadata.task does not identify Task 10 sports analysis")
    if metadata["pipeline"].get("name") != "Task_10_sports_analysis_data-pipeline" or (
        metadata["pipeline"].get("version") != DEFAULT_CONFIG.pipeline_version
    ):
        raise ValueError("Task 10 metadata has the wrong pipeline identity")
    commit = metadata["pipeline"].get("commit", "")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Task 10 metadata must bind a full producing commit")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("Task 10 metadata does not bind the expected producing commit")
    if _contains_forbidden_pii_key(metadata):
        raise ValueError("Task 10 metadata contains a forbidden SkillCorner PII field")
    sample_id = metadata["sample_id"]
    candidate_index = int(sample_id.rsplit("_", 1)[1])
    candidates = enumerate_candidates()
    if candidate_index >= len(candidates):
        raise ValueError("Task 10 sample ID is outside the frozen candidate manifest")
    candidate = candidates[candidate_index]
    if sample_id != DEFAULT_CONFIG.sample_id(candidate.index):
        raise ValueError("Task 10 sample ID disagrees with the frozen candidate slot")
    source_key = candidate.source
    optional = metadata["optional"]
    window = optional.get("window", {})
    if (
        window.get("num_frames") != DEFAULT_CONFIG.max_frames
        or not isinstance(window.get("start_frame"), int)
        or window.get("end_frame") != window["start_frame"] + DEFAULT_CONFIG.max_frames - 1
    ):
        raise ValueError("Task 10 metadata has an invalid 120-frame window")
    if candidate.window_start is not None and window["start_frame"] != candidate.window_start:
        raise ValueError("Task 10 metadata window disagrees with the frozen eligible manifest")
    expected_source = {
        "dataset": DATASET_BY_SOURCE[source_key],
        "split": candidate.split,
        "sample_id": _source_sample_id(candidate, window["start_frame"]),
        "uri": _source_uri(candidate),
    }
    if metadata["source"] != expected_source:
        raise ValueError("Task 10 metadata disagrees with the frozen source candidate")
    if prompt != prompt_for_source(source_key, candidate.split):
        raise ValueError("Task 10 prompt does not match the approved source RenderSpec")
    if optional.get("render_spec") != render_spec_for_source(source_key, candidate.split):
        raise ValueError("Task 10 metadata has the wrong source RenderSpec")
    if candidate.crop is None:
        if "crop" in optional:
            raise ValueError("Task 10 full-frame sample must not declare a sample crop")
    elif optional.get("crop") != candidate.crop:
        raise ValueError("Task 10 metadata crop disagrees with the frozen eligible manifest")
    if optional.get("source_geometry") != candidate.source_geometry:
        raise ValueError(
            "Task 10 metadata source geometry disagrees with the frozen eligible manifest"
        )
    canonical_identity = optional.get("identity_canonicalization", {})
    if (
        canonical_identity.get("label_count") != candidate.canonical_label_count
        or canonical_identity.get("assignment_digest") != candidate.assignment_digest
    ):
        raise ValueError(
            "Task 10 canonical identity disagrees with the frozen eligible manifest"
        )
    source_provenance = optional.get("source_provenance", {})
    if not source_provenance.get("annotation_uri") or not source_provenance.get("license"):
        raise ValueError("Task 10 metadata must record annotation and license provenance")
    if source_provenance["annotation_uri"] != _annotation_uri(candidate):
        raise ValueError("Task 10 metadata has the wrong annotation provenance URI")
    return source_key


def _task_sample_exists(
    sample_id: str,
    s3_uri: str,
    client,
    *,
    expected_commit: str,
) -> bool:
    if not sample_exists(
        sample_id,
        s3_uri,
        expected_commit=expected_commit,
        s3_client=client,
    ):
        return False
    parsed = urlparse(s3_uri)
    prefix = f"{parsed.path.strip('/')}/{sample_id}"
    metadata_body = client.get_object(
        Bucket=parsed.netloc, Key=f"{prefix}/metadata.json"
    )["Body"].read()
    prompt_body = client.get_object(
        Bucket=parsed.netloc, Key=f"{prefix}/prompt.txt"
    )["Body"].read()
    metadata = json.loads(metadata_body.decode("utf-8"))
    _validate_task_metadata_and_prompt(
        metadata,
        prompt_body.decode("utf-8").strip(),
        expected_commit=expected_commit,
    )
    return True


def validate_task_sample(
    sample_dir: Path,
    *,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    """Enforce the Gate-A-approved Task 10 relationship after shared validation."""
    sample_dir = Path(sample_dir)
    validate_sample(
        sample_dir,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    _validate_task_metadata_and_prompt(
        metadata,
        prompt,
        expected_commit=expected_commit,
    )
    optional = metadata["optional"]
    if optional.get("window", {}).get("num_frames") != DEFAULT_CONFIG.max_frames:
        raise ValueError("Task 10 metadata must declare exactly 120 frames")
    identity = optional.get("identity_canonicalization", {})
    if identity.get("rule") != IDENTITY_RULE:
        raise ValueError("Task 10 metadata has the wrong identity canonicalization rule")
    if not isinstance(identity.get("label_count"), int) or identity["label_count"] <= 0:
        raise ValueError("Task 10 metadata must declare a positive canonical label count")
    assignment_digest = identity.get("assignment_digest", "")
    if not isinstance(assignment_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", assignment_digest):
        raise ValueError("Task 10 metadata must declare the canonical assignment digest")
    if optional.get("annotations", {}).get("rendered_instances", 0) <= 0:
        raise ValueError("Task 10 target must contain rendered tracking annotations")

    input_media = video_metadata(sample_dir / "input_video.mp4")
    target_media = video_metadata(sample_dir / "target_video.mp4")
    if input_media != target_media:
        raise ValueError("Task 10 input and target must have identical media properties")
    if input_media["num_frames"] != DEFAULT_CONFIG.max_frames:
        raise ValueError("Task 10 input and target must each contain exactly 120 frames")
    for role in ("input", "target"):
        details = probe_video(sample_dir / f"{role}_video.mp4")
        if details["codec"] != "h264" or details["pixel_format"] != "yuv420p":
            raise ValueError(f"Task 10 {role} must be H.264/YUV420P")
        if details["width"] % 2 or details["height"] % 2:
            raise ValueError(f"Task 10 {role} dimensions must be even")
    if _sha256(sample_dir / "input_video.mp4") == _sha256(sample_dir / "target_video.mp4"):
        raise ValueError("Task 10 target must not be byte-identical to input")
    return metadata


def _parse_indices(text: str) -> list[int]:
    try:
        values = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample indices must be comma-separated integers") from error
    if not values or values[0] < 0:
        raise argparse.ArgumentTypeError("sample indices must be non-negative")
    return values


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unavailable"


def _repository_root() -> Path:
    result = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return Path(result.stdout.strip()).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-samples", type=int, default=None,
        help="process the first N preflight-frozen eligible outputs, including valid skips",
    )
    parser.add_argument(
        "--sample-indices", type=_parse_indices, default=None,
        help="bounded review selection by frozen global indices, e.g. 2,28,29,32,58",
    )
    parser.add_argument("--out", type=Path, default=Path("task10_output"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/task10"))
    parser.add_argument("--profile", default=None, help="optional AWS profile name")
    parser.add_argument(
        "--publish-uri", default=None,
        help="optional S3 prefix; validation branches must use commit-bound validation/, never Final",
    )
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-report", type=Path, default=None)
    parser.add_argument("--eligible-manifest", type=Path, default=None)
    parser.add_argument("--implementation-commit", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.num_samples is not None and args.sample_indices is not None:
        parser.error("choose either --num-samples or --sample-indices")
    if args.preflight_only and (args.num_samples is not None or args.sample_indices is not None):
        parser.error("preflight always inspects all frozen slots")
    if args.preflight_only and args.publish_uri is not None:
        parser.error("preflight is read-only and cannot use --publish-uri")
    if args.preflight_report is not None and not args.preflight_only:
        parser.error("--preflight-report requires --preflight-only")
    if args.eligible_manifest is not None and not args.preflight_only:
        parser.error("--eligible-manifest requires --preflight-only")
    if args.implementation_commit is not None and not args.preflight_only:
        parser.error("--implementation-commit requires --preflight-only")
    if args.manifest_only and args.publish_uri is not None:
        parser.error("--manifest-only cannot use --publish-uri")

    repository_root = _repository_root()
    cache_dir = args.cache_dir.expanduser().resolve()
    output_root = args.out.expanduser().resolve()
    producing_commit = None
    if not args.preflight_only and not args.manifest_only:
        producing_commit = resolve_clean_commit(repository_root)
        if cache_dir.is_relative_to(repository_root) or output_root.is_relative_to(repository_root):
            parser.error("formal generation cache/output paths must be outside the repository")
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        client = make_s3_client(args.profile, DEFAULT_CONFIG.region)
        plan = enumerate_candidate_plan()
        if len(plan) != EXPECTED_PLAN_COUNT:
            raise RuntimeError(f"expected 856 planned candidates, found {len(plan)}")
        report, eligible_manifest = run_preflight(
            client, plan, cache_dir, args.implementation_commit or _git_head()
        )
        report_path = (args.preflight_report or output_root / "eligibility_preflight.json").resolve()
        eligible_path = (
            args.eligible_manifest or output_root / "eligible_manifest.json"
        ).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        eligible_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        eligible_path.write_text(
            json.dumps(eligible_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "preflight_report": str(report_path),
            "eligible_manifest": str(eligible_path),
            **report["summary"],
        }))
        return 0

    candidates = enumerate_candidates()
    manifest_path = output_root / "candidate_manifest.json"
    manifest_path.write_text(
        json.dumps(candidate_manifest(candidates), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.manifest_only:
        print(json.dumps({"candidate_count": len(candidates), "manifest": str(manifest_path)}))
        return 0
    client = make_s3_client(args.profile, DEFAULT_CONFIG.region)

    if args.sample_indices is not None:
        missing = [index for index in args.sample_indices if index >= len(candidates)]
        if missing:
            parser.error(f"sample indices out of range: {missing}")
        selected = [candidates[index] for index in args.sample_indices]
    elif args.num_samples is not None:
        selected = candidates[: args.num_samples]
    else:
        selected = candidates

    rendered_count = local_reused = remote_skipped = published_count = 0
    for candidate in selected:
        assert producing_commit is not None
        sample_id = DEFAULT_CONFIG.sample_id(candidate.index)
        sample_dir = output_root / sample_id
        if args.publish_uri and _task_sample_exists(
            sample_id,
            args.publish_uri,
            client,
            expected_commit=producing_commit,
        ):
            print(f"[skip remote] {sample_id}")
            remote_skipped += 1
            continue
        if sample_dir.exists() and any(sample_dir.iterdir()):
            validate_task_sample(sample_dir, expected_commit=producing_commit)
            print(f"[skip local] {sample_id}")
            local_reused += 1
        else:
            try:
                with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary:
                    rendered = render_candidate(client, candidate, cache_dir, Path(temporary))
                    metadata = _metadata(
                        candidate,
                        rendered,
                        sample_id,
                        producing_commit,
                    )
                    output = write_sample(
                        TaskSample(
                            sample_id=sample_id,
                            prompt=rendered["prompt"],
                            input_video=rendered["input_video"],
                            target_video=rendered["target_video"],
                            metadata=metadata,
                        ),
                        output_root,
                    )
                    validate_task_sample(output, expected_commit=producing_commit)
            except IneligibleCandidateError as error:
                raise RuntimeError(
                    f"frozen eligible candidate became ineligible: {sample_id}: {error}"
                ) from error
            print(f"[rendered] {sample_id} {candidate.source}/{candidate.split}/{candidate.unit_id}")
            rendered_count += 1
        if args.publish_uri:
            validate_task_sample(sample_dir, expected_commit=producing_commit)
            published_uri = publish_sample(
                sample_dir,
                args.publish_uri,
                expected_commit=producing_commit,
                s3_client=client,
            )
            if not _task_sample_exists(
                sample_id,
                args.publish_uri,
                client,
                expected_commit=producing_commit,
            ):
                raise RuntimeError(f"remote verification failed: {published_uri}")
            print(f"[published] {published_uri}")
            published_count += 1
    print(json.dumps({
        "selected_slots": len(selected),
        "rendered": rendered_count,
        "local_reused": local_reused,
        "published": published_count,
        "remote_skipped": remote_skipped,
        "excluded": [],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
