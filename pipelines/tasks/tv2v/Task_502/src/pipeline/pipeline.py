"""Deterministic TartanAir metric-depth heatmap overlay pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core import (
    TaskSample,
    compute_sample_fingerprint,
    resolve_clean_commit,
    sha256_file,
    validate_sample,
    write_json_create_only,
    write_sample,
)

from .config import (
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    load_config,
    load_quality_screen,
    load_source_index,
    load_source_manifest,
)
from .media import (
    audit_sample_media,
    candidate_depth_stats,
    render_candidate_media,
)
from .source import (
    Candidate,
    candidate_plan_records,
    candidate_record,
    cleanup_materialized_sources,
    discover_candidates,
    load_raw_manifest,
    materialize_sources,
    pair_manifest_sha256,
)

TASK_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
TASK_KEY = f"{TASK_ID}_{TASK_NAME}"
CANONICAL_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
VALIDATION_PREFIX = re.compile(
    rf"^validation/{re.escape(TASK_KEY)}/runs/[0-9a-f]{{64}}/"
    r"(gate-b|gate-c)/$"
)
FINAL_PREFIX = f"final/taxonomy/{TASK_KEY}/"


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 502 four-file V2V samples."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=TASK_ROOT / "config" / "sample.json",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        help=(
            "Read an extracted TartanAir fixture/source for diagnostic cataloging; "
            "formal generation requires --raw-manifest."
        ),
    )
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        help="Sealed Raw S3 object manifest produced by scripts/stage_raw.py.",
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=Path("/tmp/tv2v-task502-raw-cache"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/tmp/tv2v-task502-output"),
    )
    parser.add_argument(
        "--destination-s3-uri",
        help=(
            "Optional canonical versioned Validation or exact Final prefix. "
            "Writes are create-only and never overwrite."
        ),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-samples",
        type=int,
        help="Generate deterministic first N, including valid resumed samples.",
    )
    selection.add_argument(
        "--candidate-indices",
        nargs="+",
        type=int,
        help="Generate strictly increasing stable candidate indices.",
    )
    parser.add_argument(
        "--pipeline-commit",
        help="Full producing commit; must equal the clean checked-out HEAD.",
    )
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Inspect the deterministic source population without generating.",
    )
    parser.add_argument(
        "--prune-raw-cache",
        action="store_true",
        help=(
            "After each archive pair completes, remove its pipeline-owned "
            "archives and extraction cache to bound worker disk usage."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Run report; defaults to <output-root>/task502-run-report.json.",
    )
    return parser.parse_args()


def producing_commit(requested: str | None) -> str:
    head = resolve_clean_commit(REPOSITORY_ROOT)
    if requested is not None and requested != head:
        raise ValueError("--pipeline-commit must equal the clean checked-out HEAD")
    return head


def select_candidates(
    population: list[Any],
    *,
    num_samples: int | None,
    candidate_indices: list[int] | None,
) -> list[Any]:
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        return population[:num_samples]
    if candidate_indices is None:
        return population
    population_by_index = {record["index"]: record for record in population}
    if (
        candidate_indices != sorted(candidate_indices)
        or len(candidate_indices) != len(set(candidate_indices))
        or any(index not in population_by_index for index in candidate_indices)
    ):
        raise ValueError(
            "--candidate-indices must be unique, increasing, and retained"
        )
    return [population_by_index[index] for index in candidate_indices]


def metadata_for(
    candidate: Candidate,
    config: dict[str, Any],
    *,
    commit: str,
    depth_stats: dict[str, Any],
) -> dict[str, Any]:
    raw = candidate.source_pair.get("raw")
    if not isinstance(raw, dict) or set(raw) != {"image", "depth"}:
        raise ValueError("formal metadata requires pinned Raw S3 object identities")
    optional = {
        "environment": candidate.environment,
        "difficulty": candidate.difficulty,
        "trajectory": candidate.trajectory,
        "window": {
            "run_offset": candidate.offset,
            "first_frame": candidate.points[0].frame_id,
            "last_frame": candidate.points[-1].frame_id,
            "pair_manifest_sha256": pair_manifest_sha256(candidate),
        },
        "raw_objects": {
            role: {
                key: raw[role][key]
                for key in (
                    "path",
                    "s3_uri",
                    "version_id",
                    "bytes",
                    "sha256",
                )
            }
            for role in ("image", "depth")
        },
        "depth_content": depth_stats,
    }
    media = {
        "width": 640,
        "height": 480,
        "fps": config["fps"],
        "num_frames": config["frames_per_sample"],
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": SOURCE_DATASET,
            "split": config["source_split"],
            "sample_id": candidate.source_id,
            "uri": raw["image"]["s3_uri"].rsplit("/", 1)[0] + "/",
        },
        "media": {
            "input": {"file": "input_video.mp4", **media},
            "target": {"file": "target_video.mp4", **media},
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": config["pipeline_version"],
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_task_record(
    record: dict[str, Any],
    candidate: Candidate,
    config: dict[str, Any],
    *,
    expected_commit: str,
) -> None:
    depth_stats = candidate_depth_stats(candidate, config)
    expected = metadata_for(
        candidate,
        config,
        commit=expected_commit,
        depth_stats=depth_stats,
    )
    if record["metadata"] != expected:
        raise ValueError("Task 502 metadata differs from the source-bound contract")
    if record["prompt"] != config["prompt"]:
        raise ValueError("Task 502 prompt.txt differs from the exact Prompt")
    if record["media"]["input"] != record["media"]["target"]:
        raise ValueError("Task 502 Input and Target timing/geometry must match")


def render_candidate(
    candidate: Candidate,
    config: dict[str, Any],
    *,
    commit: str,
    output_root: Path,
) -> tuple[Path, dict[str, Any]]:
    destination = output_root / candidate.sample_id
    if destination.exists():
        record = validate_sample(destination, expected_commit=commit)
        try:
            validate_task_record(
                record,
                candidate,
                config,
                expected_commit=commit,
            )
        except ValueError as error:
            raise FileExistsError(
                f"local sample collision differs: {destination}"
            ) from error
        media_audit = audit_sample_media(candidate, config, destination)
        return destination, {
            "sample_id": candidate.sample_id,
            "status": "PASS",
            "files": record["files"],
            "depth_content": record["metadata"]["optional"]["depth_content"],
            "media_audit": media_audit,
            "_local_action": "skipped-valid-local",
        }

    workspace = Path(tempfile.mkdtemp(prefix=f"{candidate.sample_id}.render."))
    input_path = workspace / "input_video.mp4"
    target_path = workspace / "target_video.mp4"
    depth_stats = candidate_depth_stats(candidate, config)
    metadata = metadata_for(
        candidate,
        config,
        commit=commit,
        depth_stats=depth_stats,
    )
    try:
        render_candidate_media(
            candidate,
            config,
            input_path=input_path,
            target_path=target_path,
        )
        destination = write_sample(
            TaskSample(
                sample_id=candidate.sample_id,
                prompt=config["prompt"],
                input_video=input_path,
                target_video=target_path,
                metadata=metadata,
            ),
            output_root,
        )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    record = validate_sample(destination, expected_commit=commit)
    validate_task_record(
        record,
        candidate,
        config,
        expected_commit=commit,
    )
    media_audit = audit_sample_media(candidate, config, destination)
    return destination, {
        "sample_id": candidate.sample_id,
        "status": "PASS",
        "files": record["files"],
        "depth_content": depth_stats,
        "media_audit": media_audit,
        "_local_action": "generated",
    }


def _parse_destination(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("destination must be an S3 URI")
    prefix = parsed.path.strip("/")
    if prefix:
        prefix += "/"
    if prefix != FINAL_PREFIX and not VALIDATION_PREFIX.fullmatch(prefix):
        raise ValueError(
            "Task 502 destination must be a canonical versioned Validation "
            "prefix or the exact canonical Final prefix"
        )
    return parsed.netloc, prefix


def _object_digest(client: Any, bucket: str, key: str) -> tuple[str, int]:
    response = client.get_object(Bucket=bucket, Key=key)
    digest = hashlib.sha256()
    size = 0
    body = response["Body"]
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _head_or_none(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    from botocore.exceptions import ClientError

    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def publish_sample_create_only(
    sample_dir: Path,
    destination_s3_uri: str,
    *,
    client: Any,
) -> dict[str, Any]:
    from botocore.exceptions import ClientError

    validation = validate_sample(sample_dir)
    bucket, prefix = _parse_destination(destination_s3_uri)
    results = []
    for filename in CANONICAL_FILES:
        path = sample_dir / filename
        digest = validation["files"][filename]["sha256"]
        key = f"{prefix}{sample_dir.name}/{filename}"
        head = _head_or_none(client, bucket, key)
        if head is None:
            try:
                response = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=path.read_bytes(),
                    ContentLength=path.stat().st_size,
                    ServerSideEncryption="AES256",
                    Metadata={
                        "sha256": digest,
                        "sample-id": sample_dir.name,
                    },
                    IfNoneMatch="*",
                )
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") not in {
                    "PreconditionFailed",
                    "412",
                }:
                    raise
            else:
                version_id = response.get("VersionId")
                if not version_id:
                    raise RuntimeError(f"S3 write returned no VersionId: {key}")
            head = _head_or_none(client, bucket, key)
            if head is None:
                raise RuntimeError(f"S3 object absent after create attempt: {key}")
        if (
            int(head["ContentLength"]) != path.stat().st_size
            or head.get("Metadata", {}).get("sha256") != digest
        ):
            remote_digest, remote_size = _object_digest(client, bucket, key)
            if remote_digest != digest or remote_size != path.stat().st_size:
                raise FileExistsError(
                    f"existing S3 object differs; overwrite forbidden: s3://{bucket}/{key}"
                )
        version_id = head.get("VersionId")
        if not version_id:
            raise RuntimeError(f"S3 object has no VersionId: {key}")
        exact = client.head_object(Bucket=bucket, Key=key, VersionId=version_id)
        if int(exact["ContentLength"]) != path.stat().st_size:
            raise RuntimeError(f"exact S3 VersionId size differs: {key}")
        results.append(
            {
                "file": filename,
                "status": "PASS",
                "s3_uri": f"s3://{bucket}/{key}",
                "version_id": version_id,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "etag": exact["ETag"].strip('"'),
            }
        )
    return {
        "sample_id": sample_dir.name,
        "status": "PASS",
        "s3_prefix": f"s3://{bucket}/{prefix}{sample_dir.name}/",
        "objects": results,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    source_manifest = load_source_manifest(config, args.config)
    source_index = load_source_index(config, args.config, source_manifest)
    quality_screen = load_quality_screen(config, args.config)
    if args.raw_root is not None and not args.catalog_only:
        raise ValueError(
            "--raw-root is diagnostic-only; formal generation must materialize "
            "the exact Raw S3 VersionIds and verify archive sizes/SHA-256"
        )
    if args.raw_root is not None and args.prune_raw_cache:
        raise ValueError("--prune-raw-cache cannot remove a diagnostic --raw-root")
    raw_manifest = (
        load_raw_manifest(
            args.raw_manifest,
            source_manifest,
            source_manifest_sha256=config["source_manifest_sha256"],
        )
        if args.raw_manifest is not None
        else None
    )
    if args.raw_root is None and raw_manifest is None:
        raise ValueError("formal catalog/generation requires --raw-manifest")
    population = candidate_plan_records(
        source_manifest,
        config,
        source_index,
        quality_screen,
    )
    selected = select_candidates(
        population,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
    )
    if args.destination_s3_uri:
        _parse_destination(args.destination_s3_uri)
    report_path = args.report or args.output_root / "task502-run-report.json"
    report: dict[str, Any] = {
        "schema": "task502-generation-report/1",
        "task": TASK_KEY,
        "pipeline_version": config["pipeline_version"],
        "config_sha256": hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest(),
        "source_manifest_sha256": config["source_manifest_sha256"],
        "source_index_sha256": config["source_index_sha256"],
        "quality_screen_sha256": config["quality_screen_sha256"],
        "raw_manifest_sha256": (
            sha256_file(args.raw_manifest) if args.raw_manifest is not None else None
        ),
        "raw_s3_prefix": source_manifest["raw_s3_prefix"],
        "source_verification": (
            "unverified-local-catalog-only"
            if args.raw_root is not None
            else "pinned-raw-s3-version-size-sha256"
        ),
        "source_inventory": [
            {
                "environment": pair["environment"],
                "difficulty": pair["difficulty"],
                "archives": {
                    role: {key: pair[role][key] for key in ("path", "bytes", "sha256")}
                    for role in ("image", "depth")
                },
            }
            for pair in source_manifest["archive_pairs"]
        ],
        "source_candidate_count": config["expected_source_candidate_count"],
        "excluded_candidate_count": quality_screen["excluded_sample_count"],
        "candidate_count": len(population),
        "selected_count": len(selected),
        "quality_exclusions": quality_screen["excluded"],
        "deterministic_order": population,
        "destination_s3_uri": args.destination_s3_uri,
        "catalog_only": args.catalog_only,
        "producing_commit": None,
        "results": [],
    }
    if args.catalog_only and args.raw_root is not None:
        sources = materialize_sources(
            source_manifest,
            raw_manifest=raw_manifest,
            raw_root=args.raw_root,
            raw_cache=args.raw_cache,
        )
        discovered = discover_candidates(
            sources,
            config,
            source_index,
            quality_screen,
        )
        if [candidate_record(candidate) for candidate in discovered] != population:
            raise ValueError("diagnostic source population differs from frozen plan")
    if not args.catalog_only:
        commit = producing_commit(args.pipeline_commit)
        report["producing_commit"] = commit
        args.output_root.mkdir(parents=True, exist_ok=True)
        client = None
        generated_count = 0
        skipped_count = 0
        if args.destination_s3_uri:
            import boto3

            client = boto3.client("s3", region_name="us-east-2")
        selected_by_pair: dict[tuple[str, str], list[int]] = {}
        for record in selected:
            key = (record["environment"], record["difficulty"])
            selected_by_pair.setdefault(key, []).append(record["index"])
        for pair in source_manifest["archive_pairs"]:
            key = (pair["environment"], pair["difficulty"])
            indices = selected_by_pair.get(key)
            if not indices:
                continue
            sources = materialize_sources(
                source_manifest,
                raw_manifest=raw_manifest,
                raw_root=None,
                raw_cache=args.raw_cache,
                pair_keys={key},
            )
            try:
                candidates = discover_candidates(
                    sources,
                    config,
                    source_index,
                    quality_screen,
                    candidate_indices=set(indices),
                )
                population_by_index = {
                    record["index"]: record for record in population
                }
                if [candidate_record(candidate) for candidate in candidates] != [
                    population_by_index[index] for index in indices
                ]:
                    raise ValueError(
                        "materialized candidates differ from the frozen population"
                    )
                for candidate in candidates:
                    sample_dir, result = render_candidate(
                        candidate,
                        config,
                        commit=commit,
                        output_root=args.output_root,
                    )
                    action = result.pop("_local_action")
                    generated_count += action == "generated"
                    skipped_count += action == "skipped-valid-local"
                    if args.destination_s3_uri:
                        result["publication"] = publish_sample_create_only(
                            sample_dir,
                            args.destination_s3_uri,
                            client=client,
                        )
                    report["results"].append(result)
            finally:
                if args.prune_raw_cache:
                    cleanup_materialized_sources(
                        sources,
                        raw_cache=args.raw_cache,
                        prune_archives=True,
                    )
        if [row["sample_id"] for row in report["results"]] != [
            record["sample_id"] for record in selected
        ]:
            raise ValueError("generated result order differs from selection order")
    write_json_create_only(report_path, report)
    print(
        json.dumps(
            {
                "source_candidate_count": config["expected_source_candidate_count"],
                "excluded_candidate_count": quality_screen["excluded_sample_count"],
                "candidate_count": len(population),
                "selected_count": len(selected),
                "generated": 0 if args.catalog_only else generated_count,
                "skipped": 0 if args.catalog_only else skipped_count,
                "published": bool(args.destination_s3_uri),
                "catalog_only": args.catalog_only,
                "report": str(report_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
