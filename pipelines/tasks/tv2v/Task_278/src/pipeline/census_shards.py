"""Deterministic multi-worker census planning, publication, and merge."""

from __future__ import annotations

import base64
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse

from botocore.exceptions import ClientError

from . import config
from .media import sha256_file
from .sources import SourceDescriptor, stream_full_candidate_census


LEDGER_FILES = {
    "candidate_ledger": "candidate-ledger.jsonl",
    "window_audit": "window-audit.jsonl",
    "episode_audit": "episode-audit.jsonl",
}


def _canonical_json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    if pretty:
        return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def shard_bounds(total: int, shard_count: int, shard_index: int) -> tuple[int, int]:
    if total < 1:
        raise ValueError("catalog must contain at least one episode")
    if shard_count not in {2, 3}:
        raise ValueError("formal census requires exactly two or three shards")
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard index is outside the plan")
    return total * shard_index // shard_count, total * (shard_index + 1) // shard_count


def _validate_complete_catalog(descriptors: list[SourceDescriptor]) -> None:
    if len(descriptors) != config.EXPECTED_SOURCE_EPISODES:
        raise ValueError("census plan does not bind the complete Raw catalog")
    if [row.ordinal for row in descriptors] != list(range(len(descriptors))):
        raise ValueError("Raw catalog source ordinals are not contiguous")
    episode_ids = [row.episode_id for row in descriptors]
    if episode_ids != sorted(episode_ids) or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Raw catalog episode identity/order is not canonical")


def build_census_plan(
    descriptors: Iterable[SourceDescriptor],
    *,
    source_inventory_sha256: str,
    producing_commit: str,
    shard_count: int,
    workers_per_shard: int,
) -> dict[str, Any]:
    ordered = sorted(descriptors, key=lambda row: row.ordinal)
    _validate_complete_catalog(ordered)
    if len(source_inventory_sha256) != 64:
        raise ValueError("source inventory SHA-256 is invalid")
    if len(producing_commit) != 40:
        raise ValueError("producing commit is invalid")
    if workers_per_shard != 32:
        raise ValueError("formal census requires exactly 32 workers per shard")
    shards = []
    for shard_index in range(shard_count):
        start, end = shard_bounds(len(ordered), shard_count, shard_index)
        shards.append(
            {
                "shard_index": shard_index,
                "source_ordinal_start_inclusive": start,
                "source_ordinal_end_exclusive": end,
                "episode_count": end - start,
                "first_episode_id": ordered[start].episode_id,
                "last_episode_id": ordered[end - 1].episode_id,
            }
        )
    identity = {
        "schema": "task278-census-plan/1",
        "task_id": config.TASK_ID,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "source_inventory_sha256": source_inventory_sha256,
        "raw_bundle_sha256": config.RAW_BUNDLE_SHA256,
        "raw_episode_count": len(ordered),
        "partition_rule": "contiguous-source-ordinal-v1",
        "shard_count": shard_count,
        "workers_per_shard": workers_per_shard,
        "shards": shards,
    }
    run_id = _sha256_bytes(_canonical_json_bytes(identity))
    return {
        **identity,
        "run_id": run_id,
        "s3_uri": f"{config.CENSUS_S3_ROOT}/{run_id}",
    }


def select_census_shard(
    descriptors: Iterable[SourceDescriptor], plan: dict[str, Any], shard_index: int
) -> list[SourceDescriptor]:
    ordered = sorted(descriptors, key=lambda row: row.ordinal)
    _validate_complete_catalog(ordered)
    expected_plan = build_census_plan(
        ordered,
        source_inventory_sha256=str(plan["source_inventory_sha256"]),
        producing_commit=str(plan["producing_commit"]),
        shard_count=int(plan["shard_count"]),
        workers_per_shard=int(plan["workers_per_shard"]),
    )
    if plan != expected_plan:
        raise ValueError("census plan content or run identity drifted")
    start, end = shard_bounds(len(ordered), int(plan["shard_count"]), shard_index)
    selected = ordered[start:end]
    if [row.ordinal for row in selected] != list(range(start, end)):
        raise ValueError("selected census shard is not contiguous")
    return selected


def _head_published_file(
    client, *, bucket: str, key: str, path: Path
) -> dict[str, Any]:
    sha256 = sha256_file(path)
    checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
    head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    version_id = head.get("VersionId")
    if (
        int(head["ContentLength"]) != path.stat().st_size
        or head.get("ChecksumSHA256") != checksum
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != sha256
        or not isinstance(version_id, str)
        or not version_id
    ):
        raise FileExistsError(
            f"existing S3 object is not the exact immutable artifact: s3://{bucket}/{key}"
        )
    return {
        "uri": f"s3://{bucket}/{key}",
        "bytes": path.stat().st_size,
        "sha256": sha256,
        "checksum_sha256": checksum,
        "server_side_encryption": "AES256",
        "version_id": version_id,
    }


def publish_file_create_only(
    path: Path, uri: str, *, client, content_type: str
) -> dict[str, Any]:
    """Publish or resume an exact object without ever overwriting a key."""

    bucket, key = _parse_s3_uri(uri)
    try:
        return _head_published_file(client, bucket=bucket, key=key, path=path)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {
            "404",
            "NoSuchKey",
            "NotFound",
        }:
            raise
    sha256 = sha256_file(path)
    checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
    try:
        with path.open("rb") as body:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                ServerSideEncryption="AES256",
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=checksum,
                Metadata={"sha256": sha256, "task-id": config.TASK_ID},
                IfNoneMatch="*",
            )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"PreconditionFailed", "412"}:
            return _head_published_file(client, bucket=bucket, key=key, path=path)
        raise
    version_id = response.get("VersionId")
    receipt = _head_published_file(client, bucket=bucket, key=key, path=path)
    if receipt["version_id"] != version_id:
        raise RuntimeError(f"S3 write/readback VersionId mismatch: {uri}")
    return receipt


def _write_new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_canonical_json_bytes(value, pretty=True))


def run_census_shard(
    descriptors: Iterable[SourceDescriptor],
    *,
    plan: dict[str, Any],
    shard_index: int,
    cache_root: Path,
    artifact_root: Path,
    client,
    aws_profile: str | None = None,
) -> dict[str, Any]:
    selected = select_census_shard(descriptors, plan, shard_index)
    artifact_root.mkdir(parents=True, exist_ok=True)
    plan_path = artifact_root / "plan.json"
    _write_new_json(plan_path, plan)
    plan_receipt = publish_file_create_only(
        plan_path,
        f"{plan['s3_uri']}/plan.json",
        client=client,
        content_type="application/json",
    )
    ledger_root = artifact_root / "ledgers"
    census, artifacts = stream_full_candidate_census(
        selected,
        cache_root=cache_root,
        artifact_root=ledger_root,
        workers=int(plan["workers_per_shard"]),
        aws_profile=aws_profile,
    )
    expected_shard = plan["shards"][shard_index]
    if census["raw_episode_count"] != expected_shard["episode_count"]:
        raise ValueError("shard census did not audit its exact episode range")
    shard_uri = f"{plan['s3_uri']}/shards/shard-{shard_index:02d}"
    artifact_receipts: dict[str, dict[str, Any]] = {}
    for name, filename in LEDGER_FILES.items():
        local_path = Path(artifacts[name]["path"])
        receipt = publish_file_create_only(
            local_path,
            f"{shard_uri}/{filename}",
            client=client,
            content_type="application/x-ndjson",
        )
        if (
            receipt["bytes"] != artifacts[name]["bytes"]
            or receipt["sha256"] != artifacts[name]["sha256"]
        ):
            raise ValueError("published ledger identity disagrees with local census")
        artifact_receipts[name] = {**receipt, "rows": artifacts[name]["rows"]}
    result = {
        "schema": "task278-census-shard-result/1",
        "result": "PASS",
        "run_id": plan["run_id"],
        "producing_commit": plan["producing_commit"],
        "source_inventory_sha256": plan["source_inventory_sha256"],
        "shard": expected_shard,
        "workers": plan["workers_per_shard"],
        "census": census,
        "plan_object": plan_receipt,
        "artifacts": artifact_receipts,
    }
    result_path = artifact_root / "shard-result.json"
    _write_new_json(result_path, result)
    result_receipt = publish_file_create_only(
        result_path,
        f"{shard_uri}/shard-result.json",
        client=client,
        content_type="application/json",
    )
    return {**result, "result_object": result_receipt}


def _download_bound_file(receipt: dict[str, Any], destination: Path, *, client) -> None:
    bucket, key = _parse_s3_uri(str(receipt["uri"]))
    response = client.get_object(
        Bucket=bucket,
        Key=key,
        VersionId=str(receipt["version_id"]),
        ChecksumMode="ENABLED",
    )
    if response.get("VersionId") != receipt["version_id"]:
        raise ValueError("downloaded census object VersionId drifted")
    with destination.open("xb") as handle:
        while True:
            block = response["Body"].read(1024 * 1024)
            if not block:
                break
            handle.write(block)
    if (
        destination.stat().st_size != receipt["bytes"]
        or sha256_file(destination) != receipt["sha256"]
        or response.get("ChecksumSHA256") != receipt["checksum_sha256"]
        or response.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError("downloaded census object failed immutable identity checks")


def _read_json_object(uri: str, *, client) -> tuple[dict[str, Any], dict[str, Any]]:
    bucket, key = _parse_s3_uri(uri)
    response = client.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    body = response["Body"].read()
    version_id = response.get("VersionId")
    sha256 = _sha256_bytes(body)
    checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
    if (
        not isinstance(version_id, str)
        or not version_id
        or response.get("ChecksumSHA256") != checksum
        or response.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError(f"census JSON object failed immutable identity checks: {uri}")
    return json.loads(body.decode("utf-8")), {
        "uri": uri,
        "bytes": len(body),
        "sha256": sha256,
        "checksum_sha256": checksum,
        "server_side_encryption": "AES256",
        "version_id": version_id,
    }


def _jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSONL row {path.name}:{line_number}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(
                    f"JSONL row is not an object: {path.name}:{line_number}"
                )
            yield row


def _sum_dict(destination: dict[str, int], source: dict[str, Any]) -> None:
    for key, count in source.items():
        destination[key] = destination.get(key, 0) + int(count)


def _validate_and_merge_shard(
    shard_dir: Path,
    shard_result: dict[str, Any],
    expected_descriptors: list[SourceDescriptor],
    output_files: dict[str, Any],
) -> dict[str, Any]:
    expected_ordinals = [row.ordinal for row in expected_descriptors]
    start = expected_ordinals[0]
    end = expected_ordinals[-1] + 1
    candidate_iterator = iter(_jsonl_rows(shard_dir / LEDGER_FILES["candidate_ledger"]))
    next_candidate = next(candidate_iterator, None)
    candidate_count = 0
    window_count = 0
    blocked_count = 0
    prompt_incompatible_count = 0
    counts_by_candidate: dict[str, int] = {}
    rejection_counts: dict[str, int] = {}
    previous_window_key: tuple[int, int] | None = None
    for window in _jsonl_rows(shard_dir / LEDGER_FILES["window_audit"]):
        key = (int(window["source_ordinal"]), int(window["structural_window_index"]))
        if (
            not start <= key[0] < end
            or previous_window_key is not None
            and key <= previous_window_key
        ):
            raise ValueError("window ledger order/range is invalid")
        previous_window_key = key
        output_files["window_audit"].write(_canonical_json_bytes(window) + b"\n")
        window_count += 1
        if bool(window["usable"]):
            if next_candidate is None:
                raise ValueError("usable window has no candidate ledger row")
            candidate_key = (
                int(next_candidate["source_ordinal"]),
                int(next_candidate["structural_window_index"]),
            )
            if (
                candidate_key != key
                or next_candidate["candidate_index"] != window["candidate_index"]
            ):
                raise ValueError("candidate ledger does not align with usable windows")
            output_files["candidate_ledger"].write(
                _canonical_json_bytes(next_candidate) + b"\n"
            )
            candidate_count += 1
            category = (
                f"{next_candidate['freeze_length']}:{next_candidate['action_category']}"
            )
            counts_by_candidate[category] = counts_by_candidate.get(category, 0) + 1
            next_candidate = next(candidate_iterator, None)
        else:
            blocked_count += 1
            reason = str(window["rejection_reason"])
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            if reason == "unsupported-prompt-control":
                prompt_incompatible_count += 1
    if next_candidate is not None:
        raise ValueError("candidate ledger has rows without usable windows")

    episode_count = 0
    structural_from_episodes = 0
    candidate_from_episodes = 0
    blocked_from_episodes = 0
    rejection_from_episodes: dict[str, int] = {}
    for expected, episode in zip(
        expected_descriptors,
        _jsonl_rows(shard_dir / LEDGER_FILES["episode_audit"]),
        strict=True,
    ):
        if (
            episode["source_ordinal"] != expected.ordinal
            or episode["episode_id"] != expected.episode_id
        ):
            raise ValueError("episode ledger does not match the frozen Raw catalog")
        output_files["episode_audit"].write(_canonical_json_bytes(episode) + b"\n")
        episode_count += 1
        structural_from_episodes += int(episode["structural_windows"])
        candidate_from_episodes += int(episode["eligible_windows"])
        blocked_from_episodes += int(episode["blocked_windows"])
        _sum_dict(rejection_from_episodes, episode["rejections_by_reason"])
    if episode_count != len(expected_descriptors):
        raise ValueError("episode ledger row count is incomplete")
    if (
        structural_from_episodes != window_count
        or candidate_from_episodes != candidate_count
        or blocked_from_episodes != blocked_count
        or rejection_from_episodes != rejection_counts
    ):
        raise ValueError("episode/window/candidate ledgers do not balance")
    observed = {
        "raw_episode_count": episode_count,
        "candidate_count": candidate_count,
        "structural_window_count": window_count,
        "blocked_window_count": blocked_count,
        "unknown_window_count": 0,
        "prompt_incompatible_window_count": prompt_incompatible_count,
        "counts_by_freeze_length_and_action_category": dict(
            sorted(counts_by_candidate.items())
        ),
        "counts_by_rejection_reason": dict(sorted(rejection_counts.items())),
    }
    for key, value in observed.items():
        if shard_result["census"][key] != value:
            raise ValueError(f"shard result census disagrees with ledgers: {key}")
    return observed


def merge_census_shards(
    descriptors: Iterable[SourceDescriptor],
    *,
    plan: dict[str, Any],
    output_root: Path,
    client,
) -> dict[str, Any]:
    ordered = sorted(descriptors, key=lambda row: row.ordinal)
    published_plan, plan_object = _read_json_object(
        f"{plan['s3_uri']}/plan.json", client=client
    )
    if published_plan != plan:
        raise ValueError("published census plan disagrees with the locally frozen plan")
    selected_all = [
        select_census_shard(ordered, plan, index)
        for index in range(int(plan["shard_count"]))
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    merged_root = output_root / "merged"
    download_root = output_root / "downloaded-shards"
    merged_root.mkdir(parents=True, exist_ok=False)
    download_root.mkdir(parents=True, exist_ok=False)
    merged_paths = {
        name: merged_root / filename for name, filename in LEDGER_FILES.items()
    }
    totals = {
        "raw_episode_count": 0,
        "candidate_count": 0,
        "structural_window_count": 0,
        "blocked_window_count": 0,
        "unknown_window_count": 0,
        "prompt_incompatible_window_count": 0,
    }
    candidate_counts: dict[str, int] = {}
    rejection_counts: dict[str, int] = {}
    shard_objects = []
    with ExitStack() as stack:
        output_files = {
            name: stack.enter_context(path.open("xb"))
            for name, path in merged_paths.items()
        }
        for shard_index, expected_descriptors in enumerate(selected_all):
            shard_uri = f"{plan['s3_uri']}/shards/shard-{shard_index:02d}"
            shard_result, result_object = _read_json_object(
                f"{shard_uri}/shard-result.json", client=client
            )
            if (
                shard_result.get("schema") != "task278-census-shard-result/1"
                or shard_result.get("result") != "PASS"
                or shard_result.get("run_id") != plan["run_id"]
                or shard_result.get("producing_commit") != plan["producing_commit"]
                or shard_result.get("source_inventory_sha256")
                != plan["source_inventory_sha256"]
                or shard_result.get("shard") != plan["shards"][shard_index]
                or shard_result.get("workers") != plan["workers_per_shard"]
                or shard_result.get("plan_object") != plan_object
            ):
                raise ValueError("shard result identity disagrees with census plan")
            shard_dir = download_root / f"shard-{shard_index:02d}"
            shard_dir.mkdir()
            for name, filename in LEDGER_FILES.items():
                expected_rows = {
                    "candidate_ledger": shard_result["census"]["candidate_count"],
                    "window_audit": shard_result["census"]["structural_window_count"],
                    "episode_audit": shard_result["census"]["raw_episode_count"],
                }[name]
                if shard_result["artifacts"][name].get("rows") != expected_rows:
                    raise ValueError(
                        "shard artifact receipt row count disagrees with census"
                    )
                _download_bound_file(
                    shard_result["artifacts"][name], shard_dir / filename, client=client
                )
            observed = _validate_and_merge_shard(
                shard_dir, shard_result, expected_descriptors, output_files
            )
            for key in totals:
                totals[key] += int(observed[key])
            _sum_dict(
                candidate_counts,
                observed["counts_by_freeze_length_and_action_category"],
            )
            _sum_dict(rejection_counts, observed["counts_by_rejection_reason"])
            shard_objects.append(result_object)
    if (
        totals["raw_episode_count"] != config.EXPECTED_SOURCE_EPISODES
        or totals["candidate_count"] + totals["blocked_window_count"]
        != totals["structural_window_count"]
        or totals["unknown_window_count"] != 0
    ):
        raise ValueError("merged complete census does not balance")
    artifacts: dict[str, dict[str, Any]] = {}
    merged_uri = f"{plan['s3_uri']}/merged"
    row_keys = {
        "candidate_ledger": "candidate_count",
        "window_audit": "structural_window_count",
        "episode_audit": "raw_episode_count",
    }
    for name, filename in LEDGER_FILES.items():
        receipt = publish_file_create_only(
            merged_paths[name],
            f"{merged_uri}/{filename}",
            client=client,
            content_type="application/x-ndjson",
        )
        artifacts[name] = {**receipt, "rows": totals[row_keys[name]]}
    census = {
        "schema": "task278-candidate-census/2",
        **totals,
        "window_frames": config.WINDOW_FRAMES,
        "window_stride": config.WINDOW_STRIDE,
        "counts_by_freeze_length_and_action_category": dict(
            sorted(candidate_counts.items())
        ),
        "counts_by_rejection_reason": dict(sorted(rejection_counts.items())),
    }
    result = {
        "schema": "task278-census-merged-result/1",
        "result": "PASS",
        "run_id": plan["run_id"],
        "producing_commit": plan["producing_commit"],
        "source_inventory_sha256": plan["source_inventory_sha256"],
        "partition_rule": plan["partition_rule"],
        "shard_count": plan["shard_count"],
        "workers_per_shard": plan["workers_per_shard"],
        "plan_object": plan_object,
        "census": census,
        "shard_result_objects": shard_objects,
        "artifacts": artifacts,
    }
    result_path = merged_root / "merged-result.json"
    _write_new_json(result_path, result)
    result_receipt = publish_file_create_only(
        result_path,
        f"{merged_uri}/merged-result.json",
        client=client,
        content_type="application/json",
    )
    return {**result, "result_object": result_receipt}
