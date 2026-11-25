"""Build aligned RGB-to-GelSight videos from the complete official VisGel release."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import numpy as np

from core.base import TaskSample, probe_video, validate_sample, write_sample
from .config import (
    EXPECTED_PAIRED_FRAMES,
    EXPECTED_SAMPLE_COUNT,
    FPS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_ARCHIVES,
    SOURCE_CENSUS,
    SOURCE_SEMANTIC_ANNOTATIONS,
    TASK_ID,
    TASK_NAME,
    TARGET_DEFORMATION_ACTIVE_SCORE,
    TARGET_DEFORMATION_AUDIT_SIZE,
    TARGET_DEFORMATION_CENSUS_SHA256,
    TARGET_DEFORMATION_MIN_ACTIVE_FRAMES,
    TARGET_DEFORMATION_MIN_MAX_SCORE,
    TOUCH_SIZE,
    VISION_SIZE,
    prompt_for,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _verified_file(path: Path, source: dict[str, Any]) -> Path:
    if not path.is_file() or path.stat().st_size != source["bytes"]:
        raise ValueError(f"Raw byte count mismatch for {source['uri']}")
    if sha256_file(path) != source["sha256"]:
        raise ValueError(f"Raw SHA-256 mismatch for {source['uri']}")
    return path


def _download_versioned(source: dict[str, Any], destination: Path) -> Path:
    try:
        import boto3
    except ImportError as error:
        raise RuntimeError(
            "install requirements.txt or pass local complete-Raw paths"
        ) from error
    parsed = urlparse(source["uri"])
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid Raw S3 URI: {source['uri']}")
    request: dict[str, Any] = {
        "Bucket": parsed.netloc,
        "Key": parsed.path.lstrip("/"),
        "VersionId": source["version_id"],
    }
    response = boto3.client("s3", region_name="us-east-2").get_object(**request)
    if response.get("VersionId") != source["version_id"]:
        raise ValueError(f"Raw VersionId mismatch for {source['uri']}")
    with destination.open("wb") as handle:
        shutil.copyfileobj(response["Body"], handle)
    return _verified_file(destination, source)


def _source_file(
    local_path: Path | None,
    source: dict[str, Any],
    destination: Path,
) -> Path:
    return (
        _verified_file(local_path, source)
        if local_path is not None
        else _download_versioned(source, destination)
    )


def _source_archives(
    *,
    local_archives: dict[str, Path | None],
    needed_splits: set[str],
    raw_temp: Path,
    jobs: int,
) -> dict[str, Path]:
    """Resolve exact archive identities, hashing two independent splits in parallel."""

    splits = sorted(needed_splits)

    def resolve(split: str) -> Path:
        return _source_file(
            local_archives[split],
            RAW_ARCHIVES[split],
            raw_temp / f"data_{split}.zip",
        )

    if jobs == 1 or len(splits) < 2:
        return {split: resolve(split) for split in splits}

    with ThreadPoolExecutor(max_workers=min(jobs, len(splits))) as executor:
        futures = {split: executor.submit(resolve, split) for split in splits}
        return {split: futures[split].result() for split in splits}


def _load_census(path: Path) -> tuple[list[dict[str, Any]], str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task222-full-source-census/1":
        raise ValueError("unexpected full-source census schema")
    internal_digest = value.get("inventory_sha256")
    without_digest = {
        key: item for key, item in value.items() if key != "inventory_sha256"
    }
    if not isinstance(internal_digest, str) or hashlib.sha256(
        canonical_json(without_digest)
    ).hexdigest() != internal_digest:
        raise ValueError("full-source census internal digest mismatch")
    records = value.get("records")
    if not isinstance(records, list) or len(records) != EXPECTED_SAMPLE_COUNT:
        raise ValueError("full-source census sample count mismatch")
    if value.get("sample_count") != EXPECTED_SAMPLE_COUNT:
        raise ValueError("full-source census declared count mismatch")
    if value.get("total_paired_frames") != EXPECTED_PAIRED_FRAMES:
        raise ValueError("full-source census paired-frame count mismatch")
    expected_order = sorted(
        records,
        key=lambda record: (
            0 if record.get("split") == "seen" else 1,
            str(record.get("object_group", "")).encode("utf-8"),
            str(record.get("record", "")).encode("utf-8"),
        ),
    )
    if records != expected_order:
        raise ValueError("full-source census candidate order mismatch")
    seen_units: set[str] = set()
    for record in records:
        split = record.get("split")
        object_group = record.get("object_group")
        record_id = record.get("record")
        frame_count = record.get("frame_count")
        unit = f"{split}/{object_group}/{record_id}"
        if (
            split not in RAW_ARCHIVES
            or record.get("source_unit") != unit
            or not isinstance(frame_count, int)
            or frame_count <= 0
            or record.get("first_frame") != 0
            or record.get("last_frame") != frame_count - 1
            or unit in seen_units
        ):
            raise ValueError(f"invalid full-source census record: {unit}")
        seen_units.add(unit)
    return records, internal_digest


def _load_deformation_census(path: Path) -> list[dict[str, Any]]:
    if sha256_file(path) != TARGET_DEFORMATION_CENSUS_SHA256:
        raise ValueError("Target-deformation census SHA-256 mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != EXPECTED_SAMPLE_COUNT:
        raise ValueError("Target-deformation census count mismatch")
    for ordinal, row in enumerate(rows):
        if row.get("source_candidate_ordinal") != ordinal:
            raise ValueError("Target-deformation census order mismatch")
        status = row.get("status")
        if status not in {"accepted", "excluded"}:
            raise ValueError("Target-deformation census status mismatch")
        if status == "excluded":
            metrics = row.get("target_deformation")
            if not isinstance(metrics, dict) or metrics.get("response_strength") != "weak-or-static":
                raise ValueError("Target-deformation exclusion metrics mismatch")
    return rows


def _member_names(record: dict[str, Any], modality: str) -> tuple[str, ...]:
    root = f"images/{modality}/{record['object_group']}/{record['record']}"
    return tuple(
        f"{root}/frame{index:04d}.jpg" for index in range(record["frame_count"])
    )


def _extract_sequence(
    archive: zipfile.ZipFile,
    members: tuple[str, ...],
    destination: Path,
) -> str:
    destination.mkdir(parents=True)
    digest = hashlib.sha256()
    for index, member in enumerate(members):
        try:
            info = archive.getinfo(member)
        except KeyError as error:
            raise ValueError(f"missing official ZIP member: {member}") from error
        if info.file_size <= 0:
            raise ValueError(f"empty official ZIP member: {member}")
        digest.update(Path(member).name.encode("utf-8"))
        digest.update(b"\0")
        with (
            archive.open(info) as source,
            (destination / f"frame{index:04d}.jpg").open("wb") as target,
        ):
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                target.write(block)
    return digest.hexdigest()


def _encode(
    pattern: Path,
    output: Path,
    frame_count: int,
) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(FPS),
        "-start_number",
        "0",
        "-i",
        str(pattern),
        "-vf",
        "scale=in_range=pc:out_range=tv,format=yuv420p",
        "-frames:v",
        str(frame_count),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-g",
        str(frame_count),
        "-keyint_min",
        str(frame_count),
        "-sc_threshold",
        "0",
        "-video_track_timescale",
        "90000",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(output),
    ]
    subprocess.run(command, check=True)


def _target_deformation_metrics(video: Path, frame_count: int) -> dict[str, Any]:
    width, height = TARGET_DEFORMATION_AUDIT_SIZE
    frame_bytes = width * height
    expected_bytes = frame_count * frame_bytes
    decode_command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-vf",
        f"scale={width}:{height}:flags=area,format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    observed_bytes: list[int] = []
    for _ in range(2):
        raw = subprocess.check_output(decode_command)
        observed_bytes.append(len(raw))
        if len(raw) == expected_bytes:
            break
    else:
        observed_frames = [size // frame_bytes for size in observed_bytes]
        raise ValueError(
            "decoded Target deformation frame count mismatch after 2 attempts: "
            f"expected_frames={frame_count}, observed_frames={observed_frames}, "
            f"observed_bytes={observed_bytes}"
        )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(frame_count, frame_bytes)
    reference = frames[0].astype(np.int16)
    scores = np.mean(
        np.abs(frames.astype(np.int16) - reference), axis=1, dtype=np.float64
    )
    maximum_score = float(np.max(scores))
    active_frames = int(np.count_nonzero(scores > TARGET_DEFORMATION_ACTIVE_SCORE))
    return {
        "audit_resolution": [width, height],
        "reference_frame_index": 0,
        "maximum_mean_absdiff": round(maximum_score, 6),
        "frames_mean_absdiff_gt_1": active_frames,
        "response_strength": (
            "strong"
            if maximum_score >= TARGET_DEFORMATION_MIN_MAX_SCORE
            and active_frames >= TARGET_DEFORMATION_MIN_ACTIVE_FRAMES
            else "weak-or-static"
        ),
        "minimum_required_maximum_mean_absdiff": (
            TARGET_DEFORMATION_MIN_MAX_SCORE
        ),
        "minimum_required_active_frames": (
            TARGET_DEFORMATION_MIN_ACTIVE_FRAMES
        ),
    }


def _evaluate_source_candidate(
    *,
    archive: zipfile.ZipFile,
    record: dict[str, Any],
    source_candidate_ordinal: int,
    selected_candidate: bool,
    staging_root: Path,
) -> dict[str, Any]:
    """Evaluate one source candidate without assigning its canonical output ID.

    Candidate acceptance is independent of every other source record.  The
    caller may therefore evaluate candidates concurrently, then consume these
    results in source-ordinal order to assign continuous output identities.
    Selected candidates retain their deterministic media in a private staging
    directory until the ordered reducer writes the canonical four-file sample.
    """

    sample_temp = Path(
        tempfile.mkdtemp(
            prefix=f"candidate-{source_candidate_ordinal:09d}-",
            dir=staging_root,
        )
    )
    preserve_staging = False
    try:
        vision_dir = sample_temp / "vision"
        touch_dir = sample_temp / "touch"
        vision_digest = _extract_sequence(
            archive, _member_names(record, "vision"), vision_dir
        )
        touch_digest = _extract_sequence(
            archive, _member_names(record, "touch"), touch_dir
        )
        target_video = sample_temp / "target_video.mp4"
        _encode(
            touch_dir / "frame%04d.jpg",
            target_video,
            record["frame_count"],
        )
        target_deformation = _target_deformation_metrics(
            target_video, record["frame_count"]
        )

        if target_deformation["response_strength"] != "strong":
            return {
                "source_candidate_ordinal": source_candidate_ordinal,
                "status": "excluded",
                "reason": (
                    "paired GelSight Target has no meaningful deformation: "
                    f"maximum_mean_absdiff={target_deformation['maximum_mean_absdiff']:.6f}, "
                    "frames_mean_absdiff_gt_1="
                    f"{target_deformation['frames_mean_absdiff_gt_1']}"
                ),
                "target_deformation": target_deformation,
            }

        result: dict[str, Any] = {
            "source_candidate_ordinal": source_candidate_ordinal,
            "status": "accepted",
        }
        if selected_candidate:
            input_video = sample_temp / "input_video.mp4"
            _encode(
                vision_dir / "frame%04d.jpg",
                input_video,
                record["frame_count"],
            )
            result.update(
                {
                    "vision_sequence_sha256": vision_digest,
                    "touch_sequence_sha256": touch_digest,
                    "target_deformation": target_deformation,
                    "staging_directory": str(sample_temp),
                    "input_video": str(input_video),
                    "target_video": str(target_video),
                }
            )
            preserve_staging = True
        return result
    finally:
        if not preserve_staging:
            shutil.rmtree(sample_temp, ignore_errors=True)


def _evaluate_source_candidate_safely(
    *,
    archive: zipfile.ZipFile,
    record: dict[str, Any],
    source_candidate_ordinal: int,
    selected_candidate: bool,
    staging_root: Path,
) -> dict[str, Any]:
    try:
        return _evaluate_source_candidate(
            archive=archive,
            record=record,
            source_candidate_ordinal=source_candidate_ordinal,
            selected_candidate=selected_candidate,
            staging_root=staging_root,
        )
    except Exception as error:
        # Ordered reduction must first preserve the established resume rule:
        # an already-valid matching output is authoritative and does not need
        # its Raw candidate re-evaluated.  Otherwise the exact worker failure
        # is re-raised at this source ordinal.
        return {
            "source_candidate_ordinal": source_candidate_ordinal,
            "status": "error",
            "error": error,
        }


def _candidate_evaluations(
    *,
    records: list[dict[str, Any]],
    scan_ordinals: list[int],
    selected_set: set[int],
    archive_paths: dict[str, Path],
    staging_root: Path,
    jobs: int,
) -> Iterator[dict[str, Any]]:
    """Yield candidate results in source order with bounded parallel work."""

    if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    if not scan_ordinals:
        return

    with contextlib.ExitStack() as stack:
        archives = {
            split: stack.enter_context(zipfile.ZipFile(path))
            for split, path in archive_paths.items()
        }
        if jobs == 1:
            for source_candidate_ordinal in scan_ordinals:
                record = records[source_candidate_ordinal]
                yield _evaluate_source_candidate_safely(
                    archive=archives[record["split"]],
                    record=record,
                    source_candidate_ordinal=source_candidate_ordinal,
                    selected_candidate=source_candidate_ordinal in selected_set,
                    staging_root=staging_root,
                )
            return

        def evaluate(source_candidate_ordinal: int) -> dict[str, Any]:
            record = records[source_candidate_ordinal]
            return _evaluate_source_candidate_safely(
                archive=archives[record["split"]],
                record=record,
                source_candidate_ordinal=source_candidate_ordinal,
                selected_candidate=source_candidate_ordinal in selected_set,
                staging_root=staging_root,
            )

        worker_count = min(jobs, len(scan_ordinals))
        executor = ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="task222-candidate",
        )
        pending: deque[Future[dict[str, Any]]] = deque()
        source_iterator = iter(scan_ordinals)
        try:
            for _ in range(min(worker_count * 2, len(scan_ordinals))):
                pending.append(executor.submit(evaluate, next(source_iterator)))
            while pending:
                future = pending.popleft()
                yield future.result()
                try:
                    source_candidate_ordinal = next(source_iterator)
                except StopIteration:
                    continue
                pending.append(executor.submit(evaluate, source_candidate_ordinal))
        finally:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)


def _census_backed_evaluations(
    *,
    records: list[dict[str, Any]],
    scan_ordinals: list[int],
    selected_set: set[int],
    deformation_rows: list[dict[str, Any]],
    archive_paths: dict[str, Path],
    staging_root: Path,
    jobs: int,
) -> Iterator[dict[str, Any]]:
    """Use the sealed full census for identity and re-evaluate selected media."""

    selected_evaluations = {
        int(evaluation["source_candidate_ordinal"]): evaluation
        for evaluation in _candidate_evaluations(
            records=records,
            scan_ordinals=sorted(selected_set),
            selected_set=selected_set,
            archive_paths=archive_paths,
            staging_root=staging_root,
            jobs=jobs,
        )
    }
    for ordinal in scan_ordinals:
        sealed = deformation_rows[ordinal]
        if ordinal in selected_evaluations:
            evaluation = selected_evaluations[ordinal]
            if evaluation["status"] != sealed["status"]:
                raise ValueError(
                    f"selected candidate disagrees with sealed census: {ordinal}"
                )
            yield evaluation
        elif sealed["status"] == "excluded":
            yield {
                "source_candidate_ordinal": ordinal,
                "status": "excluded",
                "reason": sealed["reason"],
                "target_deformation": sealed["target_deformation"],
            }
        else:
            yield {
                "source_candidate_ordinal": ordinal,
                "status": "accepted",
            }


def _cleanup_candidate_staging(evaluation: dict[str, Any]) -> None:
    directory = evaluation.get("staging_directory")
    if isinstance(directory, str):
        shutil.rmtree(directory, ignore_errors=True)


def validate_task_relationship(
    sample_dir: Path,
    frame_count: int,
    commit: str,
) -> dict[str, Any]:
    metadata = validate_sample(sample_dir, commit)
    input_probe = probe_video(sample_dir / "input_video.mp4")
    target_probe = probe_video(sample_dir / "target_video.mp4")
    if (input_probe["width"], input_probe["height"]) != VISION_SIZE:
        raise ValueError("Input must retain official 768x512 RGB geometry")
    if (target_probe["width"], target_probe["height"]) != TOUCH_SIZE:
        raise ValueError("Target must retain official 900x720 GelSight geometry")
    if input_probe["fps"] != FPS or target_probe["fps"] != FPS:
        raise ValueError("Input and Target must use frozen 20 fps review timing")
    if (
        input_probe["num_frames"] != frame_count
        or target_probe["num_frames"] != frame_count
    ):
        raise ValueError("Input/Target official frame alignment mismatch")
    if input_probe["codec"] != "h264" or target_probe["codec"] != "h264":
        raise ValueError("formal media must use H.264")
    if (
        input_probe["pixel_format"] != "yuv420p"
        or target_probe["pixel_format"] != "yuv420p"
    ):
        raise ValueError("formal media must use yuv420p")
    if sha256_file(sample_dir / "input_video.mp4") == sha256_file(
        sample_dir / "target_video.mp4"
    ):
        raise ValueError("Input and Target must be distinct modalities")
    target_deformation = _target_deformation_metrics(
        sample_dir / "target_video.mp4", frame_count
    )
    if target_deformation["response_strength"] != "strong":
        raise ValueError("Target has no meaningful GelSight deformation")
    return {
        "source_unit": metadata["source"]["sample_id"],
        "frame_count": frame_count,
        "input_overlay": "none",
        "target_deformation": target_deformation,
        "metadata_fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def _selected_source_candidate_ordinals(
    count: int,
    num_samples: int | None,
    ordinals: list[int] | None,
) -> list[int]:
    # Explicit ordinals select source-level audit strata.  --num-samples N
    # instead scans source order until the first N *accepted outputs* exist;
    # exclusions never reduce N or consume an output identity.
    selected = (
        sorted(ordinals)
        if ordinals is not None
        else ([] if num_samples == 0 else list(range(count)))
    )
    if len(selected) != len(set(selected)) or any(
        index < 0 or index >= count for index in selected
    ):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def _source_identity(record: dict[str, Any]) -> dict[str, str]:
    return {
        "dataset": "VisGel official full vision2touch release",
        "split": f"official-{record['split']}",
        "sample_id": record["source_unit"],
        "uri": RAW_ARCHIVES[record["split"]]["uri"],
    }


def _validate_existing(
    destination: Path,
    sample_id: str,
    record: dict[str, Any],
    source_candidate_ordinal: int,
    commit: str,
    census_digest: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = validate_sample(destination, commit, sample_id)
    if metadata["source"] != _source_identity(record):
        raise ValueError(f"existing source identity collision: {sample_id}")
    optional = metadata["optional"]
    expected = {
        "source_census_sha256": census_digest,
        "split": record["split"],
        "object_group": record["object_group"],
        "record": record["record"],
        "frame_count": record["frame_count"],
        "archive_sha256": RAW_ARCHIVES[record["split"]]["sha256"],
        "source_candidate_ordinal": source_candidate_ordinal,
    }
    if any(optional.get(key) != value for key, value in expected.items()):
        raise ValueError(f"existing source fields collision: {sample_id}")
    if optional.get("input_overlay") != "none":
        raise ValueError(f"existing Input overlay collision: {sample_id}")
    if optional.get("source_semantic_annotations") != SOURCE_SEMANTIC_ANNOTATIONS:
        raise ValueError(f"existing source semantics collision: {sample_id}")
    prompt = prompt_for().rstrip() + "\n"
    if (destination / "prompt.txt").read_text(encoding="utf-8") != prompt:
        raise ValueError(f"existing Prompt collision: {sample_id}")
    check = validate_task_relationship(
        destination, record["frame_count"], commit
    )
    return metadata, check


def generate(
    *,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    raw_seen_archive: Path | None = None,
    raw_unseen_archive: Path | None = None,
    source_census: Path | None = None,
    deformation_census: Path | None = None,
    inventory_json: Path | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    written = skipped = 0
    checks: list[dict[str, Any]] = []
    generated_records: list[dict[str, Any]] = []
    identity_map: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="task222-raw-") as raw_temp_name:
        raw_temp = Path(raw_temp_name)
        census_path = _source_file(
            source_census, SOURCE_CENSUS, raw_temp / "task222-full-source-census.json"
        )
        records, census_digest = _load_census(census_path)
        selected = _selected_source_candidate_ordinals(
            len(records), num_samples, ordinals
        )
        selected_set = set(selected)
        scan_ordinals = list(range(selected[-1] + 1)) if selected else []
        deformation_rows = (
            _load_deformation_census(deformation_census)
            if deformation_census is not None
            else None
        )
        archive_ordinals = selected if deformation_rows is not None else scan_ordinals
        needed_splits = {records[ordinal]["split"] for ordinal in archive_ordinals}
        local_archives = {
            "seen": raw_seen_archive,
            "unseen": raw_unseen_archive,
        }
        archive_paths = _source_archives(
            local_archives=local_archives,
            needed_splits=needed_splits,
            raw_temp=raw_temp,
            jobs=jobs,
        )
        with tempfile.TemporaryDirectory(
            prefix="task222-candidate-staging-"
        ) as staging_temp_name:
            canonical_output_ordinal = 0
            excluded_records: list[dict[str, Any]] = []
            evaluation_args = {
                "records": records,
                "scan_ordinals": scan_ordinals,
                "selected_set": selected_set,
                "archive_paths": archive_paths,
                "staging_root": Path(staging_temp_name),
                "jobs": jobs,
            }
            evaluations = (
                _census_backed_evaluations(
                    **evaluation_args,
                    deformation_rows=deformation_rows,
                )
                if deformation_rows is not None
                else _candidate_evaluations(**evaluation_args)
            )
            for evaluation in evaluations:
                source_candidate_ordinal = int(
                    evaluation["source_candidate_ordinal"]
                )
                record = records[source_candidate_ordinal]
                sample_id = (
                    f"{TASK_ID}_{TASK_NAME}_{canonical_output_ordinal:09d}"
                )
                destination = output_root / sample_id
                selected_candidate = source_candidate_ordinal in selected_set
                existing_metadata: dict[str, Any] | None = None
                try:
                    if evaluation["status"] == "error":
                        raise evaluation["error"]
                    if evaluation["status"] == "excluded":
                        exclusion = {
                            "source_candidate_ordinal": source_candidate_ordinal,
                            "canonical_output_ordinal": None,
                            "next_canonical_output_ordinal": canonical_output_ordinal,
                            "sample_id": None,
                            "source_unit": record["source_unit"],
                            "reason": evaluation["reason"],
                            "target_deformation": evaluation[
                                "target_deformation"
                            ],
                        }
                        identity_map.append({**exclusion, "status": "excluded"})
                        excluded_records.append(exclusion)
                        continue
                    if evaluation["status"] != "accepted":
                        raise ValueError("unexpected candidate evaluation status")

                    if destination.exists():
                        existing_metadata = validate_sample(
                            destination, commit, sample_id
                        )
                        if existing_metadata["source"] == _source_identity(record):
                            metadata, check = _validate_existing(
                                destination,
                                sample_id,
                                record,
                                source_candidate_ordinal,
                                commit,
                                census_digest,
                            )
                            identity_map.append(
                                {
                                    "source_candidate_ordinal": (
                                        source_candidate_ordinal
                                    ),
                                    "canonical_output_ordinal": (
                                        canonical_output_ordinal
                                    ),
                                    "sample_id": sample_id,
                                    "source_unit": record["source_unit"],
                                    "status": "accepted",
                                }
                            )
                            if selected_candidate:
                                skipped += 1
                                checks.append(check)
                                generated_records.append(
                                    {
                                        "source_candidate_ordinal": (
                                            source_candidate_ordinal
                                        ),
                                        "canonical_output_ordinal": (
                                            canonical_output_ordinal
                                        ),
                                        "sample_id": sample_id,
                                        "source_unit": record["source_unit"],
                                        "frame_count": record["frame_count"],
                                        "target_deformation": check[
                                            "target_deformation"
                                        ],
                                        "sample_fingerprint": metadata[
                                            "identity"
                                        ]["sample_fingerprint"],
                                    }
                                )
                            canonical_output_ordinal += 1
                            if (
                                num_samples is not None
                                and canonical_output_ordinal >= num_samples
                            ):
                                break
                            continue

                    if existing_metadata is not None:
                        raise ValueError(
                            "continuous output identity collision: accepted source "
                            f"{record['source_unit']} maps to occupied {sample_id} "
                            f"owned by {existing_metadata['source']['sample_id']}"
                        )

                    identity_map.append(
                        {
                            "source_candidate_ordinal": source_candidate_ordinal,
                            "canonical_output_ordinal": canonical_output_ordinal,
                            "sample_id": sample_id,
                            "source_unit": record["source_unit"],
                            "status": "accepted",
                        }
                    )
                    if selected_candidate:
                        optional = {
                            "source_census_sha256": census_digest,
                            "split": record["split"],
                            "object_group": record["object_group"],
                            "record": record["record"],
                            "frame_count": record["frame_count"],
                            "archive_sha256": RAW_ARCHIVES[record["split"]][
                                "sha256"
                            ],
                            "source_candidate_ordinal": source_candidate_ordinal,
                            "vision_member_root": (
                                "images/vision/"
                                f"{record['object_group']}/{record['record']}"
                            ),
                            "touch_member_root": (
                                "images/touch/"
                                f"{record['object_group']}/{record['record']}"
                            ),
                            "vision_sequence_sha256": evaluation[
                                "vision_sequence_sha256"
                            ],
                            "touch_sequence_sha256": evaluation[
                                "touch_sequence_sha256"
                            ],
                            "input_overlay": "none",
                            "source_semantic_annotations": (
                                SOURCE_SEMANTIC_ANNOTATIONS
                            ),
                        }
                        sample = TaskSample(
                            sample_id=sample_id,
                            input_video=Path(evaluation["input_video"]),
                            target_video=Path(evaluation["target_video"]),
                            prompt=prompt_for(),
                            task={
                                "id": TASK_ID,
                                "name": TASK_NAME,
                                "modality": "v2v",
                            },
                            source=_source_identity(record),
                            pipeline={
                                "name": PIPELINE_NAME,
                                "version": PIPELINE_VERSION,
                                "commit": commit,
                            },
                            optional=optional,
                        )
                        status, destination = write_sample(sample, output_root)
                        if status != "written":
                            raise ValueError(
                                "pending destination unexpectedly became occupied"
                            )
                        written += 1
                        check = validate_task_relationship(
                            destination,
                            record["frame_count"],
                            commit,
                        )
                        checks.append(check)
                        metadata = json.loads(
                            (destination / "metadata.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        generated_records.append(
                            {
                                "source_candidate_ordinal": (
                                    source_candidate_ordinal
                                ),
                                "canonical_output_ordinal": (
                                    canonical_output_ordinal
                                ),
                                "sample_id": sample_id,
                                "source_unit": record["source_unit"],
                                "frame_count": record["frame_count"],
                                "target_deformation": check[
                                    "target_deformation"
                                ],
                                "sample_fingerprint": metadata["identity"][
                                    "sample_fingerprint"
                                ],
                            }
                        )
                    canonical_output_ordinal += 1
                    if (
                        num_samples is not None
                        and canonical_output_ordinal >= num_samples
                    ):
                        break
                finally:
                    _cleanup_candidate_staging(evaluation)

            close_evaluations = getattr(evaluations, "close", None)
            if callable(close_evaluations):
                close_evaluations()

    generated_records.sort(
        key=lambda record: int(record["source_candidate_ordinal"])
    )
    generation_inventory_without_digest = {
        "schema_version": "task222-generation-inventory/7",
        "source_census_sha256": census_digest,
        "candidate_count": EXPECTED_SAMPLE_COUNT,
        "deformation_census_sha256": (
            TARGET_DEFORMATION_CENSUS_SHA256
            if deformation_rows is not None
            else None
        ),
        "selected_source_candidate_ordinals": (
            [
                int(record["source_candidate_ordinal"])
                for record in generated_records
            ]
            if num_samples is not None
            else selected
        ),
        "identity_scan_candidate_count": len(identity_map),
        "accepted_output_count_in_scan": canonical_output_ordinal,
        "identity_map": identity_map,
        "records": generated_records,
        "exclusions": excluded_records,
    }
    generation_inventory_digest = hashlib.sha256(
        canonical_json(generation_inventory_without_digest)
    ).hexdigest()
    generation_inventory = {
        **generation_inventory_without_digest,
        "inventory_sha256": generation_inventory_digest,
    }
    if inventory_json is not None:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(generation_inventory, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return {
        "candidate_count": EXPECTED_SAMPLE_COUNT,
        "source_census_sha256": census_digest,
        "generation_inventory_sha256": generation_inventory_digest,
        "selected_source_candidate_ordinals": (
            [
                int(record["source_candidate_ordinal"])
                for record in generated_records
            ]
            if num_samples is not None
            else selected
        ),
        "selected_count": (
            len(generated_records) if num_samples is not None else len(selected)
        ),
        "identity_scan_candidate_count": len(identity_map),
        "accepted_output_count_in_scan": canonical_output_ordinal,
        "worker_count": jobs,
        "written": written,
        "skipped": skipped,
        "excluded": len(excluded_records),
        "exclusions": excluded_records,
        "task_relationship_checks": checks,
    }
