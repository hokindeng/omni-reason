from __future__ import annotations

import hashlib
import json
import re
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from core import (TaskSample, compute_sample_fingerprint, publish_sample, sample_exists,
                  validate_sample, video_metadata, write_sample)
from . import config as defaults
from .config import PipelineConfig
from .media import render_observations, validate_output
from .onset import OnsetManifest


@dataclass(frozen=True)
class ArchiveCandidate:
    source_id: str
    source_uri: str
    candidate_index: int | None = None
    local_path: Path | None = None
    s3_key: str | None = None


def discover_local_archives(raw_root: Path | None, explicit: list[Path]) -> list[ArchiveCandidate]:
    candidates = {path.resolve() for path in explicit}
    if raw_root and raw_root.exists():
        candidates.update(path.resolve() for path in raw_root.rglob("*.tgz"))
    result = []
    for archive in sorted(candidates, key=lambda path: (path.name, str(path))):
        if not archive.is_file():
            raise ValueError(f"archive does not exist: {archive}")
        result.append(ArchiveCandidate(archive.stem.removesuffix(".tar"), archive.as_uri(),
                                       local_path=archive))
    return result


def _safe_extract(archive: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            if not (member.isdir() or member.isfile()):
                raise ValueError(f"unsupported archive member type: {member.name}")
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"unsafe archive member type: {member.name}")
            member_path = (destination / member.name).resolve()
            if destination_resolved not in member_path.parents and member_path != destination_resolved:
                raise ValueError(f"unsafe archive member: {member.name}")
        for member in handle.getmembers():
            handle.extract(member, destination, set_attrs=False)


def _jpeg_offset(path: Path) -> int:
    matches = re.findall(r"[+-]\d+", path.stem)
    if not matches:
        raise ValueError(f"JPEG filename has no signed offset: {path.name}")
    return int(matches[-1])


def _ordered_jpegs(root: Path) -> tuple[list[Path], list[int]]:
    images = sorted(root.rglob("*.jpg"), key=lambda path: (_jpeg_offset(path), path.name))
    if not images:
        raise ValueError("archive contains no timestamped JPEG observations")
    offsets = [_jpeg_offset(path) for path in images]
    if len(offsets) != len(set(offsets)):
        raise ValueError("archive contains duplicate JPEG offsets")
    if any(right - left != 60 for left, right in zip(offsets, offsets[1:])):
        raise ValueError("JPEG offsets are not a contiguous one-minute sequence")
    return images, offsets


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_task_sample(sample_dir: Path, config: PipelineConfig | None = None) -> None:
    """Validate the strict two-half continuation relationship required by Task 83."""
    config = config or PipelineConfig()
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    input_media = video_metadata(sample_dir / "input_video.mp4")
    target_media = video_metadata(sample_dir / "target_video.mp4")
    if input_media != target_media:
        raise ValueError("Task_83 input and target must have matching media properties")
    for path in (sample_dir / "input_video.mp4", sample_dir / "target_video.mp4"):
        validate_output(path, config)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    window = metadata.get("optional", {}).get("source_window", {})
    input_range = window.get("input_output_frames")
    target_range = window.get("target_output_frames")
    expected_half = config.half_output_frames
    if input_range != [0, expected_half] or target_range != [expected_half, 2 * expected_half]:
        raise ValueError("Task_83 output ranges must be contiguous, non-overlapping halves")
    if int(window.get("source_end_frame_exclusive", -1)) <= int(window.get("onset_frame", -1)):
        raise ValueError("Task_83 source window is invalid")
    indices = window.get("source_observation_indices")
    offsets = window.get("source_offset_seconds")
    if not isinstance(indices, list) or len(indices) != config.total_source_observations:
        raise ValueError("Task_83 source observation indices are missing")
    if indices != list(range(indices[0], indices[0] + config.total_source_observations)):
        raise ValueError("Task_83 source observation indices must be contiguous")
    if len(offsets) != config.total_source_observations or any(
            right - left != config.source_interval_seconds
            for left, right in zip(offsets, offsets[1:])):
        raise ValueError("Task_83 source offsets must be contiguous one-minute observations")
    if window.get("output_frames_per_source_observation") != config.output_frames_per_observation:
        raise ValueError("Task_83 source-to-output repetition mapping is invalid")


class FireSmokePipeline:
    def __init__(self, config: PipelineConfig | None = None, values: dict | None = None, *, s3_client=None):
        self.config = config or PipelineConfig()
        values = values or {}
        self.raw_root = Path(values.get("raw_root", defaults.RAW_ROOT))
        self.source_archives = [Path(path) for path in values.get("source_archives", [])]
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.raw_s3_uri = str(values.get("raw_s3_uri", defaults.RAW_S3_URI)).rstrip("/")
        self.num_samples = values.get("num_samples")
        self.resume = bool(values.get("resume", True))
        self.manifest = OnsetManifest(Path(values.get("decision_manifest", defaults.MANIFEST_PATH)))
        self.decision_log = Path(values.get("decision_log", self.output_root / "candidate_decisions.jsonl"))
        self.publish_stage = str(values.get("publish_stage", "local"))
        self.publish_uri = self._publication_uri(values)
        self.s3 = s3_client

    def _s3(self):
        if self.s3 is None:
            try:
                import boto3
            except ImportError as error:
                raise RuntimeError("boto3 is required for S3 discovery or publication") from error
            self.s3 = boto3.client("s3", region_name="us-east-2")
        return self.s3

    def _publication_uri(self, values: dict) -> str | None:
        if self.publish_stage == "local":
            return None
        if self.publish_stage == "gate-b":
            pr_number = values.get("pr_number")
            head_sha = str(values.get("head_sha", ""))
            if not pr_number or not re.fullmatch(r"[0-9a-f]{40}", head_sha):
                raise ValueError("Gate B publication requires --pr-number and full --head-sha")
            return (
                f"s3://__OMNI_TV2V_BUCKET__/validation/{defaults.TASK_ID}_{defaults.TASK_NAME}/"
                f"pr-{pr_number}/{head_sha}/gate-b"
            )
        if self.publish_stage == "final":
            merged_sha = str(values.get("merged_gate_b_sha", ""))
            if not re.fullmatch(r"[0-9a-f]{40}", merged_sha):
                raise ValueError("Final publication requires full --merged-gate-b-sha")
            return defaults.FINAL_S3_URI
        raise ValueError(f"unsupported publication stage: {self.publish_stage}")

    def _raw_location(self) -> tuple[str, str]:
        parsed = urlparse(self.raw_s3_uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(f"Invalid Raw S3 URI: {self.raw_s3_uri}")
        return parsed.netloc, parsed.path.strip("/")

    def candidates(self) -> list[ArchiveCandidate]:
        # ``raw_root`` is the download cache for normal S3-backed runs.  Do not
        # let a partially populated cache replace the authoritative inventory:
        # after ``--num-samples 1`` that would make the following full run see
        # only the first downloaded archive.  Local discovery is deliberately
        # opt-in through one or more ``--source-archive`` arguments.
        local = discover_local_archives(None, self.source_archives)
        if local:
            candidates = []
            for item in local:
                decision = self.manifest.decision_for(item.source_id)
                stable_index = decision.details.get("candidate_index_one_based")
                if not isinstance(stable_index, int) or stable_index < 1:
                    raise ValueError(
                        f"local candidate lacks reviewed stable index: {item.source_id}"
                    )
                candidates.append(ArchiveCandidate(
                    item.source_id, f"{self.raw_s3_uri}/{item.local_path.name}",
                    candidate_index=stable_index, local_path=item.local_path))
        else:
            bucket, prefix = self._raw_location()
            keys: list[str] = []
            paginator = self._s3().get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/"):
                keys.extend(item["Key"] for item in page.get("Contents", [])
                            if item.get("Size", 0) > 0 and item["Key"].endswith(".tgz"))
            candidates = [ArchiveCandidate(Path(key).stem.removesuffix(".tar"),
                                           f"s3://{bucket}/{key}", candidate_index=index,
                                           s3_key=key)
                          for index, key in enumerate(
                              sorted(keys, key=lambda key: (Path(key).name, key)), start=1)]
        if not candidates:
            raise RuntimeError(f"No FIgLib .tgz candidates found under {self.raw_s3_uri}/")
        return candidates[: int(self.num_samples)] if self.num_samples is not None else candidates

    def _materialize(self, candidate: ArchiveCandidate) -> Path:
        if candidate.local_path is not None:
            return candidate.local_path
        if candidate.s3_key is None:
            raise ValueError(f"candidate has no readable source: {candidate.source_id}")
        destination = self.raw_root / Path(candidate.s3_key).name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            bucket, _ = self._raw_location()
            self._s3().download_file(bucket, candidate.s3_key, str(destination))
        return destination

    def _render(self, candidate: ArchiveCandidate, archive: Path, sample_id: str, details: dict) -> Path:
        with tempfile.TemporaryDirectory(prefix="task83-") as temporary:
            work = Path(temporary)
            _safe_extract(archive, work)
            images, offsets = _ordered_jpegs(work)
            onset_frame = int(details["onset_source_index_zero_based"])
            end_frame = onset_frame + self.config.total_source_observations
            selected_images = images[onset_frame:end_frame]
            selected_offsets = offsets[onset_frame:end_frame]
            if len(selected_images) != self.config.total_source_observations:
                raise ValueError(f"insufficient reviewed JPEG observations after onset: {candidate.source_id}")
            expected_offsets = details.get("input_offset_seconds", []) + details.get("target_offset_seconds", [])
            if selected_offsets != expected_offsets:
                raise ValueError("manifest offsets do not match authoritative JPEG filenames")
            input_path, target_path = work / "input.mp4", work / "target.mp4"
            split = self.config.source_observations_per_half
            render_observations(selected_images[:split], input_path, self.config)
            render_observations(selected_images[split:], target_path, self.config)
            input_probe = validate_output(input_path, self.config)
            target_probe = validate_output(target_path, self.config)
            input_media = {"width": input_probe["width"], "height": input_probe["height"],
                           "fps": input_probe["fps"], "num_frames": input_probe["frames"]}
            target_media = {"width": target_probe["width"], "height": target_probe["height"],
                            "fps": target_probe["fps"], "num_frames": target_probe["frames"]}
            metadata = {
                "schema_version": "1.1", "sample_id": sample_id,
                "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME, "modality": "v2v"},
                "source": {"dataset": defaults.DATASET, "split": "all", "sample_id": candidate.source_id,
                           "uri": candidate.source_uri},
                "media": {"input": {"file": "input_video.mp4", **input_media},
                          "target": {"file": "target_video.mp4", **target_media}},
                "pipeline": {"name": defaults.TASK_NAME, "version": defaults.PIPELINE_VERSION},
                "optional": {"source_window": {
                    "archive_sha256": _sha256(archive),
                    "authoritative_source": "timestamped_jpeg_offsets",
                    "manifest_version": self.manifest.schema_version,
                    "onset_method": "human_reviewed_manifest", "onset_frame": onset_frame,
                    "source_end_frame_exclusive": end_frame,
                    "source_observation_indices": list(range(onset_frame, end_frame)),
                    "source_offset_seconds": selected_offsets,
                    "real_capture_interval_seconds": self.config.source_interval_seconds,
                    "output_frames_per_source_observation": self.config.output_frames_per_observation,
                    "input_output_frames": [0, self.config.half_output_frames],
                    "target_output_frames": [self.config.half_output_frames,
                                             self.config.total_output_frames]}},
            }
            metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
            output = write_sample(TaskSample(sample_id, defaults.DEFAULT_PROMPT, input_path,
                                             target_path, metadata), self.output_root)
        validate_task_sample(output, self.config)
        return output

    def run(self) -> list[Path]:
        outputs: list[Path] = []
        decisions: list[dict] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        def write_decisions() -> None:
            self.decision_log.parent.mkdir(parents=True, exist_ok=True)
            self.decision_log.write_text(
                "".join(json.dumps(item, sort_keys=True) + "\n" for item in decisions),
                encoding="utf-8",
            )

        for candidate in self.candidates():
            if candidate.candidate_index is None:
                raise ValueError(f"candidate lacks stable inventory index: {candidate.source_id}")
            sample_id = (
                f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{candidate.candidate_index:09d}"
            )
            decision = self.manifest.decision_for(candidate.source_id)
            manifest_index = decision.details.get("candidate_index_one_based")
            if manifest_index is not None and manifest_index != candidate.candidate_index:
                raise ValueError(f"manifest inventory index mismatch: {candidate.source_id}")
            record = {"candidate_index": candidate.candidate_index, "sample_id": sample_id,
                      "source_id": candidate.source_id, "source_uri": candidate.source_uri,
                      "disposition": decision.disposition,
                      "reason": decision.details.get("reason")}
            decisions.append(record)
            write_decisions()
            if decision.disposition != "accepted":
                print(f"[{decision.disposition}] {sample_id}")
                continue
            if self.resume and self.publish_uri and sample_exists(
                    sample_id, self.publish_uri, s3_client=self._s3()):
                print(f"[skip] {sample_id} already exists at {self.publish_uri}")
                continue
            destination = self.output_root / sample_id
            if self.resume and destination.exists():
                validate_task_sample(destination, self.config)
                print(f"[skip] {sample_id} already exists locally")
                continue
            try:
                output = self._render(
                    candidate, self._materialize(candidate), sample_id, decision.details)
            except Exception as error:
                record["disposition"] = "error"
                record["reason"] = f"{type(error).__name__}: {error}"
                write_decisions()
                raise
            if self.publish_uri:
                publish_sample(output, self.publish_uri, s3_client=self._s3())
            outputs.append(output)
        write_decisions()
        return outputs
