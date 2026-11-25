"""Three-source, fixed-window Task 544 Raw-to-TV2V pipeline."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import boto3
from botocore.config import Config

from core import (
    TaskSample,
    compute_sample_fingerprint,
    publish_sample,
    sample_exists,
    validate_sample,
    write_sample,
)

from . import config as defaults
from .archive import Candidate, SourceCorpus
from .media import (
    assert_toolchain,
    extract_window,
    retained_area,
    validate_native_pair,
    validate_normalized_pair,
)


def _pairing(candidate: Candidate) -> dict:
    value = {
        "candidate_index": candidate.index,
        "reference": candidate.reference,
        "category": candidate.category,
        "pair_id": candidate.pair_id,
        "window_index": candidate.window_index,
        "start_frame": candidate.start_frame,
        "end_frame_exclusive": candidate.end_frame,
        "window_frames": defaults.WINDOW_FRAMES,
        "stride_frames": defaults.STRIDE_FRAMES,
        "cross_sample_overlap_frames": 0,
        "eligible_pair_frames": candidate.eligible_frames,
        "alignment_rule": candidate.alignment_rule,
        "input_member": candidate.input_member,
        "target_member": candidate.target_member,
        "split_group": candidate.split_group,
        "crop_ratio": defaults.CROP_RATIO,
        "canvas_policy": defaults.CANVAS_POLICY,
        "boundary_policy": defaults.BOUNDARY_POLICY,
        "target_is_uncropped_full_frame": True,
    }
    if candidate.stable_sha256 is not None:
        value["stable_sha256"] = candidate.stable_sha256
        value["minimum_retained_area"] = defaults.MOTIONSTAB_RETAINED_AREA_MIN
    if candidate.source == defaults.BIT_DATASET:
        value["fov_diagnostic"] = {
            "metric": "homography_projected_input_footprint_target_uncovered_fraction",
            "sampled_frames": defaults.BIT_FOV_SAMPLE_FRAMES,
            "valid_sampled_frames": candidate.bit_fov_valid_sampled_frames,
            "median_target_uncovered_fraction": (
                candidate.bit_median_target_uncovered_fraction
            ),
            "maximum_target_uncovered_fraction": (
                candidate.bit_maximum_target_uncovered_fraction
            ),
            "exclude_at_or_above_median": (
                defaults.BIT_TARGET_UNCOVERED_MEDIAN_MAX
            ),
        }
    return value


def _metadata(
    candidate: Candidate,
    input_media: dict[str, int | float],
    target_media: dict[str, int | float],
    producing_commit: str,
) -> dict:
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": candidate.source,
            "split": candidate.split,
            "sample_id": candidate.reference,
            "uri": candidate.raw_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_media},
            "target": {"file": "target_video.mp4", **target_media},
        },
        "pipeline": {
            "name": defaults.TASK_NAME,
            "version": defaults.PIPELINE_VERSION,
            "commit": producing_commit,
        },
        "optional": {"pairing": _pairing(candidate)},
    }
    metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
    return metadata


def _split_for_group(group: str) -> str:
    import hashlib

    digest = hashlib.sha256(f"{defaults.SPLIT_SEED}:{group}".encode("utf-8")).digest()
    percentile = int.from_bytes(digest[:8], "big") % 100
    for name, upper_bound in defaults.SPLIT_THRESHOLDS:
        if percentile < upper_bound:
            return name
    raise AssertionError("Split thresholds do not cover 0..99")


def validate_task_sample(sample_dir: Path) -> dict:
    """Enforce Task 544 identity, window, source, and uncropped-frame rules."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata["task"] != {
        "id": defaults.TASK_ID,
        "name": defaults.TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("Task 544 metadata.task does not match the frozen identity")
    if metadata.get("schema_version") != "1.2":
        raise ValueError("Task 544 formal metadata must use Metadata Contract 1.2")
    expected_pipeline = {
        "name": defaults.TASK_NAME,
        "version": defaults.PIPELINE_VERSION,
    }
    if {
        key: metadata.get("pipeline", {}).get(key) for key in expected_pipeline
    } != expected_pipeline:
        raise ValueError("Task 544 metadata.pipeline does not match this implementation")
    if not re.fullmatch(r"[0-9a-f]{40}", str(metadata["pipeline"].get("commit", ""))):
        raise ValueError("Task 544 metadata.pipeline.commit must be a full Git SHA")

    match = re.fullmatch(rf"{defaults.TASK_SLUG}_(\d{{9}})", sample_dir.name)
    if not match:
        raise ValueError("Task 544 sample directory has an invalid canonical ID")
    candidate_index = int(match.group(1))
    if not 1 <= candidate_index <= defaults.EXPECTED_TOTAL_SAMPLES:
        raise ValueError(
            "Task 544 candidate index is outside "
            f"1..{defaults.EXPECTED_TOTAL_SAMPLES}"
        )
    if (sample_dir / "prompt.txt").read_text(
        encoding="utf-8"
    ).strip() != defaults.PROMPT:
        raise ValueError("Task 544 prompt does not match the exact fixed prompt")

    source = metadata.get("source", {})
    if source.get("dataset") not in defaults.SOURCE_ORDER:
        raise ValueError(
            "Task 544 source.dataset is outside the approved three-source scope"
        )
    if source.get("split") not in {"train", "validation", "test"}:
        raise ValueError("Task 544 source.split is invalid")
    pairing = metadata.get("optional", {}).get("pairing")
    if not isinstance(pairing, dict):
        raise ValueError("Task 544 metadata.optional.pairing is required")
    if pairing.get("crop_ratio") != defaults.CROP_RATIO:
        raise ValueError("Task 544 crop_ratio must remain exactly zero")
    if pairing.get("canvas_policy") != defaults.CANVAS_POLICY:
        raise ValueError("Task 544 canvas policy is invalid")
    if pairing.get("boundary_policy") != defaults.BOUNDARY_POLICY:
        raise ValueError("Task 544 boundary policy is invalid")
    if pairing.get("target_is_uncropped_full_frame") is not True:
        raise ValueError("Task 544 target must be marked as uncropped full-frame")
    if pairing.get("candidate_index") != candidate_index:
        raise ValueError("Task 544 candidate index does not match the sample ID")
    start = pairing.get("start_frame")
    end = pairing.get("end_frame_exclusive")
    if not isinstance(start, int) or start < 0 or start % defaults.STRIDE_FRAMES:
        raise ValueError(
            "Task 544 window start is not a non-overlapping stride boundary"
        )
    if end != start + defaults.WINDOW_FRAMES:
        raise ValueError("Task 544 window is not exactly 81 frames")
    if pairing.get("window_index") != start // defaults.STRIDE_FRAMES:
        raise ValueError("Task 544 window index does not match its start frame")
    if pairing.get("window_frames") != 81 or pairing.get("stride_frames") != 81:
        raise ValueError("Task 544 window/stride contract is not 81/81")
    if pairing.get("cross_sample_overlap_frames") != 0:
        raise ValueError("Task 544 cross-sample overlap must be zero")
    if pairing.get("reference") != source.get("sample_id"):
        raise ValueError(
            "Task 544 source.sample_id must equal the canonical source reference"
        )
    split_group = pairing.get("split_group")
    if not isinstance(split_group, str) or source.get("split") != _split_for_group(
        split_group
    ):
        raise ValueError("Task 544 deterministic group-level split is invalid")
    if source["dataset"] == defaults.MOTIONSTAB_DATASET:
        stable_digest = pairing.get("stable_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", str(stable_digest or "")):
            raise ValueError("MotionStab metadata requires the stable-video SHA-256")
        if split_group != f"MotionStab/stable-sha256/{stable_digest}":
            raise ValueError(
                "MotionStab split group is not bound to the stable-video SHA-256"
            )
        if (
            pairing.get("minimum_retained_area")
            != defaults.MOTIONSTAB_RETAINED_AREA_MIN
        ):
            raise ValueError("MotionStab retained-area floor is not the approved 80%")
    if source["dataset"] == defaults.BIT_DATASET:
        fov = pairing.get("fov_diagnostic")
        if not isinstance(fov, dict):
            raise ValueError("BIT metadata requires the census FOV diagnostic")
        if fov.get("metric") != (
            "homography_projected_input_footprint_target_uncovered_fraction"
        ):
            raise ValueError("BIT metadata FOV metric is invalid")
        if fov.get("sampled_frames") != defaults.BIT_FOV_SAMPLE_FRAMES:
            raise ValueError("BIT metadata FOV sampled-frame count is invalid")
        valid_fov_frames = fov.get("valid_sampled_frames")
        if (
            not isinstance(valid_fov_frames, int)
            or valid_fov_frames < defaults.BIT_FOV_MIN_VALID_FRAMES
            or valid_fov_frames > defaults.BIT_FOV_SAMPLE_FRAMES
        ):
            raise ValueError("BIT metadata FOV valid-frame count is invalid")
        median_uncovered = fov.get("median_target_uncovered_fraction")
        if not isinstance(median_uncovered, (int, float)) or not (
            0.0 <= float(median_uncovered) < defaults.BIT_TARGET_UNCOVERED_MEDIAN_MAX
        ):
            raise ValueError("BIT metadata exceeds the Target-uncovered FOV limit")
        maximum_uncovered = fov.get("maximum_target_uncovered_fraction")
        if not isinstance(maximum_uncovered, (int, float)) or not (
            float(median_uncovered) <= float(maximum_uncovered) <= 1.0
        ):
            raise ValueError("BIT metadata maximum Target-uncovered fraction is invalid")
        if (
            fov.get("exclude_at_or_above_median")
            != defaults.BIT_TARGET_UNCOVERED_MEDIAN_MAX
        ):
            raise ValueError("BIT metadata FOV threshold is invalid")

    for role in ("input", "target"):
        media = metadata["media"][role]
        if media["num_frames"] != defaults.WINDOW_FRAMES:
            raise ValueError(f"Task 544 {role} must contain exactly 81 frames")
        if abs(float(media["fps"]) - defaults.FPS) > 0.001:
            raise ValueError(f"Task 544 {role} must be exactly 30 FPS")
    diagnostics = validate_normalized_pair(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        defaults.WINDOW_FRAMES,
    )
    if source["dataset"] == defaults.MOTIONSTAB_DATASET:
        diagnostics["motionstab_retained_area"] = retained_area(
            sample_dir / "input_video.mp4"
        )
    return {
        "sample_id": sample_dir.name,
        "candidate_index": candidate_index,
        "reference": source["sample_id"],
        "source": source["dataset"],
        "split": source["split"],
        **diagnostics,
    }


def audit_sample(sample_dir: Path) -> dict:
    """Return the complete task-specific machine result for Gate B/C evidence."""
    return validate_task_sample(sample_dir)


class TaskPipeline:
    def __init__(self, config: dict | None = None):
        values = config or {}
        self.source_cache_root = Path(
            values.get("source_cache_root", defaults.SOURCE_CACHE_ROOT)
        )
        self.profile = values.get("profile")
        self.region = str(values.get("region", defaults.REGION))
        self.stage = str(values.get("stage", "local"))
        self.pr_number = values.get("pr_number")
        self.head_sha = values.get("head_sha")
        self.generation_run_id = values.get("generation_run_id")
        self.approved_merge_commit = values.get("approved_merge_commit")
        self.publish_uri = self._publication_uri()
        self.output_root = Path(values.get("output_root", self._default_output_root()))
        self.num_samples = values.get("num_samples")
        references = values.get("candidate_refs")
        self.candidate_refs = tuple(dict.fromkeys(references)) if references else None
        self.resume = bool(values.get("resume", True))
        self._s3 = None
        self.producing_commit: str | None = None
        if self.num_samples is not None and self.candidate_refs is not None:
            raise ValueError("num_samples and candidate_refs are mutually exclusive")
        if self.num_samples is not None and int(self.num_samples) < 1:
            raise ValueError("num_samples must be at least 1")
        self.corpus = SourceCorpus(
            cache_root=self.source_cache_root,
            profile=self.profile,
            region=self.region,
        )

    @property
    def s3(self):
        if self._s3 is None:
            session = boto3.Session(profile_name=self.profile, region_name=self.region)
            self._s3 = session.client(
                "s3",
                region_name=self.region,
                config=Config(
                    connect_timeout=30,
                    read_timeout=300,
                    retries={"max_attempts": 10, "mode": "adaptive"},
                ),
            )
        return self._s3

    def _publication_uri(self) -> str | None:
        run_id_valid = isinstance(self.generation_run_id, str) and re.fullmatch(
            r"[0-9a-f]{64}", self.generation_run_id
        )
        if self.stage == "local":
            if any(
                value is not None
                for value in (
                    self.pr_number,
                    self.head_sha,
                    self.approved_merge_commit,
                    self.generation_run_id,
                )
            ):
                raise ValueError(
                    "Formal identity arguments are invalid for local stage"
                )
            return None
        if self.stage == "validation":
            if (
                not isinstance(self.pr_number, int)
                or self.pr_number < 1
                or not isinstance(self.head_sha, str)
                or not re.fullmatch(r"[0-9a-f]{40}", self.head_sha)
                or not run_id_valid
            ):
                raise ValueError(
                    "Validation requires PR number, exact head, and generation run ID"
                )
            if self.approved_merge_commit is not None:
                raise ValueError("Approved merge commit is valid only for Final")
            return f"{defaults.VALIDATION_S3_URI}/runs/{self.generation_run_id}/gate-b"
        if self.stage == "final":
            if self.pr_number is not None or self.head_sha is not None:
                raise ValueError("PR number and head SHA are valid only for Validation")
            if (
                not isinstance(self.approved_merge_commit, str)
                or not re.fullmatch(r"[0-9a-f]{40}", self.approved_merge_commit)
                or not run_id_valid
            ):
                raise ValueError(
                    "Final requires the merged Gate-B commit and generation run ID"
                )
            return defaults.FINAL_S3_URI
        raise ValueError(f"Unknown publication stage: {self.stage}")

    def _default_output_root(self) -> Path:
        if self.stage == "local":
            return defaults.LOCAL_OUTPUT_ROOT
        base = (
            defaults.VALIDATION_OUTPUT_ROOT
            if self.stage == "validation"
            else defaults.FINAL_OUTPUT_ROOT
        )
        suffix = Path("gate-b") if self.stage == "validation" else Path()
        return base / "runs" / str(self.generation_run_id) / suffix

    def _selected_candidates(self, candidates: list[Candidate]) -> list[Candidate]:
        if self.candidate_refs is not None:
            by_reference = {candidate.reference: candidate for candidate in candidates}
            missing = [
                reference
                for reference in self.candidate_refs
                if reference not in by_reference
            ]
            if missing:
                raise ValueError(f"Unknown Task 544 candidate references: {missing}")
            return [by_reference[reference] for reference in self.candidate_refs]
        if self.num_samples is not None:
            return candidates[: int(self.num_samples)]
        return candidates

    def _assert_stage_identity(self) -> None:
        repository_root = Path(__file__).resolve().parents[5]
        current_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository_root, text=True
        ).strip()
        if self.stage == "local":
            self.producing_commit = current_head
            return
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=repository_root,
            text=True,
        )
        if dirty:
            raise ValueError(
                "Formal Validation/Final generation requires a clean worktree"
            )
        expected_head = (
            self.head_sha if self.stage == "validation" else self.approved_merge_commit
        )
        if current_head != expected_head:
            raise ValueError(
                f"{self.stage} must run from exact commit {expected_head}; found {current_head}"
            )
        self.producing_commit = current_head

    def _assert_existing_identity(self, candidate: Candidate) -> None:
        if not self.publish_uri:
            return
        bucket, prefix = self.publish_uri.removeprefix("s3://").split("/", 1)
        key = f"{prefix}/{candidate.sample_id}/metadata.json"
        metadata = json.loads(
            self.s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        )
        identity = {
            "task": {
                "id": defaults.TASK_ID,
                "name": defaults.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": candidate.source,
                "split": candidate.split,
                "sample_id": candidate.reference,
                "uri": candidate.raw_uri,
            },
            "optional": {"pairing": _pairing(candidate)},
        }
        if metadata.get("identity", {}).get(
            "sample_fingerprint"
        ) != compute_sample_fingerprint(identity):
            raise ValueError(
                f"Existing S3 sample identity drift: {candidate.sample_id}"
            )

    def run(self) -> list[Path]:
        self._assert_stage_identity()
        assert_toolchain()
        self.output_root.mkdir(parents=True, exist_ok=True)
        candidates, census = self.corpus.census()
        print(json.dumps({"source_census": census}, sort_keys=True))
        selected = self._selected_candidates(candidates)
        for candidate in selected:
            validate_native_pair(candidate.input_path, candidate.target_path)
        outputs = []
        publish_queue = []
        for candidate in selected:
            if (
                self.resume
                and self.publish_uri
                and sample_exists(
                    candidate.sample_id, self.publish_uri, s3_client=self.s3
                )
            ):
                self._assert_existing_identity(candidate)
                print(f"[skip] {candidate.sample_id} already exists in {self.stage}")
                continue
            local_destination = self.output_root / candidate.sample_id
            if self.resume and local_destination.exists():
                diagnostics = validate_task_sample(local_destination)
                if diagnostics["reference"] != candidate.reference:
                    raise ValueError(
                        f"Local resume identity drift: {candidate.sample_id}"
                    )
                print(f"[skip] {candidate.sample_id} already exists locally")
                print(json.dumps(diagnostics, sort_keys=True))
                if self.publish_uri:
                    publish_queue.append(local_destination)
                outputs.append(local_destination)
                continue
            with tempfile.TemporaryDirectory(
                prefix=f"task544-{candidate.index:04d}-"
            ) as name:
                temporary = Path(name)
                input_path = temporary / "input_video.mp4"
                target_path = temporary / "target_video.mp4"
                normalize_first = candidate.source == defaults.DEEPSTAB_DATASET
                input_media = extract_window(
                    candidate.input_path,
                    input_path,
                    candidate.start_frame,
                    normalize_before_windowing=normalize_first,
                )
                target_media = extract_window(
                    candidate.target_path,
                    target_path,
                    candidate.start_frame,
                    normalize_before_windowing=normalize_first,
                )
                if self.producing_commit is None:
                    raise RuntimeError("Producing commit was not resolved")
                metadata = _metadata(
                    candidate,
                    input_media,
                    target_media,
                    self.producing_commit,
                )
                output = write_sample(
                    TaskSample(
                        candidate.sample_id,
                        defaults.PROMPT,
                        input_path,
                        target_path,
                        metadata,
                    ),
                    self.output_root,
                )
            diagnostics = validate_task_sample(output)
            print(json.dumps(diagnostics, sort_keys=True))
            outputs.append(output)
            if self.publish_uri:
                publish_queue.append(output)
        for output in publish_queue:
            publish_sample(output, self.publish_uri, s3_client=self.s3)
        return outputs
