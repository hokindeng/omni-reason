"""Task 13 approved sparse-view to full-orbit pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3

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
from . import abo, background_contrast, gso
from .config import (DATASET_NAME_ABO, DATASET_NAME_GSO, FINAL_S3_URI, LOCAL_OUTPUT_ROOT,
                     PIPELINE_VERSION, PROMPT, RAW_S3_URI, TASK_ID, TASK_NAME,
                     VALIDATION_S3_URI, PipelineConfig)
from .video import encode_images


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    family: str
    source_id: str
    split: str
    n_views: int
    source_uri: str
    payload: object

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"


def domain_hash(domain: str, family: str, source_id: str) -> int:
    value = f"{domain}:{family}:{source_id}".encode("utf-8")
    return int(hashlib.sha256(value).hexdigest()[:16], 16)


def assignment(family: str, source_id: str) -> tuple[str, int]:
    residue = domain_hash("split", family, source_id) % 20
    split = "train" if residue < 18 else "validation" if residue == 18 else "test"
    return split, 2 + domain_hash("view-count", family, source_id) % 4


def validate_task_sample(
    sample_dir: Path,
    config: PipelineConfig,
    *,
    require_background_contrast: bool | None = None,
    expected_commit: str | None = None,
) -> None:
    validate_sample(sample_dir, expected_commit=expected_commit)
    prompt = (Path(sample_dir) / "prompt.txt").read_text(encoding="utf-8").strip()
    if prompt != PROMPT:
        raise ValueError("task13_prompt_contract_failed")
    metadata = json.loads((Path(sample_dir) / "metadata.json").read_text(encoding="utf-8"))
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("task13_task_identity_failed")
    if metadata["pipeline"]["name"] != TASK_NAME or metadata["pipeline"]["version"] != PIPELINE_VERSION:
        raise ValueError("task13_pipeline_identity_failed")
    optional = metadata.get("optional", {})
    n_views = int(optional.get("view_count", 0))
    config.validate_n_views(n_views)
    input_path = Path(sample_dir) / "input_video.mp4"
    target_path = Path(sample_dir) / "target_video.mp4"
    input_media = video_metadata(input_path)
    target_media = video_metadata(target_path)
    input_digest = hashlib.sha256(input_path.read_bytes()).digest()
    target_digest = hashlib.sha256(target_path.read_bytes()).digest()
    if input_digest == target_digest:
        raise ValueError("task13_unexpected_input_target_identity")
    expected_input_frames = 9 * n_views
    if input_media != {"width": config.resolution, "height": config.resolution,
                       "fps": float(config.fps), "num_frames": expected_input_frames}:
        raise ValueError("task13_input_media_contract_failed")
    if target_media != {"width": config.resolution, "height": config.resolution,
                        "fps": float(config.fps), "num_frames": config.target_frames}:
        raise ValueError("task13_target_media_contract_failed")
    family = optional.get("source_family")
    if family not in {"ABO", "GSO"}:
        raise ValueError("task13_source_family_invalid")
    contrast = optional.get("background_contrast")
    if contrast is not None:
        if family != "GSO" or not background_contrast.is_repair_sample(metadata["sample_id"]):
            raise ValueError("task13_background_contrast_scope_failed")
        if contrast.get("policy_version") != background_contrast.POLICY_VERSION:
            raise ValueError("task13_background_contrast_policy_failed")
        if contrast.get("repair_id_list_sha256") != background_contrast.REPAIR_ID_LIST_SHA256:
            raise ValueError("task13_background_contrast_repair_binding_failed")
        if (
            contrast.get("base_repair_id_list_sha256")
            != background_contrast.BASE_REPAIR_ID_LIST_SHA256
            or contrast.get("interior_repair_id_list_sha256")
            != background_contrast.INTERIOR_REPAIR_ID_LIST_SHA256
        ):
            raise ValueError("task13_background_contrast_source_bindings_failed")
        selected = contrast.get("selected_background_rgb_srgb")
        palette = [[value, value, value] for value in background_contrast.PALETTE_GRAY_SRGB]
        if selected not in palette or contrast.get("palette_rgb_srgb") != palette:
            raise ValueError("task13_background_contrast_palette_failed")
        candidates = contrast.get("candidate_results")
        if not isinstance(candidates, list):
            raise ValueError("task13_background_contrast_results_missing")
        expected = background_contrast.choose_lightest_passing(candidates)
        if selected != expected.get("background_rgb_srgb"):
            raise ValueError("task13_background_contrast_selection_failed")
    if require_background_contrast is True and contrast is None:
        raise ValueError("task13_background_contrast_required")
    if require_background_contrast is False and contrast is not None:
        raise ValueError("task13_background_contrast_unexpected")
    split, expected_n = assignment(family, metadata["source"]["sample_id"])
    if metadata["source"]["split"] != split or n_views != expected_n:
        raise ValueError("task13_hash_assignment_mismatch")
    if optional.get("rotation_direction") != "perceived_clockwise":
        raise ValueError("task13_direction_contract_failed")
    if family == "ABO":
        plan = abo.plans(config, n_views)
        expected = ([float(index * 5) for index in plan["centers"]],
                    [float(index * 5) for index in plan["small_arc"]],
                    [float(index * 5) for index in plan["target"]])
    else:
        frame_plan, streams, centers = gso.plans(config, n_views)
        azimuths = {frame["name"]: float(frame["azimuth_degrees"]) for frame in frame_plan}
        expected = (centers, [azimuths[name] for name in streams["small_arc"]],
                    [azimuths[name] for name in streams["target"]])
    observed = (optional.get("view_center_azimuths_degrees"),
                optional.get("input_azimuths_degrees"),
                optional.get("target_azimuths_degrees"))
    if observed != expected:
        raise ValueError("task13_azimuth_plan_failed")


class TaskPipeline:
    def __init__(self, values: dict | None = None):
        values = values or {}
        self.config = PipelineConfig()
        self.root = Path(values.get("root", Path(__file__).resolve().parents[2]))
        self.stage = str(values.get("stage", "local"))
        self.pr_number = values.get("pr_number")
        self.head_sha = values.get("head_sha")
        self.approved_merge_commit = values.get("approved_merge_commit")
        self.generation_run_id = values.get("generation_run_id")
        self.output_root = Path(values.get("output_root", LOCAL_OUTPUT_ROOT))
        self.raw_cache = Path(values.get("raw_cache", "/tmp/task13-raw-cache"))
        self.abo_metadata_override = values.get("abo_metadata")
        self.gso_key_list_override = values.get("gso_key_list")
        self.num_samples = values.get("num_samples")
        self.sample_indices = set(values.get("sample_indices") or ())
        self.blender = str(values.get("blender", shutil.which("blender") or "blender"))
        background_contrast.validate_policy_contract()
        self.pipeline_commit = self._resolve_pipeline_commit()
        self.publish_uri = self._publication_uri()
        self._s3_client = None

    @property
    def s3(self):
        if self._s3_client is None:
            self._s3_client = boto3.client("s3", region_name="us-east-2")
        return self._s3_client

    def _publication_uri(self) -> str | None:
        if self.stage == "local":
            return None
        if (
            not isinstance(self.generation_run_id, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.generation_run_id)
        ):
            raise ValueError("formal_stage_requires_generation_run_id")
        if self.stage == "validation":
            if not isinstance(self.pr_number, int) or self.pr_number < 1 or not self.head_sha:
                raise ValueError("validation_stage_requires_pr_number_and_head_sha")
            self._verify_checkout(self.head_sha)
            return f"{VALIDATION_S3_URI}/runs/{self.generation_run_id}/gate-b"
        if self.stage == "final":
            if not self.approved_merge_commit:
                raise ValueError("final_stage_requires_approved_merge_commit")
            self._verify_checkout(self.approved_merge_commit)
            return f"{FINAL_S3_URI}/runs/{self.generation_run_id}/full"
        raise ValueError(f"unknown_stage:{self.stage}")

    def _resolve_pipeline_commit(self) -> str:
        if self.stage in {"validation", "final"}:
            return resolve_clean_commit(self.root)
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        )
        commit = result.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("git_head_is_not_full_lowercase_commit")
        return commit

    def _verify_checkout(self, expected: str) -> None:
        if self.pipeline_commit != expected:
            raise ValueError(
                f"checkout_head_mismatch:expected={expected}:actual={self.pipeline_commit}"
            )

    @staticmethod
    def _bucket_prefix() -> tuple[str, str]:
        parsed = urlparse(RAW_S3_URI)
        return parsed.netloc, parsed.path.strip("/")

    def _download(self, key: str, destination: Path) -> Path:
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(self._bucket_prefix()[0], key, str(destination))
        if destination.stat().st_size <= 0:
            raise ValueError(f"raw_object_empty:{key}")
        return destination

    def _abo_metadata(self) -> Path:
        if self.abo_metadata_override:
            return Path(self.abo_metadata_override)
        bucket, prefix = self._bucket_prefix()
        del bucket
        key = f"{prefix}/ABO/spins/metadata/spins.csv.gz"
        return self._download(key, self.raw_cache / "ABO" / "spins.csv.gz")

    def _gso_source_ids(self) -> list[str]:
        if self.gso_key_list_override:
            values = [line.strip().removesuffix(".zip") for line in
                      Path(self.gso_key_list_override).read_text(encoding="utf-8").splitlines()
                      if line.strip().endswith(".zip")]
            if len(values) != len(set(values)):
                raise ValueError("duplicate_gso_source_id")
            return sorted(values)
        bucket, prefix = self._bucket_prefix()
        source_prefix = f"{prefix}/GSO/"
        values = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=source_prefix):
            for item in page.get("Contents", []):
                name = Path(item["Key"]).name
                if name.endswith(".zip"):
                    values.append(name[:-4])
        if len(values) != len(set(values)):
            raise ValueError("duplicate_gso_source_id")
        return sorted(values)

    def candidates(self) -> list[Candidate]:
        candidates = []
        for source_id, rows in abo.eligible_spins(self._abo_metadata(), self.config):
            split, n_views = assignment("ABO", source_id)
            candidates.append(Candidate(
                len(candidates) + 1, "ABO", source_id, split, n_views,
                f"{RAW_S3_URI}/ABO/spins/original/{rows[0]['path'].rsplit('/', 1)[0]}/", rows,
            ))
        for source_id in self._gso_source_ids():
            split, n_views = assignment("GSO", source_id)
            candidates.append(Candidate(
                len(candidates) + 1, "GSO", source_id, split, n_views,
                f"{RAW_S3_URI}/GSO/{source_id}.zip", None,
            ))
        if not self.abo_metadata_override and not self.gso_key_list_override:
            if len(candidates) != 9085 or sum(c.family == "ABO" for c in candidates) != 8055:
                raise ValueError("approved_manifest_count_mismatch")
        return candidates

    def _selected_candidates(self) -> list[Candidate]:
        candidates = self.candidates()
        if self.num_samples is not None:
            candidates = candidates[: int(self.num_samples)]
        if self.sample_indices:
            maximum = max(self.sample_indices)
            if maximum > len(candidates):
                raise ValueError("requested_sample_index_exceeds_candidate_count")
            candidates = [candidate for candidate in candidates if candidate.ordinal in self.sample_indices]
        return candidates

    def _download_abo_frames(self, candidate: Candidate, destination: Path) -> list[Path]:
        bucket, prefix = self._bucket_prefix()
        del bucket
        del destination
        cache = self.raw_cache / "ABO" / "spins" / candidate.source_id
        rows = candidate.payload
        assert isinstance(rows, list)
        for row in rows:
            key = f"{prefix}/ABO/spins/original/{row['path']}"
            self._download(key, cache / f"{candidate.source_id}_{int(row['azimuth']):02d}.jpg")
        return abo.local_frame_paths(cache, candidate.source_id)

    def _download_gso_archive(self, candidate: Candidate) -> Path:
        _, prefix = self._bucket_prefix()
        key = f"{prefix}/GSO/{candidate.source_id}.zip"
        return self._download(key, self.raw_cache / "GSO" / f"{candidate.source_id}.zip")

    def _metadata(self, candidate: Candidate, input_path: Path, target_path: Path,
                  centers: list[float], input_positions: list[float],
                  target_positions: list[float],
                  contrast: dict | None = None) -> dict:
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET_NAME_ABO if candidate.family == "ABO" else DATASET_NAME_GSO,
                "split": candidate.split,
                "sample_id": candidate.source_id,
                "uri": candidate.source_uri,
            },
            "media": {
                "input": {"file": "input_video.mp4", **video_metadata(input_path)},
                "target": {"file": "target_video.mp4", **video_metadata(target_path)},
            },
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.pipeline_commit,
            },
            "optional": {
                "source_family": candidate.family,
                "view_count": candidate.n_views,
                "view_center_azimuths_degrees": centers,
                "input_azimuths_degrees": input_positions,
                "target_azimuths_degrees": target_positions,
                "rotation_direction": "perceived_clockwise",
            },
        }
        if contrast is not None:
            metadata["optional"]["background_contrast"] = contrast
        metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
        return metadata

    def _atomic_write(self, candidate: Candidate, input_path: Path, target_path: Path,
                      metadata: dict) -> Path:
        destination = self.output_root / candidate.sample_id
        require_contrast = (
            candidate.family == "GSO"
            and background_contrast.is_repair_sample(candidate.sample_id)
        )
        if destination.exists():
            validate_task_sample(
                destination,
                self.config,
                require_background_contrast=require_contrast,
                expected_commit=self.pipeline_commit,
            )
            print(f"[skip] {candidate.sample_id} already exists locally")
            return destination
        with tempfile.TemporaryDirectory(prefix="task13-publish-", dir=self.output_root) as temporary:
            staged_root = Path(temporary)
            staged = write_sample(TaskSample(candidate.sample_id, PROMPT, input_path, target_path, metadata),
                                  staged_root)
            validate_task_sample(
                staged,
                self.config,
                require_background_contrast=require_contrast,
                expected_commit=self.pipeline_commit,
            )
            staged.rename(destination)
        return destination

    def _process_abo(self, candidate: Candidate, work: Path) -> Path:
        frames = self._download_abo_frames(candidate, work / "source")
        plan = abo.plans(self.config, candidate.n_views)
        input_path, target_path = work / "input.mp4", work / "target.mp4"
        encode_images([frames[index] for index in plan["small_arc"]], input_path,
                      self.config.fps, self.config.resolution, work / "input_sequence")
        encode_images([frames[index] for index in plan["target"]], target_path,
                      self.config.fps, self.config.resolution, work / "target_sequence")
        metadata = self._metadata(
            candidate, input_path, target_path,
            [float(index * 5) for index in plan["centers"]],
            [float(index * 5) for index in plan["small_arc"]],
            [float(index * 5) for index in plan["target"]],
        )
        return self._atomic_write(candidate, input_path, target_path, metadata)

    def _process_gso(self, candidate: Candidate, work: Path) -> Path:
        archive = self._download_gso_archive(candidate)
        object_dir = work / "object"
        gso.safe_extract(archive, object_dir)
        frame_plan, streams, centers = gso.plans(self.config, candidate.n_views)
        frames_dir = work / "frames"
        repair = background_contrast.is_repair_sample(candidate.sample_id)
        gso.render(object_dir, frame_plan, frames_dir, self.config,
                   self.root / "src" / "pipeline" / "blender_render.py", self.blender,
                   transparent=repair)
        contrast = None
        input_path, target_path = work / "input.mp4", work / "target.mp4"
        azimuth_by_name = {frame["name"]: float(frame["azimuth_degrees"]) for frame in frame_plan}
        if repair:
            foreground_paths = {
                frame["name"]: frames_dir / f"{frame['name']}.png" for frame in frame_plan
            }
            foregrounds = {
                name: background_contrast.read_rgba(path) for name, path in foreground_paths.items()
            }
            candidate_results = []
            candidate_videos = {}
            for gray in background_contrast.PALETTE_GRAY_SRGB:
                candidate_root = work / f"background_{gray:03d}"
                candidate_frames = candidate_root / "frames"
                background_contrast.write_composited_frames(
                    foregrounds,
                    gray,
                    candidate_frames,
                )
                candidate_input = candidate_root / "input.mp4"
                candidate_target = candidate_root / "target.mp4"
                encode_images(
                    [candidate_frames / f"{name}.png" for name in streams["small_arc"]],
                    candidate_input,
                    self.config.fps,
                    self.config.resolution,
                    candidate_root / "input_sequence",
                )
                encode_images(
                    [candidate_frames / f"{name}.png" for name in streams["target"]],
                    candidate_target,
                    self.config.fps,
                    self.config.resolution,
                    candidate_root / "target_sequence",
                )
                view_metrics = background_contrast.analyze_encoded_video(
                    candidate_input,
                    streams["small_arc"],
                    foregrounds,
                    "input",
                    azimuth_by_name,
                    gray,
                )
                view_metrics.extend(background_contrast.analyze_encoded_video(
                    candidate_target,
                    streams["target"],
                    foregrounds,
                    "target",
                    azimuth_by_name,
                    gray,
                ))
                candidate_results.append(
                    background_contrast.candidate_result(gray, view_metrics)
                )
                candidate_videos[gray] = (candidate_input, candidate_target)
            contrast = background_contrast.diagnostics(foreground_paths, candidate_results)
            selected_gray = int(contrast["selected_background_rgb_srgb"][0])
            selected_input, selected_target = candidate_videos[selected_gray]
            shutil.move(str(selected_input), input_path)
            shutil.move(str(selected_target), target_path)
        else:
            encode_images(
                [frames_dir / f"{name}.png" for name in streams["small_arc"]],
                input_path,
                self.config.fps,
                self.config.resolution,
                work / "input_sequence",
            )
            encode_images(
                [frames_dir / f"{name}.png" for name in streams["target"]],
                target_path,
                self.config.fps,
                self.config.resolution,
                work / "target_sequence",
            )
        metadata = self._metadata(
            candidate, input_path, target_path, centers,
            [azimuth_by_name[name] for name in streams["small_arc"]],
            [azimuth_by_name[name] for name in streams["target"]],
            contrast,
        )
        return self._atomic_write(candidate, input_path, target_path, metadata)

    def run(self) -> list[Path]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        outputs, exclusions = [], []
        local_skips, remote_skips = [], []
        selected = self._selected_candidates()
        for candidate in selected:
            if self.publish_uri and sample_exists(
                candidate.sample_id,
                self.publish_uri,
                s3_client=self.s3,
                expected_commit=self.pipeline_commit,
            ):
                print(f"[skip] {candidate.sample_id} already exists in {self.stage}")
                remote_skips.append(candidate.sample_id)
                continue
            try:
                local_output = self.output_root / candidate.sample_id
                if local_output.exists():
                    validate_task_sample(
                        local_output,
                        self.config,
                        require_background_contrast=(
                            candidate.family == "GSO"
                            and background_contrast.is_repair_sample(candidate.sample_id)
                        ),
                        expected_commit=self.pipeline_commit,
                    )
                    print(f"[skip] {candidate.sample_id} already exists locally")
                    local_skips.append(candidate.sample_id)
                    output = local_output
                else:
                    with tempfile.TemporaryDirectory(
                        prefix=f"task13-{candidate.family.lower()}-"
                    ) as temporary:
                        work = Path(temporary)
                        output = (
                            self._process_abo(candidate, work)
                            if candidate.family == "ABO"
                            else self._process_gso(candidate, work)
                        )
                if self.publish_uri:
                    publish_sample(
                        output,
                        self.publish_uri,
                        s3_client=self.s3,
                        expected_commit=self.pipeline_commit,
                    )
                outputs.append(output)
            except (ValueError, OSError, subprocess.CalledProcessError) as error:
                exclusions.append({"sample_id": candidate.sample_id, "source_family": candidate.family,
                                   "source_id": candidate.source_id,
                                   "reason": str(error).splitlines()[0]})
                print(f"[exclude] {candidate.sample_id} {exclusions[-1]['reason']}")
        report = {
            "candidate_ids": [candidate.sample_id for candidate in selected],
            "outputs": [path.name for path in outputs],
            "local_skips": local_skips,
            "remote_skips": remote_skips,
            "exclusions": exclusions,
        }
        (self.output_root / "_run_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return outputs
