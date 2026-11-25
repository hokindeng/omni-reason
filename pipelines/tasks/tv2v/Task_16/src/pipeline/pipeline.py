"""Approved Task 16 sparse-to-dense RealEstate10K pipeline."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from core import TaskSample, compute_sample_fingerprint, video_metadata, write_sample

from .config import (
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    RAW_ARCHIVE_URI,
    TASK_ID,
    TASK_NAME,
)
from .cache import SOURCE_CACHE_DISABLED, SOURCE_CACHE_POLICIES
from .ledger import CandidateLedger
from .mapping import CandidateRejected, map_frames, selected_indices, sparse_view_count
from .media import (
    download_video,
    extract_interval_frames,
    probe_decoded_video,
    render_pair,
)
from .screening import (
    SENSITIVE_CONTENT_ENFORCED,
    SENSITIVE_CONTENT_IGNORED,
    IntervalScreener,
    load_human_screening,
    write_human_screening_template,
)
from .source import RealEstate10KArchive, SourceCandidate
from .store import OutputStore
from .validate import validate_task16_sample


def sample_id_for_ordinal(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


class SceneNovelViewPipeline:
    def __init__(
        self,
        screener: IntervalScreener | None = None,
        *,
        source_cache_root: Path | None = None,
        source_cache_policy: str = SOURCE_CACHE_DISABLED,
    ) -> None:
        if source_cache_policy not in SOURCE_CACHE_POLICIES:
            raise ValueError(f"unsupported source cache policy: {source_cache_policy}")
        if (
            source_cache_policy == SOURCE_CACHE_DISABLED
            and source_cache_root is not None
        ):
            raise ValueError("source cache root must not be supplied in disabled mode")
        if source_cache_policy != SOURCE_CACHE_DISABLED and source_cache_root is None:
            raise ValueError("required source cache policy needs a cache root")
        self.screener = screener or IntervalScreener()
        self.source_cache_root = source_cache_root
        self.source_cache_policy = source_cache_policy

    @staticmethod
    def _selected_ordinals(
        candidate_count: int,
        *,
        num_samples: int | None,
        candidate_indices: set[int] | None,
    ) -> list[int]:
        if candidate_indices is not None:
            if (
                not candidate_indices
                or min(candidate_indices) < 1
                or max(candidate_indices) > candidate_count
            ):
                raise ValueError(
                    "candidate index is outside the deterministic train inventory"
                )
            if num_samples is not None and len(candidate_indices) != num_samples:
                raise ValueError(
                    "--num-samples must equal the number of --candidate-indices"
                )
            return sorted(candidate_indices)
        limit = (
            candidate_count
            if num_samples is None
            else min(num_samples, candidate_count)
        )
        return list(range(1, limit + 1))

    def _validate_existing_identity(
        self,
        sample_directory: Path,
        candidate: SourceCandidate,
        human_screening_ledger: Path | None,
    ) -> dict:
        validate_task16_sample(sample_directory)
        metadata = json.loads(
            (sample_directory / "metadata.json").read_text(encoding="utf-8")
        )
        if metadata["source"]["sample_id"] != candidate.clip_id:
            raise ValueError(
                "existing sample ID is bound to a different source candidate"
            )
        optional = metadata.get("optional")
        screening = optional.get("screening") if isinstance(optional, dict) else None
        if not isinstance(screening, dict):
            raise ValueError("existing sample has no screening audit record")
        active_policy = self.screener.sensitive_content_policy
        if screening.get("sensitive_content_policy") != active_policy:
            raise ValueError(
                "existing sample screening policy does not match active policy"
            )
        if active_policy == SENSITIVE_CONTENT_IGNORED:
            if (
                screening.get("human_screening_performed") is not False
                or screening.get("residual_human_review")
                != "not_performed_leader_override"
                or "reviewed_frame_count" in screening
            ):
                raise ValueError(
                    "existing sample leader-waiver audit markers are invalid"
                )
        elif active_policy == SENSITIVE_CONTENT_ENFORCED:
            if (
                screening.get("human_screening_performed") is not True
                or screening.get("residual_human_review") != "pass"
                or not isinstance(screening.get("reviewed_frame_count"), int)
                or screening["reviewed_frame_count"] < 1
            ):
                raise ValueError(
                    "existing sample enforced screening audit markers are invalid"
                )
            if human_screening_ledger is None:
                raise ValueError(
                    "human screening ledger is required to resume enforced samples"
                )
            interval = optional.get("candidate_interval_decoded_indices")
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or any(not isinstance(value, int) for value in interval)
                or interval[0] < 0
                or interval[1] < interval[0]
            ):
                raise ValueError(
                    "existing sample has invalid screening interval audit markers"
                )
            human_record = load_human_screening(
                human_screening_ledger,
                candidate,
                first_index=interval[0],
                last_index=interval[1],
            )
            if (
                human_record["reviewed_frame_count"]
                != screening["reviewed_frame_count"]
            ):
                raise ValueError(
                    "existing sample human screening record does not match active ledger"
                )
        else:
            raise ValueError(f"unsupported sensitive-content policy: {active_policy}")
        if (
            screening.get("automated_detector_binding")
            != self.screener.detector_binding()
        ):
            raise ValueError(
                "existing sample detector binding does not match active policy"
            )
        return metadata

    def _decode_and_map(self, candidate: SourceCandidate, work_directory: Path):
        n_sparse = sparse_view_count(candidate.clip_id)
        selected_indices(
            len(candidate.timestamps_us),
            candidate.timestamps_us[-1] - candidate.timestamps_us[0],
            n_sparse,
        )
        source_video = download_video(
            candidate,
            work_directory,
            source_cache_root=self.source_cache_root,
            source_cache_policy=self.source_cache_policy,
        )
        decoded = probe_decoded_video(source_video)
        mapping = map_frames(candidate.timestamps_us, decoded.pts_us, n_sparse)
        interval_frames = extract_interval_frames(
            decoded,
            mapping.interval_first_decoded_index,
            mapping.interval_last_decoded_index,
            work_directory / "interval-frames",
        )
        return n_sparse, mapping, interval_frames

    def prepare_screening(
        self,
        archive: RealEstate10KArchive,
        destination_root: Path,
        *,
        num_samples: int | None,
        candidate_indices: set[int] | None,
        ledger: CandidateLedger,
    ) -> list[Path]:
        names = archive.member_names()
        ordinals = self._selected_ordinals(
            len(names), num_samples=num_samples, candidate_indices=candidate_indices
        )
        outputs: list[Path] = []
        for ordinal in ordinals:
            member_name = names[ordinal - 1]
            fallback_clip_id = f"train/{Path(member_name).stem}"
            detector_binding = None
            try:
                candidate = archive.parse_candidate(member_name, ordinal)
                with tempfile.TemporaryDirectory(
                    prefix="task16-screening-"
                ) as temporary:
                    work = Path(temporary)
                    _, mapping, interval_frames = self._decode_and_map(candidate, work)
                    result = self.screener.screen(interval_frames)
                    detector_binding = result.detector_binding
                    if result.reason_codes:
                        raise CandidateRejected(*result.reason_codes)
                    destination = (
                        destination_root
                        / f"{ordinal:09d}_{Path(candidate.clip_id).name}"
                    )
                    if destination.exists():
                        raise FileExistsError(
                            f"screening packet already exists: {destination}"
                        )
                    shutil.copytree(
                        work / "interval-frames", destination / "interval-frames"
                    )
                    (destination / "automated_screening.json").write_text(
                        json.dumps(
                            {
                                "schema": "task16-automated-screening/1",
                                "clip_id": candidate.clip_id,
                                "video_id": candidate.video_id,
                                "interval_first_decoded_index": mapping.interval_first_decoded_index,
                                "interval_last_decoded_index": mapping.interval_last_decoded_index,
                                "screened_frame_count": len(interval_frames),
                                "reason_codes": [],
                                "detector_binding": result.detector_binding,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if self.screener.sensitive_content_ignored:
                        (destination / "sensitive_content_waiver.json").write_text(
                            json.dumps(
                                {
                                    "schema": "task16-sensitive-content-waiver/1",
                                    "policy": SENSITIVE_CONTENT_IGNORED,
                                    "human_screening_performed": False,
                                    "authority": "leader override relayed by task owner",
                                },
                                indent=2,
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                    else:
                        write_human_screening_template(
                            destination / "human_screening.template.json",
                            candidate,
                            first_index=mapping.interval_first_decoded_index,
                            last_index=mapping.interval_last_decoded_index,
                        )
                    outputs.append(destination)
            except CandidateRejected as exc:
                ledger.record(
                    ordinal=ordinal,
                    clip_id=fallback_clip_id,
                    status="rejected",
                    reason_codes=list(exc.reason_codes),
                    detector_binding=detector_binding,
                )
        return outputs

    def _metadata(
        self,
        candidate: SourceCandidate,
        sample_id: str,
        *,
        n_sparse: int,
        mapping,
        input_path: Path,
        target_path: Path,
        detector_binding: dict,
        human_record: dict | None,
    ) -> dict:
        input_media = video_metadata(input_path)
        target_media = video_metadata(target_path)
        optional = {
            "raw_member": candidate.member_name,
            "source_video_id": candidate.video_id,
            "n_sparse_views": n_sparse,
            "target_num_frames": len(mapping.target_raw_indices),
            "raw_timestamps_us": list(candidate.timestamps_us),
            "target_raw_row_indices": list(mapping.target_raw_indices),
            "sparse_target_indices": list(mapping.sparse_target_indices),
            "target_decoded_frame_indices": list(mapping.target_decoded_indices),
            "target_decoded_pts_us": list(mapping.target_pts_us),
            "candidate_interval_decoded_indices": [
                mapping.interval_first_decoded_index,
                mapping.interval_last_decoded_index,
            ],
        }
        if self.screener.sensitive_content_ignored:
            optional["screening"] = {
                "scope": "every decoded frame in the inclusive mapped candidate interval",
                "automated_detector_binding": detector_binding,
                "sensitive_content_policy": SENSITIVE_CONTENT_IGNORED,
                "human_screening_performed": False,
                "residual_human_review": "not_performed_leader_override",
            }
        else:
            if human_record is None:
                raise ValueError("human screening record is required in enforced mode")
            optional["screening"] = {
                "scope": "every decoded frame in the inclusive mapped candidate interval",
                "reviewed_frame_count": human_record["reviewed_frame_count"],
                "automated_detector_binding": detector_binding,
                "sensitive_content_policy": SENSITIVE_CONTENT_ENFORCED,
                "human_screening_performed": True,
                "residual_human_review": "pass",
            }
        metadata = {
            "schema_version": "1.1",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "RealEstate10K",
                "split": "train",
                "sample_id": candidate.clip_id,
                "uri": RAW_ARCHIVE_URI,
            },
            "media": {
                "input": {"file": "input_video.mp4", **input_media},
                "target": {"file": "target_video.mp4", **target_media},
            },
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION},
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def generate(
        self,
        archive: RealEstate10KArchive,
        store: OutputStore,
        *,
        num_samples: int | None,
        candidate_indices: set[int] | None,
        human_screening_ledger: Path | None,
        ledger: CandidateLedger,
    ) -> list[str]:
        names = archive.member_names()
        ordinals = self._selected_ordinals(
            len(names), num_samples=num_samples, candidate_indices=candidate_indices
        )
        outputs: list[str] = []
        for ordinal in ordinals:
            member_name = names[ordinal - 1]
            fallback_clip_id = f"train/{Path(member_name).stem}"
            sample_id = sample_id_for_ordinal(ordinal)
            detector_binding = None
            try:
                candidate = archive.parse_candidate(member_name, ordinal)
                with tempfile.TemporaryDirectory(
                    prefix="task16-generate-"
                ) as temporary:
                    work = Path(temporary)
                    existing = work / "existing" / sample_id
                    if store.materialize_existing(sample_id, existing):
                        existing_metadata = self._validate_existing_identity(
                            existing,
                            candidate,
                            human_screening_ledger,
                        )
                        existing_binding = existing_metadata["optional"]["screening"][
                            "automated_detector_binding"
                        ]
                        ledger.record(
                            ordinal=ordinal,
                            clip_id=candidate.clip_id,
                            status="accepted",
                            reason_codes=[],
                            sample_id=sample_id,
                            detector_binding=existing_binding,
                        )
                        outputs.append(store.location(sample_id))
                        continue
                    n_sparse, mapping, interval_frames = self._decode_and_map(
                        candidate, work
                    )
                    screening = self.screener.screen(interval_frames)
                    detector_binding = screening.detector_binding
                    if screening.reason_codes:
                        raise CandidateRejected(*screening.reason_codes)
                    human_record = None
                    if not self.screener.sensitive_content_ignored:
                        if human_screening_ledger is None:
                            raise ValueError(
                                "human screening ledger is required in enforced mode"
                            )
                        human_record = load_human_screening(
                            human_screening_ledger,
                            candidate,
                            first_index=mapping.interval_first_decoded_index,
                            last_index=mapping.interval_last_decoded_index,
                        )
                    render_root = work / "render"
                    render_root.mkdir()
                    input_path, target_path = render_pair(
                        interval_frames,
                        mapping.interval_first_decoded_index,
                        mapping.target_decoded_indices,
                        mapping.sparse_target_indices,
                        render_root,
                    )
                    prompt = PROMPT_TEMPLATE.format(
                        n=n_sparse, f=len(mapping.target_raw_indices)
                    )
                    metadata = self._metadata(
                        candidate,
                        sample_id,
                        n_sparse=n_sparse,
                        mapping=mapping,
                        input_path=input_path,
                        target_path=target_path,
                        detector_binding=screening.detector_binding,
                        human_record=human_record,
                    )
                    sample_root = work / "sample"
                    sample_directory = write_sample(
                        TaskSample(
                            sample_id, prompt, input_path, target_path, metadata
                        ),
                        sample_root,
                    )
                    validate_task16_sample(sample_directory)
                    output = store.publish(sample_directory)
                    ledger.record(
                        ordinal=ordinal,
                        clip_id=candidate.clip_id,
                        status="accepted",
                        reason_codes=[],
                        sample_id=sample_id,
                        detector_binding=screening.detector_binding,
                    )
                    outputs.append(output)
            except CandidateRejected as exc:
                ledger.record(
                    ordinal=ordinal,
                    clip_id=fallback_clip_id,
                    status="rejected",
                    reason_codes=list(exc.reason_codes),
                    detector_binding=detector_binding,
                )
        return outputs
