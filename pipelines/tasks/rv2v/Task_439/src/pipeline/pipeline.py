"""End-to-end Task 439 reference-guided RV2V pipeline."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from core import write_sample

from .config import (
    CONTAINER_DIMENSIONS_MM,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    WATER_ARCHIVE_SHA256,
    PipelineConfig,
)
from .render import render_pair, render_reference
from .signals import OverflowSeries, estimate_overflow
from .sources import (
    Candidate,
    discover_candidates,
    extract_member,
    read_timeseries,
    read_vector,
    sha256_file,
)

STATUS_ORDER = {"SAFE": 0, "WATCH": 1, "NEAR_FULL": 2, "OVERFLOW": 3}


def _maximum_status(state: OverflowSeries) -> str:
    return max(state.status, key=lambda value: STATUS_ORDER[value])


def _estimate_state(zf: ZipFile, candidate: Candidate) -> OverflowSeries:
    ps_start, psframe = read_timeseries(zf, candidate.psframe_member, 2)
    force_start, force = read_timeseries(zf, candidate.force_member, 7)
    pose_start, pose = read_timeseries(zf, candidate.pose_member, 15)
    if len({ps_start, force_start, pose_start}) != 1:
        raise ValueError("sensor/video start timestamps differ")
    indices = psframe[:, 1].astype(np.int64)
    if not np.array_equal(indices, np.arange(len(indices), dtype=np.int64)):
        raise ValueError("psframe video indices are not continuous from zero")
    return estimate_overflow(
        psframe[:, 0],
        force,
        pose,
        read_vector(zf, candidate.empty_member),
        read_vector(zf, candidate.initial_member),
        read_vector(zf, candidate.final_member),
        CONTAINER_DIMENSIONS_MM[candidate.container_id],
    )


def summarize_candidates(
    zf: ZipFile, candidates: list[Candidate]
) -> dict[int, dict[str, object]]:
    summaries: dict[int, dict[str, object]] = {}
    for candidate in candidates:
        state = _estimate_state(zf, candidate)
        summaries[candidate.ordinal] = {
            "maximum_overflow_status": _maximum_status(state),
            "maximum_receiver_fill_fraction": round(
                float(state.received_fraction.max()), 6
            ),
        }
    return summaries


def select_reference_candidate(
    query: Candidate,
    candidates: list[Candidate],
    summaries: dict[int, dict[str, object]],
) -> Candidate:
    """Choose the fullest different trial for the same receiver, deterministically."""
    eligible = [
        candidate
        for candidate in candidates
        if candidate.container_id == query.container_id
        and candidate.member_hash != query.member_hash
    ]
    if not eligible:
        raise ValueError(
            f"no different reference trial for receiver {query.container_id}"
        )
    return min(
        eligible,
        key=lambda candidate: (
            -float(summaries[candidate.ordinal]["maximum_receiver_fill_fraction"]),
            candidate.ordinal,
        ),
    )


def _metadata(
    query: Candidate,
    reference: Candidate,
    commit: str,
    query_summary: dict[str, object],
    reference_summary: dict[str, object],
) -> dict[str, object]:
    prompt_hash = hashlib.sha256((PROMPT.rstrip() + "\n").encode("utf-8")).hexdigest()
    return {
        "schema_version": "1.0",
        "sample_id": f"{TASK_ID}_{TASK_NAME}_{query.ordinal:09d}",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": f"{SOURCE_DATASET}@sha256:{WATER_ARCHIVE_SHA256}",
            "split": "official/water",
            "sample_id": query.public_source_id,
            "uri": (
                f"{RAW_S3_URI}source/water.zip"
                f"#member-path-sha256={query.member_hash}"
            ),
        },
        "media": {},
        "reference": {},
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "candidate_ordinal": query.ordinal,
            "source_archive_sha256": WATER_ARCHIVE_SHA256,
            "source_member_path_sha256": query.member_hash,
            "source_pair_path_sha256": query.pair_hash,
            "source_video_sha256": query_summary["source_video_sha256"],
            "material": "water",
            "cup_id": query.cup_id,
            "receiver_id": query.container_id,
            "trial_number": query.trial_number,
            "overflow_estimator": "endpoint-force-transfer_plus_tracker-tilt/v1",
            "overflow_status_thresholds": {
                "SAFE": "fraction<0.70",
                "WATCH": "0.70<=fraction<0.85",
                "NEAR_FULL": "0.85<=fraction<1.00",
                "OVERFLOW": "fraction>=1.00",
            },
            "maximum_overflow_status": query_summary["maximum_overflow_status"],
            "maximum_receiver_fill_fraction": query_summary[
                "maximum_receiver_fill_fraction"
            ],
            "overflow_is_capacity_exceedance_estimate": True,
            "reference_pairing_rule": (
                "same receiver; different source trial; maximum estimated fill; "
                "ordinal tie-break"
            ),
            "reference_source_sample_id": reference.public_source_id,
            "reference_source_member_path_sha256": reference.member_hash,
            "reference_source_video_sha256": reference_summary[
                "source_video_sha256"
            ],
            "reference_receiver_id": reference.container_id,
            "reference_trial_number": reference.trial_number,
            "reference_maximum_overflow_status": reference_summary[
                "maximum_overflow_status"
            ],
            "reference_maximum_receiver_fill_fraction": reference_summary[
                "maximum_receiver_fill_fraction"
            ],
            "reference_is_different_source_trial": True,
            "reference_panel_mode": "static_four_class_legend_no_active_status",
            "reference_controls": [
                "panel style",
                "ordered status labels",
                "fixed category colors and layout",
            ],
            "reference_does_not_control": [
                "query action",
                "query timing",
                "query identity",
                "query active status",
                "query capacity progression",
            ],
            "audio_included": False,
            "prompt_sha256": prompt_hash,
        },
        "identity": {},
    }


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()

    def _select(self, candidates: list[Candidate]) -> list[Candidate]:
        selected = candidates
        if self.config.candidate_indices is not None:
            requested = set(self.config.candidate_indices)
            selected = [
                candidate
                for candidate in candidates
                if candidate.ordinal + 1 in requested
            ]
            missing = requested - {candidate.ordinal + 1 for candidate in selected}
            if missing:
                raise ValueError(f"candidate indices out of range: {sorted(missing)}")
        if self.config.num_samples is not None:
            selected = selected[: self.config.num_samples]
        return selected

    def _generate(
        self,
        zf: ZipFile,
        query: Candidate,
        reference: Candidate,
        census: dict[int, dict[str, object]],
    ) -> Path:
        with tempfile.TemporaryDirectory(prefix="task439-rv2v-") as temporary:
            root = Path(temporary)
            query_avi = root / "query.avi"
            reference_avi = root / "reference.avi"
            input_video = root / "input_video.mp4"
            target_video = root / "target_video.mp4"
            reference_video = root / "overflow_status_example.mp4"

            extract_member(zf, query.video_member, query_avi)
            query_state = _estimate_state(zf, query)
            render_pair(query_avi, input_video, target_video, query_state)

            extract_member(zf, reference.video_member, reference_avi)
            render_reference(reference_avi, reference_video)

            query_summary = {
                **census[query.ordinal],
                "source_video_sha256": sha256_file(query_avi),
            }
            reference_summary = {
                **census[reference.ordinal],
                "source_video_sha256": sha256_file(reference_avi),
            }
            metadata = _metadata(
                query,
                reference,
                self.config.pipeline_commit,
                query_summary,
                reference_summary,
            )
            status, destination = write_sample(
                self.config.output_dir,
                str(metadata["sample_id"]),
                input_video,
                target_video,
                reference_video,
                PROMPT,
                metadata,
            )
            print(
                f"{status} {destination.name} source={query.public_source_id} "
                f"reference={reference.public_source_id} "
                f"overflow_status={query_summary['maximum_overflow_status']}"
            )
            return destination

    def run(self) -> list[Path]:
        archive, candidates = discover_candidates(self.config.raw_dir)
        selected = self._select(candidates)
        outputs: list[Path] = []
        with ZipFile(archive) as zf:
            census = summarize_candidates(zf, candidates)
            for query in selected:
                reference = select_reference_candidate(query, candidates, census)
                outputs.append(self._generate(zf, query, reference, census))
        return outputs
