"""Deterministic Task 171 Raw-to-sparse/full four-file Task 296 pipeline."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core import compute_sample_fingerprint, resolve_clean_commit

from . import config
from .media import probe_video, render_window, require_ffmpeg
from .sample_io import (
    TaskSample,
    publish_sample,
    remote_sample_exists,
    validate_task_sample,
    write_sample,
)
from .sources import (
    Candidate,
    build_inventory,
    make_s3_client,
    resolve_pairing_audit,
    resolve_source_video,
    select_candidates,
)


class TaskPipeline:
    def __init__(
        self,
        *,
        output_root: Path,
        local_only: bool,
        validation_s3_uri: str | None = None,
        validation_run_id: str | None = None,
        final_s3_uri: str | None = None,
        num_samples: int | None = None,
        candidate_indices: Iterable[int] | None = None,
        selection_file: Path | None = None,
        cache_root: Path,
        pairing_audit: Path | None = None,
        video_root: Path | None = None,
        aws_profile: str | None = None,
        inventory_only: bool = False,
    ):
        modes = sum(bool(value) for value in (local_only, validation_s3_uri, final_s3_uri))
        if modes != 1:
            raise ValueError("use exactly one of local_only, validation_s3_uri, or final_s3_uri")
        if bool(validation_s3_uri) != bool(validation_run_id):
            raise ValueError("validation_s3_uri and validation_run_id must be supplied together")
        if validation_s3_uri:
            expected = config.validation_s3_uri(str(validation_run_id))
            if validation_s3_uri.rstrip("/") != expected:
                raise ValueError(f"Validation URI must be exactly {expected}/")
        if final_s3_uri and final_s3_uri.rstrip("/") != config.FINAL_S3_URI:
            raise ValueError(f"Final URI must be exactly {config.FINAL_S3_URI}/")
        if inventory_only and not local_only:
            raise ValueError("inventory-only mode is local read-only preflight")
        self.output_root = Path(output_root)
        self.local_only = local_only
        self.remote_output_uri = validation_s3_uri or final_s3_uri
        self.num_samples = num_samples
        self.candidate_indices = list(candidate_indices) if candidate_indices else None
        self.selection_file = Path(selection_file) if selection_file else None
        self.cache_root = Path(cache_root)
        self.local_pairing_audit = Path(pairing_audit) if pairing_audit else None
        self.local_video_root = Path(video_root) if video_root else None
        self.aws_profile = aws_profile
        self.inventory_only = inventory_only
        self._client = None
        self._resolved_videos: dict[str, Path] = {}
        repository_root = Path(__file__).resolve().parents[5]
        self.producing_commit = (
            self._git_head(repository_root)
            if local_only
            else resolve_clean_commit(repository_root)
        )

    @staticmethod
    def _git_head(repository_root: Path) -> str:
        result = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()

    @property
    def client(self):
        if self._client is None:
            self._client = make_s3_client(self.aws_profile)
        return self._client

    def _pairing_audit(self) -> Path:
        client = None if self.local_pairing_audit is not None else self.client
        return resolve_pairing_audit(
            client=client,
            cache_root=self.cache_root,
            local_path=self.local_pairing_audit,
        )

    def _source_video(self, candidate: Candidate) -> Path:
        cached = self._resolved_videos.get(candidate.video_key)
        if cached is not None:
            return cached
        client = None if self.local_video_root is not None else self.client
        resolved = resolve_source_video(
            candidate,
            client=client,
            cache_root=self.cache_root,
            local_video_root=self.local_video_root,
        )
        self._resolved_videos[candidate.video_key] = resolved
        return resolved

    def _metadata(
        self,
        candidate: Candidate,
        *,
        input_video: Path,
        target_video: Path,
        sparse_frame_summary: dict[str, int | float],
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": config.DATASET_NAME,
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": candidate.video_uri,
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    **probe_video(input_video, require_no_audio=True),
                },
                "target": {
                    "file": "target_video.mp4",
                    **probe_video(target_video, require_no_audio=True),
                },
            },
            "pipeline": {
                "name": config.TASK_DIRECTORY_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": self.producing_commit,
            },
            "optional": {
                "structural_window_index": candidate.structural_index,
                "annotation_sequence_name": candidate.sequence,
                "view": candidate.view,
                "window_start_frame": candidate.window_start_frame,
                "window_end_frame_exclusive": candidate.window_end_frame_exclusive,
                "window_frames": candidate.window_frames,
                "partition_count": candidate.partition_count,
                "partition_index": candidate.partition_index,
                "annotation_member": candidate.annotation_member,
                "source_video_version_id": candidate.video_version_id,
                "source_video_sha256": candidate.video_sha256,
                "sparse_frame_summary": sparse_frame_summary,
            },
            "identity": {},
        }
        metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
        return metadata

    def _remote_complete(self, candidate: Candidate) -> bool:
        if self.remote_output_uri is None:
            return False
        return remote_sample_exists(
            candidate.sample_id,
            self.remote_output_uri,
            expected_commit=self.producing_commit,
            client=self.client,
            candidate=candidate,
        )

    def run(self) -> dict[str, Any]:
        pairing_audit = self._pairing_audit()
        inventory = build_inventory(pairing_audit)
        inventory_record = {
            "structural_windows": inventory.structural_window_count,
            "eligible_candidates": len(inventory.candidates),
            "candidates_by_split": inventory.candidates_by_split,
            "source_exclusion_counts": inventory.source_exclusion_counts,
            "window_length_counts": inventory.window_length_counts,
            "admitted_source_frames": inventory.admitted_source_frames,
            "structural_manifest_sha256": inventory.structural_manifest_sha256,
        }
        if self.inventory_only:
            return {
                "schema": "task296-inventory-result/1",
                "result": "PASS",
                "pipeline_version": config.PIPELINE_VERSION,
                "producing_commit": self.producing_commit,
                "inventory": inventory_record,
            }

        require_ffmpeg()
        selected = select_candidates(
            inventory.candidates,
            num_samples=self.num_samples,
            candidate_indices=self.candidate_indices,
            selection_file=self.selection_file,
        )
        self.output_root.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        for candidate in selected:
            destination = self.output_root / candidate.sample_id
            if destination.exists():
                audit = validate_task_sample(
                    destination,
                    expected_commit=self.producing_commit,
                    candidate=candidate,
                )
                status = "SKIPPED_VALID_LOCAL"
            elif self._remote_complete(candidate):
                audit = None
                status = "SKIPPED_VALID_REMOTE"
            else:
                source_video = self._source_video(candidate)
                with tempfile.TemporaryDirectory(prefix="task296-render-") as temporary:
                    temporary_root = Path(temporary)
                    input_video = temporary_root / "input_video.mp4"
                    target_video = temporary_root / "target_video.mp4"
                    stats = render_window(
                        source_video,
                        start_frame=candidate.window_start_frame,
                        frame_count=candidate.window_frames,
                        input_path=input_video,
                        target_path=target_video,
                    )
                    metadata = self._metadata(
                        candidate,
                        input_video=input_video,
                        target_video=target_video,
                        sparse_frame_summary=stats.as_metadata(),
                    )
                    write_sample(
                        TaskSample(
                            sample_id=candidate.sample_id,
                            prompt=config.PROMPT,
                            input_video=input_video,
                            target_video=target_video,
                            metadata=metadata,
                        ),
                        self.output_root,
                        candidate=candidate,
                    )
                audit = validate_task_sample(
                    destination,
                    expected_commit=self.producing_commit,
                    candidate=candidate,
                )
                status = "GENERATED_LOCAL"
            receipts: list[dict[str, Any]] = []
            if self.remote_output_uri is not None and destination.exists():
                receipts = publish_sample(
                    destination,
                    self.remote_output_uri,
                    expected_commit=self.producing_commit,
                    client=self.client,
                    candidate=candidate,
                )
                if receipts:
                    status = "GENERATED_AND_PUBLISHED"
            records.append(
                {
                    "candidate_index": candidate.index,
                    "structural_window_index": candidate.structural_index,
                    "sample_id": candidate.sample_id,
                    "status": status,
                    "local_audit": audit,
                    "published_objects": receipts,
                }
            )
        return {
            "schema": "task296-generation-result/1",
            "result": "PASS",
            "pipeline_version": config.PIPELINE_VERSION,
            "producing_commit": self.producing_commit,
            "inventory": inventory_record,
            "requested_candidate_count": len(selected),
            "records": records,
        }


def result_json(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2) + "\n"
