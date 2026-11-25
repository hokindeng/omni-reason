"""Deterministic four-file generation from official SA-FARI masklets."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from core.base import TaskSample, validate_sample, write_sample

from . import config
from .render import render_pair
from .sources import load_candidates, select_gate_b, sha256_file


def _annotation_root(raw_root: Path) -> Path:
    root = raw_root / "source" / "annotation"
    test = root / "sa_fari_test_ext.json"
    if not test.is_file():
        raise FileNotFoundError("raw root lacks source/annotation/sa_fari_test_ext.json")
    if test.stat().st_size != 56_052_615:
        raise ValueError("SA-FARI test annotation byte size changed")
    if sha256_file(test) != "6c07baa0c7290542a78ee691d2a429fe328edbc8496f5f895d67f5d3cbaf0bb7":
        raise ValueError("SA-FARI test annotation SHA-256 changed")
    return root


def generate(
    *,
    raw_root: Path,
    output_root: Path,
    commit: str,
    gate_b: bool = False,
    num_samples: int | None = None,
    video_names: tuple[str, ...] | None = None,
    shard_index: int | None = None,
    shard_count: int | None = None,
) -> dict[str, object]:
    annotation_root = _annotation_root(raw_root)
    receipt_path = raw_root / "source" / "receipts" / "gate_b.json"
    if not receipt_path.is_file():
        raise FileNotFoundError("raw root lacks immutable source/receipts/gate_b.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != "task556-safari-raw-receipt/1":
        raise ValueError("raw receipt schema changed")
    census = load_candidates(annotation_root)
    candidates = select_gate_b(census) if gate_b else census
    if video_names is not None:
        by_name = {candidate.video_name: candidate for candidate in census}
        missing = set(video_names) - set(by_name)
        if missing:
            raise ValueError(f"requested SA-FARI videos are absent: {sorted(missing)}")
        candidates = tuple(by_name[name] for name in video_names)
    if (shard_index is None) != (shard_count is None):
        raise ValueError("shard_index and shard_count must be supplied together")
    if shard_count is not None:
        if shard_count <= 0 or shard_index is None or not 0 <= shard_index < shard_count:
            raise ValueError("invalid deterministic shard")
        candidates = tuple(
            candidate for index, candidate in enumerate(candidates)
            if index % shard_count == shard_index
        )
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        candidates = candidates[:num_samples]
    result: dict[str, object] = {"written": 0, "skipped": 0}
    for candidate in candidates:
        frame_root = raw_root / "source" / candidate.split / "JPEGImages_6fps"
        manifest_path = raw_root / "source" / "manifests" / f"{candidate.video_name}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        unsigned_manifest = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        observed_manifest_digest = __import__("hashlib").sha256(
            json.dumps(unsigned_manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        if observed_manifest_digest != manifest.get("manifest_sha256"):
            raise ValueError(f"source manifest digest differs: {candidate.video_name}")
        for frame_record in manifest["frames"]:
            frame_path = frame_root / frame_record["path"]
            if frame_path.stat().st_size != int(frame_record["bytes"]) or sha256_file(frame_path) != frame_record["sha256"]:
                raise ValueError(f"source frame identity differs: {frame_record['path']}")
        manifest_version = receipt["manifest_versions"][candidate.video_name]
        destination = output_root / candidate.sample_id
        if destination.exists():
            metadata = validate_sample(destination, commit, candidate.sample_id)
            expected_uri = (
                f"{config.RAW_S3_PREFIX}/source/manifests/{candidate.video_name}.json"
                f"?versionId={manifest_version}"
            )
            if metadata["source"]["sample_id"] != candidate.video_name or metadata["source"]["uri"] != expected_uri:
                raise ValueError(f"existing sample source identity collision: {candidate.sample_id}")
            if (destination / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
                raise ValueError(f"existing sample Prompt collision: {candidate.sample_id}")
            result["skipped"] = int(result["skipped"]) + 1
            continue
        with tempfile.TemporaryDirectory(prefix="task556-") as temporary:
            temp = Path(temporary)
            input_path = temp / "input_video.mp4"
            target_path = temp / "target_video.mp4"
            rendered = render_pair(frame_root, candidate, input_path, target_path)
            phrases = sorted({str(annotation["noun_phrase"]) for annotation in candidate.annotations})
            annotation_identity = {
                "video": candidate.video,
                "annotations": list(candidate.annotations),
            }
            annotation_digest = __import__("hashlib").sha256(
                json.dumps(annotation_identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            manifest_uri = (
                f"{config.RAW_S3_PREFIX}/source/manifests/{candidate.video_name}.json"
                f"?versionId={manifest_version}"
            )
            source = {
                "dataset": config.SOURCE_DATASET,
                "split": candidate.split,
                "sample_id": candidate.video_name,
                "uri": manifest_uri,
            }
            optional = {
                "source_page": config.SOURCE_PAGE,
                "source_license": config.SOURCE_LICENSE,
                "publisher_annotation_fps": config.ANNOTATION_FPS,
                "publisher_source_fps": candidate.video.get("video_fps"),
                "publisher_source_num_frames": candidate.video.get("video_num_frames"),
                "publisher_annotation_frames": int(candidate.video["length"]),
                "location_id": str(candidate.video.get("location_id")),
                "species": phrases,
                "masklet_ids": [int(annotation["id"]) for annotation in candidate.annotations],
                "masklet_count": len(candidate.annotations),
                "annotation_digest": annotation_digest,
                "annotated_frame_indices": rendered["annotated_frame_indices"],
                "identity_colors_rgb": rendered["identity_colors_rgb"],
                "render_policy": "exact-publisher-rle-mask-stable-identity-color-no-text",
                "complete_annotation_sequence": True,
            }
            sample = TaskSample(
                sample_id=candidate.sample_id,
                input_video=input_path,
                target_video=target_path,
                prompt=config.PROMPT,
                task={"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
                source=source,
                pipeline={"name": config.TASK_NAME, "version": config.PIPELINE_VERSION, "commit": commit},
                optional=optional,
            )
            status, _ = write_sample(sample, output_root)
            result[status] = int(result[status]) + 1
    result.update({
        "candidate_count": len(census),
        "requested_count": len(candidates),
        "gate_b": gate_b,
        "video_names": list(video_names) if video_names is not None else None,
        "shard_index": shard_index,
        "shard_count": shard_count,
    })
    return result
