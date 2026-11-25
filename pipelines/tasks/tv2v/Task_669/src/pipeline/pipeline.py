"""Task 669 four-file generation and independent sample validation."""
from __future__ import annotations
import json, os, tempfile
from pathlib import Path
from typing import Any
from core.base import compute_sample_fingerprint, validate_metadata
from .annotations import Candidate, sha256_file
from .config import DEFAULT_CONFIG, PipelineConfig
from .video import audit_pair, encode_input, encode_target, probe_video, render_label_panel

CANONICAL_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")

def _validate_existing(root: Path, *, expected_commit: str, config: PipelineConfig) -> dict[str, Any]:
    if sorted(p.name for p in root.iterdir() if p.is_file()) != sorted(CANONICAL_FILES):
        raise ValueError("existing sample is incomplete")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=root.name, expected_commit=expected_commit, require_1_2=True)
    if (root / "prompt.txt").read_bytes() != config.prompt.encode(): raise ValueError("Prompt bytes differ")
    audit_pair(root / "input_video.mp4", root / "target_video.mp4", config=config)
    return {"status": "verified-existing", "sample_id": root.name}

def generate_sample(candidate: Candidate, *, raw_root: str | Path, output_root: str | Path,
                    expected_commit: str, annotation_sha256: str,
                    config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    config.validate()
    if len(expected_commit) != 40 or any(c not in "0123456789abcdef" for c in expected_commit):
        raise ValueError("expected_commit must be a full lowercase SHA")
    source = Path(raw_root) / candidate.source_relative_path
    if not source.is_file() or source.is_symlink(): raise FileNotFoundError(source)
    output = Path(output_root); sample_id = candidate.sample_id(config); root = output / sample_id
    if root.exists(): return _validate_existing(root, expected_commit=expected_commit, config=config)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{sample_id}-", dir=output) as temporary:
        temp = Path(temporary) / sample_id; temp.mkdir()
        input_path, target_path = temp / "input_video.mp4", temp / "target_video.mp4"
        panel_path = Path(temporary) / "panel.png"
        source_probe, input_probe, temporal_window = encode_input(source, input_path, config=config)
        panel = render_label_panel(candidate.publisher_label,
            height=input_probe.height, destination=panel_path, config=config)
        target_probe = encode_target(input_path, panel_path, target_path, config=config)
        pair_audit = audit_pair(input_path, target_path, config=config)
        (temp / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
        metadata = {
            "schema_version": "1.2", "sample_id": sample_id,
            "task": {"id": config.task_id, "name": config.task_name, "modality": "v2v"},
            "source": {"dataset": config.source_dataset, "split": "train", "sample_id": candidate.thermal_path,
                       "uri": config.source_uri(candidate.thermal_path)},
            "media": {"input": input_probe.media_dict("input_video.mp4"),
                      "target": target_probe.media_dict("target_video.mp4")},
            "pipeline": {"name": config.task_name, "version": config.pipeline_version, "commit": expected_commit},
            "optional": {
                "candidate_index": candidate.index, "rgb_path_for_pair_qc_only": candidate.rgb_path,
                "thermal_path": candidate.thermal_path, "publisher_class_id": candidate.class_id,
                "publisher_label": candidate.publisher_label, "archive_folder_label": candidate.folder_label,
                "archive_filename_prefix": candidate.filename_prefix, "prompt": config.prompt,
                "source_revision": config.source_revision, "source_archive_sha256": config.source_archive_sha256,
                "annotation_sha256": annotation_sha256,
                "source_video": {"sha256": sha256_file(source), "size_bytes": source.stat().st_size,
                    "width": source_probe.width, "height": source_probe.height, "fps": source_probe.fps,
                    "num_frames": source_probe.num_frames, "duration_seconds": source_probe.duration_seconds},
                "normalization": {"operation": "native-fps-frame-aligned-temporal-selection",
                    "audio_removed": True, "rgb_used_for_temperature_inference": False,
                    "temporal_window": temporal_window},
                "label_panel": panel, "pair_audit": pair_audit,
                "output_sha256": {"input_video.mp4": sha256_file(input_path),
                    "target_video.mp4": sha256_file(target_path), "prompt.txt": sha256_file(temp / "prompt.txt")},
            }, "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit=expected_commit, require_1_2=True)
        (temp / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, root)
    return {"status": "generated", "sample_id": sample_id,
            "input_sha256": sha256_file(root / "input_video.mp4"),
            "target_sha256": sha256_file(root / "target_video.mp4")}

def audit_sample(sample_root: str | Path, *, expected_commit: str,
                 config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    root = Path(sample_root); result = _validate_existing(root, expected_commit=expected_commit, config=config)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    window = metadata["optional"]["normalization"]["temporal_window"]
    if metadata["media"]["input"]["num_frames"] != window["output_num_frames"]:
        raise ValueError("Metadata temporal window differs from Input frame count")
    for name, digest in metadata["optional"]["output_sha256"].items():
        if sha256_file(root / name) != digest: raise ValueError(f"output hash drift: {name}")
    return {**result, "status": "valid", "fingerprint": metadata["identity"]["sample_fingerprint"]}
