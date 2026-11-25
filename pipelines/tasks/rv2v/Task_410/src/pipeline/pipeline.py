from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from scipy.io import loadmat

from core.base import TaskSample, canonical_fingerprint, image_metadata, sha256_file, validate_sample, video_metadata, write_sample
from .config import *
from .render import decoded_pair_audit, render_pair, render_reference


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_selection(path: Path, frozen_manifest: Path) -> list[dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != "task410-formal-revision-selection/1" or document.get("count") != 8:
        raise ValueError("unexpected Task 410 Validation selection")
    ids = document.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != 8 or len(set(ids)) != 8:
        raise ValueError("Validation selection must contain exactly 8 unique IDs")
    official = {row["sample_id"]: row for line in frozen_manifest.read_text(encoding="utf-8").splitlines() for row in [json.loads(line)]}
    if any(value not in official for value in ids): raise ValueError("selection ID absent from frozen manifest")
    samples = [official[value] for value in ids]
    ids = [sample["sample_id"] for sample in samples]
    lifespans = [sample["source_lifespan_id"] for sample in samples]
    if len(ids) != len(set(ids)) or len(lifespans) != len(set(lifespans)):
        raise ValueError("duplicate sample or lifespan in Validation selection")
    transitions = [sample for sample in samples if sample["contains_transition"]]
    stable = [sample for sample in samples if not sample["contains_transition"]]
    kinds = {value for sample in samples for value in sample["transitions_present"]}
    if len(transitions) != 6 or len(stable) != 2 or not set(document["required_transition_types"]) <= kinds:
        raise ValueError("formal revision coverage contract failed")
    return samples


def verify_frozen_manifest(path: Path, samples: list[dict]) -> None:
    if sha256(path) != FROZEN_MANIFEST_SHA256:
        raise ValueError("frozen generation manifest checksum mismatch")
    official = {json.loads(line)["sample_id"]: json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()}
    for sample in samples:
        if official.get(sample["sample_id"]) != sample:
            raise ValueError(f"Validation selection drift: {sample['sample_id']}")


class Task410Pipeline:
    def __init__(self, selection: Path, frozen_manifest: Path, source_root: Path, output_root: Path, *, commit: str):
        self.samples = load_selection(selection, frozen_manifest)
        verify_frozen_manifest(frozen_manifest, self.samples)
        self.source_root = source_root; self.output_root = output_root; self.commit = commit
        self.reference_path = output_root.parent / "_task410_reference.png"
        exemplar_payloads = {}
        for code, (lifespan_id, mat_name) in EXEMPLAR_SOURCES.items():
            payload = loadmat(source_root / mat_name)
            exemplar_payloads[code] = (payload["vid"], payload["deep"].reshape(-1).astype(int).tolist(), {"lifespan_id": lifespan_id, "source_mat_path": mat_name, "source_split": "training"})
        self.reference_provenance = render_reference(self.reference_path, exemplar_payloads, EXEMPLAR_FRAME_1BASED)

    def _sample_id(self, source_id: str) -> str:
        ordinal = int(source_id.rsplit("_", 1)[1])
        return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"

    def _validate_existing(self, candidate: dict, destination: Path) -> None:
        validate_sample(destination, self.commit)
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        if metadata["source"]["sample_id"] != candidate["source_lifespan_id"]:
            raise ValueError("existing source identity drift")
        if metadata["optional"]["frozen_manifest_sha256"] != FROZEN_MANIFEST_SHA256:
            raise ValueError("existing frozen-manifest binding drift")

    def generate_one(self, candidate: dict) -> tuple[str, dict]:
        sample_id = self._sample_id(candidate["sample_id"]); destination = self.output_root / sample_id
        if destination.exists():
            self._validate_existing(candidate, destination); return "skipped", {"sample_id": sample_id, "status": "PASS"}
        mat_path = self.source_root / candidate["source_mat_path"]
        payload = loadmat(mat_path); start = candidate["start_frame_1based_inclusive"] - 1; end = candidate["end_frame_1based_inclusive"]
        vid = payload["vid"][:, :, :, start:end]; deep = payload["deep"].reshape(-1)[start:end].astype(int).tolist()
        if len(deep) != 81:
            raise ValueError("official deep slice is not 81 frames")
        state_sequence = [LABELS[value] for value in deep]
        transitions = [{"from": state_sequence[index - 1], "to": state_sequence[index], "frame_1based": index + 1} for index in range(1, 81) if deep[index] != deep[index - 1]]
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as name:
            temporary = Path(name); input_video = temporary / "input_video.mp4"; target_video = temporary / "target_video.mp4"; reference = temporary / "official_state_exemplars.png"
            render_pair(vid, deep, input_video, target_video); reference.write_bytes(self.reference_path.read_bytes())
            audit = decoded_pair_audit(input_video, target_video, vid, deep)
            input_media = video_metadata(input_video); target_media = video_metadata(target_video)
            if input_media != target_media or int(input_media["num_frames"]) != 81:
                raise ValueError("encoded media alignment mismatch")
            metadata = {
                "schema_version": "1.0", "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
                "source": {"dataset": SOURCE_DATASET, "split": candidate["source_split"], "sample_id": candidate["source_lifespan_id"], "uri": RAW_URI},
                "media": {"input": {"file": "input_video.mp4", **input_media}, "target": {"file": "target_video.mp4", **target_media}},
                "reference": {"directory": "reference", "assets": [{"path": REFERENCE_PATH, "mime_type": "image/png", "bytes": reference.stat().st_size, "sha256": sha256_file(reference), "properties": image_metadata(reference)}]},
                "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.commit},
                "optional": {
                    "raw_version_id": RAW_VERSION_ID, "raw_sha256": RAW_SHA256,
                    "frozen_manifest_sha256": FROZEN_MANIFEST_SHA256, "frozen_metadata_sha256": FROZEN_METADATA_SHA256,
                    "source_mat_path": candidate["source_mat_path"], "start_frame_1based_inclusive": start + 1, "end_frame_1based_inclusive": end,
                    "label_source": "official MAT deep[t]", "pseudo_label": False, "segmentation": False,
                    "deep_codes": deep, "deep_sha256": hashlib.sha256(bytes(deep)).hexdigest(), "state_sequence": state_sequence, "transitions": transitions,
                    "focal_plane_layout": "Input and Target preserve synchronized planes 0, 1, and 2; plane 1 is the large center view; planes 0 and 2 are auxiliary thumbnails", "resize_method": "nearest-neighbor; no AI super-resolution", "output_resolution": [1280, 720],
                    "reference_exemplar_provenance": self.reference_provenance, "reference_controls": ["fixed answer-free official multi-focal visual state exemplars", "each exemplar uses planes 0, 1, and 2 from one official lifespan/frame/deep[t]", "fixed answer-free Target Output General Template panel with placeholders only"],
                    "reference_output_template": {"form":"panel","sample_specific":False,"answer_free":True,"placeholders":["CURRENT STATE: [STATE]","STATE CONTINUES","STATE TRANSITION: [FROM] TO [TO]","STATE HISTORY: [TIMELINE]"],"layout":"large center focal plane at left; two auxiliary focal planes stacked beside it; CURRENT STATE and conditional STATE CONTINUES or STATE TRANSITION in the right panel; horizontal STATE HISTORY timeline bar spanning the bottom"},
                    "reference_contains_sample_answer": False, "decoded_overlay_audit": audit, "dataset_split": candidate["source_split"], "split_group": candidate["source_lifespan_id"],
                    "target_semantics": "joint three-focal-plane evidence is preserved while one official deep[t] state and deep[t-1]->deep[t] transitions are visualized",
                },
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            _, skipped = write_sample(TaskSample(sample_id, input_video, target_video, reference, PROMPT, metadata), self.output_root)
            if skipped:
                raise RuntimeError("unexpected race while publishing sample")
        return "processed", {"sample_id": sample_id, **audit}

    def run(self, num_samples: int | None = None, source_ids: list[str] | None = None) -> dict:
        if num_samples is not None and source_ids:
            raise ValueError("first-N and explicit selection are mutually exclusive")
        candidates = self.samples
        if num_samples is not None:
            if num_samples < 1: raise ValueError("num_samples must be positive")
            candidates = candidates[:num_samples]
        elif source_ids:
            if len(source_ids) != len(set(source_ids)): raise ValueError("duplicate explicit source IDs")
            lookup = {item["sample_id"]: item for item in candidates}; missing = sorted(set(source_ids) - set(lookup))
            if missing: raise ValueError(f"unknown source IDs: {missing}")
            candidates = [lookup[value] for value in source_ids]
        result = {"processed": 0, "skipped": 0, "failed": 0, "audits": {}}
        for candidate in candidates:
            status, audit = self.generate_one(candidate); result[status] += 1; result["audits"][audit["sample_id"]] = audit
        return result
