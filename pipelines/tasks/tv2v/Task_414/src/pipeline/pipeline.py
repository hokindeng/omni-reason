from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from core import compute_sample_fingerprint, validate_metadata

from .config import DOI, FPS, FRAME_COUNT, HEIGHT, LICENSE, PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_PREFIX, RENDERER_DIGEST, RENDER_SPEC, TASK_ID, TASK_NAME, WIDTH
from .render import render_frame
from .source import SourceError, canonical_json, deterministic_sample_id, extract_selected, md5_file, member_receipts, selected_members, sha256_file


def _ratio(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def probe(ffprobe: str, path: Path) -> dict[str, Any]:
    raw = subprocess.check_output([
        ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames:format=duration,nb_streams",
        "-of", "json", str(path),
    ])
    payload = json.loads(raw)
    streams = payload.get("streams", [])
    if len(streams) != 1 or int(payload.get("format", {}).get("nb_streams", 0)) != 1:
        raise SourceError("MEDIA_CONTRACT_FAILURE", f"{path}: expected one video stream and no audio")
    stream = streams[0]
    if (stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p" or int(stream.get("width", 0)) != WIDTH or int(stream.get("height", 0)) != HEIGHT or int(stream.get("nb_read_frames", 0)) != FRAME_COUNT or abs(_ratio(stream.get("r_frame_rate", "0/1")) - FPS) > 1e-9):
        raise SourceError("MEDIA_CONTRACT_FAILURE", f"{path}: invalid 81-frame H.264 media contract")
    raw_bytes = path.read_bytes()
    if raw_bytes.find(b"moov") < 0 or raw_bytes.find(b"mdat") < 0 or raw_bytes.find(b"moov") > raw_bytes.find(b"mdat"):
        raise SourceError("MEDIA_CONTRACT_FAILURE", f"{path}: MP4 is not faststart")
    return {"file": path.name, "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": FRAME_COUNT}


def encode(ffmpeg: str, frames: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-framerate", str(FPS), "-start_number", "1", "-i", str(frames / "%06d.png"),
        "-frames:v", str(FRAME_COUNT),
        "-vf", f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ], check=True)


def same_media_contract(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Compare timing and geometry while allowing the two required filenames."""
    return {key: value for key, value in left.items() if key != "file"} == {
        key: value for key, value in right.items() if key != "file"
    }


def validate_candidate(candidate: dict[str, Any]) -> None:
    frames = candidate.get("frame_ids")
    if not isinstance(frames, list) or len(frames) != FRAME_COUNT or frames != list(range(frames[0], frames[0] + FRAME_COUNT)):
        raise SourceError("NONCONTIGUOUS_FRAME_IDS", "candidate must contain the same 81 contiguous official frame IDs")
    if candidate.get("sample_id") != deterministic_sample_id(candidate):
        raise ValueError("sample_id differs from deterministic archive/sequence/frame identity")
    if not isinstance(candidate.get("object_count"), int) or candidate["object_count"] < 1 or candidate["object_count"] > len(RENDER_SPEC["colors"]["objects_rgb"]):
        raise SourceError("MASK_OBJECT_COUNT_MISMATCH", "unsupported or invalid object count")


def _existing_sample(path: Path, commit: str, candidate: dict[str, Any], ffprobe: str) -> dict[str, Any]:
    required = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if {item.name for item in path.iterdir()} != required:
        raise FileExistsError(f"refusing to overwrite incomplete or extra-file sample: {path}")
    if (path / "prompt.txt").read_text(encoding="utf-8").rstrip("\n") != PROMPT:
        raise FileExistsError(f"refusing to overwrite prompt-drifted sample: {path}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=path.name, expected_commit=commit, require_1_2=True)
    if metadata["optional"]["frame_ids"] != candidate["frame_ids"] or metadata["optional"]["renderer_digest"] != RENDERER_DIGEST:
        raise FileExistsError(f"refusing to overwrite identity-drifted sample: {path}")
    probe(ffprobe, path / "input_video.mp4")
    probe(ffprobe, path / "target_video.mp4")
    return {"sample_id": path.name, "status": "skipped-valid-existing"}


class EposePipeline:
    def __init__(self, *, archive_dir: Path, output_dir: Path, work_dir: Path, source_inventory_uri: str, unrar: str, ffmpeg: str, ffprobe: str, commit: str, release: dict[str, Any]):
        self.archive_dir = archive_dir
        self.output_dir = output_dir
        self.work_dir = work_dir
        self.source_inventory_uri = source_inventory_uri
        self.unrar = unrar
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.commit = commit
        self.release = {item["name"]: item for item in release["files"]}
        if not self.source_inventory_uri.startswith("s3://"):
            raise ValueError("source-inventory-uri must use an authorized s3:// namespace")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        validate_candidate(candidate)
        sample_id = candidate["sample_id"]
        destination = self.output_dir / sample_id
        if destination.exists():
            return _existing_sample(destination, self.commit, candidate, self.ffprobe)
        release = self.release.get(candidate["archive"])
        if not release or int(release["id"]) != int(candidate["figshare_file_id"]):
            raise SourceError("SOURCE_HASH_MISMATCH", "selection file identity differs from frozen Figshare release")
        archive = self.archive_dir / candidate["archive"]
        if not archive.is_file() or archive.stat().st_size != int(release["size"]) or md5_file(archive) != release["md5"]:
            raise SourceError("SOURCE_HASH_MISMATCH", f"publisher archive mismatch: {archive}")
        archive_sha256 = sha256_file(archive)
        if candidate.get("archive_sha256") and archive_sha256 != candidate["archive_sha256"]:
            raise SourceError("SOURCE_HASH_MISMATCH", "archive SHA-256 differs from selection inventory")
        members = selected_members(candidate["sequence"], candidate["frame_ids"], candidate["object_count"])
        candidate_work = self.work_dir / sample_id
        if candidate_work.exists():
            raise FileExistsError(f"stale work directory requires inspection: {candidate_work}")
        extraction = candidate_work / "source"
        extract_selected(self.unrar, archive, members, extraction, candidate_work / "selection.txt")
        receipts = member_receipts(extraction, members)
        inventory_digest = hashlib.sha256(canonical_json(receipts)).hexdigest()
        sequence_dir = extraction / candidate["sequence"]
        input_frames = candidate_work / "input_frames"
        target_frames = candidate_work / "target_frames"
        input_frames.mkdir()
        target_frames.mkdir()
        frame_audits = []
        for output_index, frame in enumerate(candidate["frame_ids"], start=1):
            shutil.copyfile(sequence_dir / f"{frame:04d}_event_image.png", input_frames / f"{output_index:06d}.png")
            frame_audits.append(render_frame(sequence_dir, candidate["sequence"], frame, candidate["object_count"], target_frames / f"{output_index:06d}.png"))
        stable_classes = frame_audits[0]["class_indices"]
        if len(set(stable_classes)) != candidate["object_count"] or any(item["class_indices"] != stable_classes for item in frame_audits):
            raise SourceError("MAT_CLASS_IDENTITY_MISMATCH", "cls_index does not define one stable unique object identity per mask/MAT block across all 81 frames")
        for item in frame_audits:
            if len(set(item["keypoint_block_sha256"])) != candidate["object_count"] or len(set(item["pose_block_sha256"])) != candidate["object_count"]:
                raise SourceError("MAT_CLASS_IDENTITY_MISMATCH", f"frame {item['frame_id']}: MAT object blocks are not independently identifiable")
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-", dir=self.work_dir) as temp:
            stage = Path(temp) / sample_id
            stage.mkdir()
            encode(self.ffmpeg, input_frames, stage / "input_video.mp4")
            encode(self.ffmpeg, target_frames, stage / "target_video.mp4")
            input_media = probe(self.ffprobe, stage / "input_video.mp4")
            target_media = probe(self.ffprobe, stage / "target_video.mp4")
            if not same_media_contract(input_media, target_media):
                raise SourceError("MEDIA_CONTRACT_FAILURE", "Input and Target media timing/geometry differ")
            (stage / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            affected = [
                {
                    "sequence": candidate["sequence"],
                    "frame_id": item["frame_id"],
                    "object_index": comparison["object_index"],
                    "max_abs_error": comparison["max_abs_error"],
                    "duplicates_third_txt_row": comparison["duplicates_third_txt_row"],
                    "independent_mat_block": comparison["independent_mat_block"],
                    "truth_source": comparison["truth_source"],
                }
                for item in frame_audits
                for comparison in item["bbox_txt_comparison"]
                if not comparison["within_tolerance"]
            ]
            optional = {
                "release": {"doi": DOI, "figshare_file_id": int(release["id"]), "archive": archive.name, "archive_bytes": archive.stat().st_size, "archive_md5": release["md5"], "archive_sha256": archive_sha256},
                "sequence": candidate["sequence"],
                "frame_ids": candidate["frame_ids"],
                "frame_range": [candidate["frame_ids"][0], candidate["frame_ids"][-1]],
                "selected_member_count": len(receipts),
                "selected_member_inventory_sha256": inventory_digest,
                "event_frame_sha256": [item["event_sha256"] for item in frame_audits],
                "mat_sha256": [item["mat_sha256"] for item in frame_audits],
                "mask_sha256_by_frame_object": [item["mask_sha256_by_object"] for item in frame_audits],
                "keypoint_block_sha256_by_frame_object": [item["keypoint_block_sha256"] for item in frame_audits],
                "pose_block_sha256_by_frame_object": [item["pose_block_sha256"] for item in frame_audits],
                "pose_diagnostics_by_frame_object": [item["pose_diagnostics_by_object"] for item in frame_audits],
                "object_count": candidate["object_count"],
                "class_indices_by_frame": [item["class_indices"] for item in frame_audits],
                "object_identity_rule": "mask objN, MAT 5-column keypoint block N, MAT 4-column pose block N, and cls_index N are a single ordered publisher identity; cls_index is unique and constant for all 81 frames",
                "object_identity_color_policy": RENDER_SPEC["object_identity_color_policy"],
                "axis_color_policy": RENDER_SPEC["axis_color_policy"],
                "axis_origin": RENDER_SPEC["axis_origin"],
                "text_policy": RENDER_SPEC["text_policy"],
                "coordinate_system": RENDER_SPEC["coordinate_system"],
                "pose_validity_policy": RENDER_SPEC["pose_validity"],
                "box_truth_source": RENDER_SPEC["box_source"],
                "renderer_digest": RENDERER_DIGEST,
                "prompt": PROMPT,
                "selection_stratum": candidate["stratum"],
                "bbox_txt_mat_discrepancies": affected,
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {"dataset": "E-POSE", "split": candidate["split"], "sample_id": f"{candidate['sequence']}:{candidate['frame_ids'][0]:04d}-{candidate['frame_ids'][-1]:04d}", "uri": self.source_inventory_uri},
                "media": {"input": input_media, "target": target_media},
                "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.commit},
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            validate_metadata(metadata, sample_id=sample_id, expected_commit=self.commit, require_1_2=True)
            (stage / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if destination.exists():
                raise FileExistsError(destination)
            shutil.copytree(stage, destination)
        return {
            "sample_id": sample_id,
            "status": "generated",
            "stratum": candidate["stratum"],
            "source_member_inventory_sha256": inventory_digest,
            "bbox_discrepancy_count": len(affected),
            "bbox_discrepancies": affected,
            "input_sha256": sha256_file(destination / "input_video.mp4"),
            "target_sha256": sha256_file(destination / "target_video.mp4"),
            "metadata_sha256": sha256_file(destination / "metadata.json"),
        }
