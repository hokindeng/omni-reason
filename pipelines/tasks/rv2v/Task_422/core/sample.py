"""Build and byte-verify canonical Task 422 RV2V samples."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata, validate_sample_directory
from src.pipeline.config import (
    DATASET,
    DATASET_REVISION,
    DATASET_SUBSET,
    NATIVE_FPS,
    PIPELINE_VERSION,
    REFERENCE_PATH,
    SOURCE_LICENSE,
    TASK_ID,
    TASK_NAME,
    prompt_for,
)
from src.pipeline.inventory import canonical_sha256


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe(path: Path, file_name: str) -> dict[str, Any]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries",
                "stream=codec_name,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_read_frames",
                "-of", "json", str(path),
            ],
            text=True,
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    row = streams[0]
    numerator, denominator = row["r_frame_rate"].split("/", 1)
    return {
        "file": file_name,
        "width": int(row["width"]),
        "height": int(row["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(row["nb_read_frames"]),
        "codec": row["codec_name"],
        "codec_tag": row.get("codec_tag_string"),
        "pixel_format": row["pix_fmt"],
    }


def extract(source: Path, destination: Path, start: float, frames: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
            "-i", str(source), "-ss", f"{start:.9f}", "-frames:v", str(frames),
            "-an", "-sn", "-dn", "-vf", f"setpts=N/({NATIVE_FPS}*TB)",
            "-r", str(NATIVE_FPS), "-fps_mode", "cfr", "-c:v", "libx264",
            "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-tag:v",
            "avc1", "-movflags", "+faststart", "-map_metadata", "-1", "-y",
            str(destination),
        ],
        check=True,
    )


def _sample_id(candidate: dict[str, Any]) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{int(candidate['candidate_index']) + 1:09d}"


def _raw_identity(inventory: dict[str, Any], relative_path: str) -> dict[str, Any]:
    rows = [row for row in inventory["raw_objects"] if row["relative_path"] == relative_path]
    if len(rows) != 1:
        raise ValueError(f"cannot bind one Raw object for {relative_path}")
    row = rows[0]
    return {
        "relative_path": relative_path,
        "s3_uri": row["s3_uri"],
        "version_id": row["version_id"],
        "sha256": row["sha256"],
        "bytes": row["bytes"],
    }


def _expected_source(candidate: dict[str, Any], inventory: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": f"{DATASET}@{DATASET_REVISION}",
        "split": "publisher-all",
        "sample_id": (
            f"{DATASET_SUBSET}/episode_{int(candidate['episode_index']):06d}:"
            f"{candidate['direction']}"
        ),
        "uri": _raw_identity(inventory, candidate["input"]["relative_path"])["s3_uri"],
    }


def _encoded_sha(sample: Path) -> dict[str, str]:
    return {
        "input_video.mp4": sha256_file(sample / "input_video.mp4"),
        "target_video.mp4": sha256_file(sample / "target_video.mp4"),
        REFERENCE_PATH: sha256_file(sample / REFERENCE_PATH),
    }


def verify_existing_sample(
    *, candidate: dict[str, Any], inventory: dict[str, Any], output_root: Path,
    producing_commit: str,
) -> Path:
    sample_id = _sample_id(candidate)
    sample = output_root / sample_id
    validate_sample_directory(sample, expected_commit=producing_commit)
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    if metadata["source"] != _expected_source(candidate, inventory):
        raise ValueError(f"existing sample source identity drift: {sample_id}")
    expected_prompt = prompt_for(candidate["input_view"], candidate["target_view"]) + "\n"
    if (sample / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
        raise ValueError(f"existing sample prompt drift: {sample_id}")
    optional = metadata.get("optional", {})
    expected_raw = {
        role: _raw_identity(inventory, candidate[role]["relative_path"])
        for role in ("reference", "input", "target")
    }
    if optional.get("raw_sources") != expected_raw:
        raise ValueError(f"existing sample Raw identity drift: {sample_id}")
    if optional.get("encoded_media_sha256") != _encoded_sha(sample):
        raise ValueError(f"existing sample encoded payload drift: {sample_id}")
    return sample


def build_sample(
    *, candidate: dict[str, Any], inventory: dict[str, Any], source_root: Path,
    output_root: Path, producing_commit: str,
) -> Path:
    sample_id = _sample_id(candidate)
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / sample_id
    if final.exists():
        raise FileExistsError(f"refusing to overwrite sample state: {sample_id}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root))
    published = False
    try:
        paths = {
            "input": temporary / "input_video.mp4",
            "target": temporary / "target_video.mp4",
            "reference": temporary / REFERENCE_PATH,
        }
        for role, destination in paths.items():
            entry = candidate[role]
            extract(
                source_root / entry["relative_path"], destination,
                float(entry["from_timestamp"]), int(candidate["length"]),
            )
        media = {
            "input": probe(paths["input"], "input_video.mp4"),
            "target": probe(paths["target"], "target_video.mp4"),
            "reference": probe(paths["reference"], REFERENCE_PATH),
        }
        temporal = (int(candidate["length"]), float(NATIVE_FPS))
        spatial = (int(candidate["width"]), int(candidate["height"]))
        for role, row in media.items():
            if (row["num_frames"], row["fps"]) != temporal:
                raise ValueError(f"{role} temporal contract drift")
            if (row["width"], row["height"]) != spatial:
                raise ValueError(f"{role} spatial contract drift")
            if row["codec"] != "h264" or row["codec_tag"] != "avc1" or row["pixel_format"] != "yuv420p":
                raise ValueError(f"{role} browser MP4 contract failed")

        prompt = prompt_for(candidate["input_view"], candidate["target_view"])
        (temporary / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        raw_sources = {
            role: _raw_identity(inventory, candidate[role]["relative_path"])
            for role in ("reference", "input", "target")
        }
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}
        source = _expected_source(candidate, inventory)
        optional = {
            "dataset_revision": DATASET_REVISION,
            "dataset_subset": DATASET_SUBSET,
            "source_license": SOURCE_LICENSE,
            "episode_index": int(candidate["episode_index"]),
            "garment_stratum": candidate["garment_stratum"],
            "direction": candidate["direction"],
            "input_view": candidate["input_view"],
            "target_view": candidate["target_view"],
            "native_fps": NATIVE_FPS,
            "temporal_sampling": "complete-episode/no-frame-resampling",
            "target_generation": "publisher-synchronized/no-model-inference",
            "source_inventory_sha256": inventory["inventory_sha256"],
            "task421_inventory_sha256": inventory["task421_inventory_sha256"],
            "raw_sources": raw_sources,
            "source_intervals": {
                role: {
                    "from_timestamp": candidate[role]["from_timestamp"],
                    "to_timestamp": candidate[role]["to_timestamp"],
                }
                for role in ("reference", "input", "target")
            },
            "reference_semantics": {
                REFERENCE_PATH: {
                    "role": "synchronized_top_view_complete_episode",
                    "same_episode_and_timeline_as_input_and_target": True,
                    "model_visible": True,
                }
            },
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": task,
            "source": source,
            "media": {
                role: {
                    key: media[role][key]
                    for key in ("file", "width", "height", "fps", "num_frames")
                }
                for role in ("input", "target")
            },
            "reference": {
                "directory": "reference",
                "assets": [{
                    "path": REFERENCE_PATH,
                    "mime_type": "video/mp4",
                    "bytes": paths["reference"].stat().st_size,
                    "sha256": sha256_file(paths["reference"]),
                    "properties": {
                        key: media["reference"][key]
                        for key in ("width", "height", "fps", "num_frames")
                    },
                }],
            },
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": producing_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        optional["encoded_media_sha256"] = _encoded_sha(temporary)
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit=producing_commit)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(temporary, final)
        published = True
        validate_sample_directory(final, expected_commit=producing_commit)
        return final
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        if published and final.exists():
            shutil.rmtree(final)
        raise
