#!/usr/bin/env python3
"""Package completed Task264 candidates into canonical four-file Metadata 1.2 samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
SELECTION_PATH = TASK_ROOT / "config" / "validation_selection.json"
TASK_ID = "Task_264"
TASK_NAME = "robot_masked_action_visualization"
PROMPT = (
    "Highlight the complete visible physical robot in green, including the robot "
    "arm body, gripper, joints, and physically attached cables. Preserve the "
    "original scene, camera view, timing, and every non-robot pixel. Do not "
    "highlight furniture, printed robot images, reflections, shadows, screens, "
    "rails, pillows, drawers, or unrelated objects. Do not infer or complete "
    "robot geometry that is invisible or outside the frame."
)

sys.path.insert(0, str(TASK_ROOT))
from core.base import (  # noqa: E402
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_json(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(result.stdout)


def probe(path: Path) -> dict[str, Any]:
    result = run_json(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,width,height,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ]
    )["streams"][0]
    numerator, denominator = result["avg_frame_rate"].split("/", 1)
    return {
        "width": int(result["width"]),
        "height": int(result["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(result["nb_read_frames"]),
    }


def source_head(selection_object: dict[str, Any]) -> dict[str, Any]:
    key = selection_object["Key"]
    head = run_json(
        [
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            "__OMNI_TV2V_BUCKET__",
            "--key",
            key,
            "--region",
            "us-east-2",
            "--output",
            "json",
        ]
    )
    observed_etag = str(head["ETag"]).strip('"')
    expected_etag = str(selection_object["ETag"]).strip('"')
    if int(head["ContentLength"]) != int(selection_object["Size"]):
        raise RuntimeError(f"source size drift: {key}")
    if observed_etag != expected_etag:
        raise RuntimeError(f"source ETag drift: {key}")
    version_id = head.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise RuntimeError(f"source object is not version-bound: {key}")
    return {
        "bucket": "__OMNI_TV2V_BUCKET__",
        "key": key,
        "version_id": version_id,
        "etag": observed_etag,
        "bytes": int(head["ContentLength"]),
        "last_modified": head["LastModified"],
    }


def canonical_metadata(
    *,
    episode: dict[str, Any],
    sample_id: str,
    input_media: dict[str, Any],
    target_media: dict[str, Any],
    source_objects: dict[str, dict[str, Any]],
    producing_commit: str,
    robotseg_mask_sha256: str,
    source_split: str = "validation-unseen-lab",
) -> dict[str, Any]:
    if len(robotseg_mask_sha256) != 64:
        raise RuntimeError("RobotSeg annotation SHA-256 must be a full digest")
    source_video = source_objects["video"]
    version = urllib.parse.quote(source_video["version_id"], safe="")
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {
            "id": "Task_264",
            "name": "robot_masked_action_visualization",
            "modality": "v2v",
        },
        "source": {
            "dataset": "DROID 1.0.1",
            "split": source_split,
            "sample_id": episode["episode_id"],
            "uri": (
                f"s3://{source_video['bucket']}/{source_video['key']}"
                f"?versionId={version}"
            ),
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_media},
            "target": {"file": "target_video.mp4", **target_media},
        },
        "pipeline": {
            "name": "robot_masked_action_visualization",
            "version": "method-f.1.2",
            "commit": producing_commit,
        },
        "optional": {
            "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
            "robotseg_mask_sha256": robotseg_mask_sha256,
            "selection_index": int(episode["selection_index"]),
            "selection_short": (
                f"{int(episode['selection_index']):03d}_{episode['lab']}-"
                f"{episode['episode_id'].split('+')[1]}-{episode['camera_serial']}"
            ),
            "episode_id": episode["episode_id"],
            "lab": episode["lab"],
            "camera_serial": episode["camera_serial"],
            "camera_role": episode["camera_role"],
            "keep_ranges": episode["keep_ranges"],
            "source_object_version_ids": {
                role: source_objects[role]["version_id"]
                for role in ("metadata", "trajectory", "video")
            },
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=producing_commit,
        require_1_2=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    args = parser.parse_args()

    producing_commit = resolve_clean_commit(args.repository_root)
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    episodes = selection["episodes"]
    indices = list(dict.fromkeys(args.indices))
    if len(indices) != len(args.indices) or not 6 <= len(indices) <= 8:
        raise RuntimeError("formal Gate B requires 6-8 unique sample indices")
    if args.output_root.exists():
        raise RuntimeError(f"no-overwrite output collision: {args.output_root}")
    args.output_root.mkdir(parents=True)

    source_inventory: list[dict[str, Any]] = []
    payload_inventory: list[dict[str, Any]] = []
    sample_summaries: list[dict[str, Any]] = []

    for index in indices:
        if not 0 <= index < len(episodes):
            raise RuntimeError(f"selection index is out of range: {index}")
        episode = episodes[index]
        short = (
            f"{index:03d}_{episode['lab']}-"
            f"{episode['episode_id'].split('+')[1]}-{episode['camera_serial']}"
        )
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        checkpoint_path = args.run_root / "checkpoints" / f"{short}.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("state") != "task264_validation_candidate_ready":
            raise RuntimeError(f"candidate is not complete: {short}")
        if checkpoint.get("producing_commit") != producing_commit:
            raise RuntimeError(f"candidate commit drift: {short}")
        if checkpoint.get("proxy_tier") != "proxy_pass" or checkpoint.get("flags"):
            raise RuntimeError(f"candidate machine proxy did not pass: {short}")
        annotation = checkpoint.get("robotseg_annotation")
        if not isinstance(annotation, dict) or len(
            str(annotation.get("mask_sha256", ""))
        ) != 64:
            raise RuntimeError(f"candidate RobotSeg annotation is unbound: {short}")

        quality = args.run_root / "quality" / short
        input_source = quality / "original-video.mp4"
        target_source = quality / "review-method-f-green.mp4"
        input_media = probe(input_source)
        target_media = probe(target_source)
        if input_media != target_media:
            raise RuntimeError(f"Input/Target media mismatch: {short}")
        if (
            input_media["width"],
            input_media["height"],
            input_media["fps"],
            input_media["num_frames"],
        ) != (1280, 720, 15.0, int(episode["frames"])):
            raise RuntimeError(f"unexpected media contract: {short}: {input_media}")

        heads = {
            role: source_head(episode["source_objects"][role])
            for role in ("metadata", "trajectory", "video")
        }
        for role in ("metadata", "trajectory", "video"):
            source_inventory.append(
                {
                    "sample_id": sample_id,
                    "selection_short": short,
                    "role": role,
                    **heads[role],
                }
            )
        annotation_artifact = annotation["artifact"] if "artifact" in annotation else {
            "s3_uri": annotation["s3_uri"],
            "version_id": annotation["version_id"],
            "sha256": annotation["mask_sha256"],
        }
        parsed_annotation = urllib.parse.urlparse(annotation_artifact["s3_uri"])
        source_inventory.append(
            {
                "sample_id": sample_id,
                "selection_short": short,
                "role": "robotseg_annotation",
                "bucket": parsed_annotation.netloc,
                "key": parsed_annotation.path.strip("/"),
                "version_id": annotation_artifact["version_id"],
                "etag": annotation_artifact.get("etag"),
                "bytes": annotation_artifact.get("bytes"),
                "sha256": annotation_artifact["sha256"],
            }
        )

        sample_dir = args.output_root / "samples" / sample_id
        sample_dir.mkdir(parents=True)
        shutil.copy2(input_source, sample_dir / "input_video.mp4")
        shutil.copy2(target_source, sample_dir / "target_video.mp4")
        (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = canonical_metadata(
            episode=episode,
            sample_id=sample_id,
            input_media=input_media,
            target_media=target_media,
            source_objects=heads,
            producing_commit=producing_commit,
            robotseg_mask_sha256=annotation["mask_sha256"],
        )
        (sample_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        for name in (
            "input_video.mp4",
            "prompt.txt",
            "target_video.mp4",
            "metadata.json",
        ):
            path = sample_dir / name
            payload_inventory.append(
                {
                    "path": path.relative_to(args.output_root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
        sample_summaries.append(
            {
                "sample_id": sample_id,
                "selection_short": short,
                "selection_index": index,
                "lab": episode["lab"],
                "frames": input_media["num_frames"],
                "proxy_tier": checkpoint["proxy_tier"],
                "flags": checkpoint["flags"],
            }
        )

    source_record = {
        "schema_version": "task264-source-inventory/1",
        "dataset": "DROID 1.0.1",
        "selection_sha256": sha256(SELECTION_PATH),
        "objects": sorted(
            source_inventory,
            key=lambda item: (item["sample_id"], item["role"]),
        ),
    }
    payload_record = {
        "schema_version": "task264-payload-inventory/1",
        "sample_count": len(indices),
        "payload_object_count": len(payload_inventory),
        "payload_bytes": sum(item["bytes"] for item in payload_inventory),
        "objects": sorted(payload_inventory, key=lambda item: item["path"]),
    }
    report = {
        "schema_version": "task264-validation-packaging/1",
        "status": "PASS",
        "producing_commit": producing_commit,
        "indices": indices,
        "samples": sample_summaries,
        "four_file_contract": True,
        "metadata_1_2": True,
        "external_writes": False,
    }
    for name, value in (
        ("source-inventory.json", source_record),
        ("payload-inventory.json", payload_record),
        ("packaging-report.json", report),
    ):
        (args.output_root / name).write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
