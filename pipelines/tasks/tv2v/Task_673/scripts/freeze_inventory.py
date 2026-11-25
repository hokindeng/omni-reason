"""Freeze the eligible DROID views from the retained Task 298 source audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK_ROOT.parents[2]
AUDIT_ROOT = REPO_ROOT / "pipelines/ready/Task_298_droid_language_conditioned_robot_task_completion_data-pipeline/annotations"
INVENTORY_SOURCE = AUDIT_ROOT / "full-candidate-inventory-v7.json"
SCREEN_SOURCE = AUDIT_ROOT / "full-32b-screened-v7.json"
EXPECTED_SHA256 = {
    INVENTORY_SOURCE.name: "ba3c8f0615eb8a0e128fafca00cfdf0abd19919a2d6a0fd21d71a0b282ceb087",
    SCREEN_SOURCE.name: "6366288a1e35f788b8a59db22523412303a64032f5e1e1eec47a62ab6c44a629",
}


def split_for(source_uuid: str) -> str:
    bucket = int(hashlib.sha256(source_uuid.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else ("val" if bucket == 8 else "test")


def main() -> None:
    for path in (INVENTORY_SOURCE, SCREEN_SOURCE):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != EXPECTED_SHA256[path.name]:
            raise ValueError(f"source audit digest changed: {path.name}")
    candidates = json.loads(INVENTORY_SOURCE.read_text(encoding="utf-8"))["records"]
    screened = json.loads(SCREEN_SOURCE.read_text(encoding="utf-8"))["records"]
    if len(candidates) != len(screened) or len(candidates) != 2297:
        raise ValueError("source audit record count changed")
    records = []
    for candidate, screen in zip(candidates, screened):
        if (candidate["source_uuid"], candidate["camera_role"]) != (
            screen["source_uuid"], screen["camera_role"]
        ):
            raise ValueError("source audit order changed")
        video = candidate["raw_objects"]["video"]
        if video["version_id"] != screen["video_version_id"]:
            raise ValueError("source audit video version changed")
        quality = screen["quality"]
        if (
            quality["person_or_body_part_visible"]
            or quality["robot_arm_visibility"] not in {"full", "most"}
            or quality["robot_arm_visible_action_fraction"] < 0.9
        ):
            raise ValueError("source screening acceptance changed")
        frames = screen["video_frame_count"]
        if frames < 360:
            continue
        records.append(
            {
                "ordinal": candidate["ordinal"],
                "source_uuid": candidate["source_uuid"],
                "camera_role": candidate["camera_role"],
                "lab": candidate["lab"],
                "split": split_for(candidate["source_uuid"]),
                "source_frame_count": frames,
                "video_key": candidate["video_key"],
                "video_version_id": video["version_id"],
                "video_bytes": video["bytes"],
                "video_etag": video["etag"],
            }
        )
    if len(records) != 549 or len({r["ordinal"] for r in records}) != 549:
        raise ValueError("six-second candidate count changed")
    result = {
        "schema_version": "task673-droid-source-inventory/1",
        "dataset": "DROID 1.0.1 720p subset",
        "raw_prefix": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_12_object_motion_future_frame_prediction/DROID_720p_subset/",
        "raw_manifest_version_id": "DOJu33EtVYHelp2oeK_pxQrMNNEmldJK",
        "source_audit_sha256": EXPECTED_SHA256,
        "source_fps": 60,
        "window_seconds": 6,
        "output_fps": 30,
        "record_count": len(records),
        "records": records,
    }
    output = TASK_ROOT / "source_inventory.json"
    output.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"froze {len(records)} candidates at {output}")


if __name__ == "__main__":
    main()
