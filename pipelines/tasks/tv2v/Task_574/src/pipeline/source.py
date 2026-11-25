"""Exact archive binding, native pairing, conservative split and pixel semantics."""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

import cv2
import numpy as np

from .storage import sha256
from .world_motion import check_pose

TASK_ID = "Task_574"
TASK_NAME = "vkitti2_monocular_world_motion_magnitude_heatmap"
PREFIX = TASK_ID + "_" + TASK_NAME
SPLITS = {
    "Scene01": "train",
    "Scene02": "validation",
    "Scene06": "test",
    "Scene18": "train",
    "Scene20": "train",
}
SCENE_FRAMES = {
    "Scene01": 447,
    "Scene02": 233,
    "Scene06": 270,
    "Scene18": 339,
    "Scene20": 837,
}
VARIANTS = [
    "15-deg-left",
    "15-deg-right",
    "30-deg-left",
    "30-deg-right",
    "clone",
    "fog",
    "morning",
    "overcast",
    "rain",
    "sunset",
]
TEMPLATE = json.loads(
    (Path(__file__).resolve().parents[2] / "heatmap_template.json").read_text()
)
QUALITY_PATH = Path(__file__).resolve().parents[2] / "source_quality.json"
QUALITY = json.loads(QUALITY_PATH.read_text())
CONFIG = {
    "input_frames": 81,
    "target_frames": 80,
    "stride": 81,
    "playback_fps": 10,
    "width": 1242,
    "native_height": 375,
    "encoded_height": 376,
    "target_codec": "libvpx-vp9-lossless-gbrp-profile1",
    "input_codec": "libx264-crf18-yuv420p",
    "heatmap_template": TEMPLATE,
    "source_quality_sha256": sha256(QUALITY_PATH),
    "source_quality_policy": QUALITY["policy"],
    "splits": SPLITS,
}


def require_ec2():
    vendor = Path("/sys/devices/virtual/dmi/id/sys_vendor")
    if not vendor.is_file() or "Amazon EC2" not in vendor.read_text():
        raise RuntimeError(
            "Real Raw access is allowed only on EC2, never on the Owner workstation"
        )


def candidates(groups):
    records = []
    for group in sorted(groups):
        scene, variation = group.split("/")
        ids = groups[group]
        if ids != list(range(SCENE_FRAMES[scene])):
            raise ValueError("native source census differs: " + group)
        for start in range(0, len(ids) - CONFIG["input_frames"] + 1, CONFIG["stride"]):
            records.append(
                {
                    "sample_id": PREFIX + f"_{len(records) + 1:09d}",
                    "scene": scene,
                    "variation": variation,
                    "split": SPLITS[scene],
                    "start": start,
                    "input_last": start + 80,
                    "target_last": start + 79,
                    "source_sample_id": f"{group}/Camera_0/{start:05d}-{start + 80:05d}",
                    "leakage_group": "vkitti-2.0.3:" + scene,
                }
            )
    return records


def curate_candidates(records, quality, source_inventory_sha256):
    if (
        quality["schema"] != "task574-source-eligibility/1"
        or quality["source_candidates"] != len(records)
        or quality["policy"]["cold_tolerance_m"] != 0.01
        or quality["policy"]["minimum_cold_fraction_exclusive"] != 0.995
        or quality["policy"]["minimum_static_pixels"] != 10000
        or quality["policy"]["minimum_valid_pixels"] != 10000
        or quality["policy"]["invalid_policy"] != "accepted-demo-v1"
        or quality["policy"]["failure_action"]
        != "exclude_complete_81_frame_candidate_without_repair"
    ):
        raise ValueError("source eligibility schema/policy differs")
    if quality["source_inventory_sha256"] != source_inventory_sha256:
        raise ValueError("source eligibility inventory differs")
    audited = {r["candidate"]["sample_id"]: r for r in quality["records"]}
    if len(audited) != len(quality["records"]) or set(audited) != {
        r["sample_id"] for r in records
    }:
        raise ValueError("source eligibility census differs")
    eligible = []
    for row in records:
        audit = audited[row["sample_id"]]
        if audit["candidate"] != row or audit["status"] not in {"PASS", "FAIL"}:
            raise ValueError("source eligibility identity/status differs")
        if not re.fullmatch(r"[0-9a-f]{64}", audit["geometry_sha256"]):
            raise ValueError("source eligibility lacks exact geometry binding")
        if audit["status"] == "PASS":
            if (
                audit["tested_transitions"] != 80
                or audit["minimum_static_cold_fraction"] <= 0.995
                or min(audit["minimum_static_pixels"], audit["minimum_valid_pixels"])
                < 10000
                or audit["first_failure"] is not None
            ):
                raise ValueError("source eligibility PASS lacks measured support")
            eligible.append(row)
        elif not audit["first_failure"]:
            raise ValueError("source exclusion lacks a measured failure")
    if (
        len(eligible) != quality["eligible_candidates"]
        or len(records) - len(eligible) != quality["excluded_candidates"]
    ):
        raise ValueError("source eligibility counts differ")
    if quality["split_counts"] != {
        split: sum(r["split"] == split for r in eligible)
        for split in sorted(set(SPLITS.values()))
    }:
        raise ValueError("source eligibility split counts differ")
    return eligible


def select_validation(records):
    """One eligible middle window per variant, with exactly two per base scene.

    Prefer the original scene cycle; deterministic backtracking handles empty
    qualified groups while retaining complete weather and scene coverage.
    """
    scenes = sorted(SPLITS)
    pools = {
        (s, v): [r for r in records if r["scene"] == s and r["variation"] == v]
        for s in scenes
        for v in VARIANTS
    }
    remaining = {s: 2 for s in scenes}

    def choose(index, selected):
        if index == len(VARIANTS):
            return selected if not any(remaining.values()) else None
        rest = VARIANTS[index:]
        if any(remaining[s] > sum(bool(pools[(s, v)]) for v in rest) for s in scenes):
            return None
        variant = VARIANTS[index]
        preferred = scenes[index % len(scenes)]
        for scene in [preferred] + [s for s in scenes if s != preferred]:
            pool = pools[(scene, variant)]
            if not remaining[scene] or not pool:
                continue
            remaining[scene] -= 1
            result = choose(index + 1, selected + [pool[len(pool) // 2]])
            remaining[scene] += 1
            if result is not None:
                return result
        return None

    chosen = choose(0, [])
    if chosen is None:
        raise ValueError(
            "eligible source cannot support ten variants and two windows per scene"
        )
    return sorted(chosen, key=lambda r: r["sample_id"])


def select_records(records, selection, limit):
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ValueError("num-samples must be positive")
    if selection == "validation":
        if limit is not None:
            raise ValueError(
                "validation selection is the complete frozen ten-sample cohort"
            )
        return select_validation(records)
    if selection != "all":
        raise ValueError("unknown selection")
    return records if limit is None else records[:limit]


def evaluation_mask(classes):
    if classes.dtype != np.uint8:
        raise ValueError("native classSeg must be RGB uint8")
    return ~(np.all(classes == [90, 200, 255], axis=2) | np.all(classes == 0, axis=2))


def pad_bottom(frame):
    if frame.shape != (375, 1242, 3):
        raise ValueError("unexpected source geometry")
    return np.pad(frame, ((0, 1), (0, 0), (0, 0)), mode="edge")


class NativeSource:
    def __init__(self, raw_dir, source_inventory):
        require_ec2()
        cv2.setNumThreads(1)
        self.raw_dir = Path(raw_dir)
        self.sources = source_inventory
        self.archives = {}
        self.index = {}
        for item in source_inventory["artifacts"]:
            path = self.raw_dir / item["name"]
            if (
                path.is_symlink()
                or path.stat().st_size != item["bytes"]
                or sha256(path) != item["sha256"]
            ):
                raise ValueError("source identity differs: " + item["name"])
            tar = tarfile.open(path)  # noqa: SIM115 -- NativeSource.close owns archive lifetime.
            self.archives[item["role"]] = tar
            for member in tar.getmembers():
                if (
                    member.issym()
                    or member.islnk()
                    or member.name.startswith("/")
                    or ".." in Path(member.name).parts
                ):
                    raise ValueError("unsafe archive member")
                if member.isfile():
                    match = re.search(
                        r"(Scene\d+/[^/]+)/(?:frames/)?(.*)$", member.name
                    )
                    if not match:
                        raise ValueError("unexpected member: " + member.name)
                    key = (item["role"], match[1], match[2])
                    if key in self.index:
                        raise ValueError("duplicate normalized member")
                    self.index[key] = member
        self.groups = {}
        expected_groups = {s + "/" + v for s in SPLITS for v in VARIANTS}
        observed_groups = {group for role, group, path in self.index if role == "rgb"}
        if observed_groups != expected_groups:
            raise ValueError("source groups differ from frozen census")
        for group in sorted(expected_groups):
            paired = {}
            for role, modality, stem, ext in [
                ("rgb", "rgb", "rgb", "jpg"),
                ("flow", "forwardSceneFlow", "sceneFlow", "png"),
                ("classes", "classSegmentation", "classgt", "png"),
                ("depth", "depth", "depth", "png"),
            ]:
                for camera in (0, 1):
                    prefix = f"{modality}/Camera_{camera}/{stem}_"
                    names = [
                        path
                        for r, g, path in self.index
                        if r == role and g == group and path.startswith(prefix)
                    ]
                    ids = sorted(int(x[len(prefix) :].split(".")[0]) for x in names)
                    expected = list(
                        range(SCENE_FRAMES[group.split("/")[0]] - (role == "flow"))
                    )
                    if ids != expected or any(not x.endswith("." + ext) for x in names):
                        raise ValueError(
                            "incomplete or invalid camera/time pairing: " + group
                        )
                    paired[(role, camera)] = ids
            self.groups[group] = paired[("rgb", 0)]
        self.candidate_records = candidates(self.groups)
        if len(self.candidate_records) != 240:
            raise ValueError("expected 240 non-overlapping candidates")
        self.records = curate_candidates(
            self.candidate_records,
            QUALITY,
            sha256(Path(__file__).resolve().parents[2] / "source_inventory.json"),
        )

    def image(self, role, group, camera, frame):
        modality, stem, extension = {
            "rgb": ("rgb", "rgb", "jpg"),
            "flow": ("forwardSceneFlow", "sceneFlow", "png"),
            "classes": ("classSegmentation", "classgt", "png"),
            "depth": ("depth", "depth", "png"),
        }[role]
        member = self.index[
            (role, group, f"{modality}/Camera_{camera}/{stem}_{frame:05d}.{extension}")
        ]
        data = self.archives[role].extractfile(member).read()
        value = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        dtype = np.uint16 if role in ("flow", "depth") else np.uint8
        shape = (375, 1242) if role == "depth" else (375, 1242, 3)
        if value is None or value.shape != shape or value.dtype != dtype:
            raise ValueError("bad decoded source image: " + member.name)
        return value if role == "depth" else value[:, :, ::-1].copy()

    def calibration(self, group, start, stop):
        def rows(name):
            m = self.index[("calibration", group, name)]
            lines = (
                self.archives["calibration"].extractfile(m).read().decode().splitlines()
            )
            keys = lines[0].split()
            return [dict(zip(keys, line.split())) for line in lines[1:]]

        poses = {}
        for row in rows("extrinsic.txt"):
            f = int(row["frame"])
            if row["cameraID"] != "0" or not start <= f <= stop:
                continue
            if f in poses:
                raise ValueError("duplicate camera pose")
            e = np.eye(4)
            for i in range(1, 4):
                for j in range(1, 4):
                    e[i - 1, j - 1] = float(row[f"r{i},{j}"])
                e[i - 1, 3] = float(row[f"t{i}"])
            poses[f] = check_pose(e)
        intrinsics = {}
        for row in rows("intrinsic.txt"):
            f = int(row["frame"])
            if row["cameraID"] != "0" or not start <= f <= stop:
                continue
            if f in intrinsics:
                raise ValueError("duplicate camera intrinsic")
            k = [float(row[x]) for x in ["K[0,0]", "K[1,1]", "K[0,2]", "K[1,2]"]]
            if not np.isfinite(k).all() or min(k[:2]) <= 0:
                raise ValueError("invalid intrinsic")
            intrinsics[f] = k
        if sorted(poses) != list(range(start, stop + 1)) or sorted(
            intrinsics
        ) != sorted(poses):
            raise ValueError("missing camera geometry")
        return intrinsics, poses

    def close(self):
        for archive in self.archives.values():
            archive.close()
