"""Deterministic dual-source Task 48 V2V census and four-file generator."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .rules import EXECCHECK_RULES, EXERCISES, PRIMARY_ANY, REHAB_EXERCISE, SUBJECTS


TASK_ID = "Task_48"
TASK_NAME = "rehabilitation_action_assessment"
PIPELINE_NAME = "task48_rehabilitation_action_assessment"
PIPELINE_VERSION = "1.0.4"
SAMPLE_ID_PREFIX = f"{TASK_ID}_{TASK_NAME}_"
FPS = 30
REHAB_RAW_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_48_rehabilitation_action_assessment/rehab24-6/"
EXECCHECK_RAW_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_48_rehabilitation_action_assessment/execheck/execheck_release.zip"
ANOMALOUS_RECORDINGS = {"PM_045", "PM_103", "PM_117a"}
RGB_EXCLUSIONS = {"forward_lunge__p3__rep4", "shoulder_abduction__p3__rep5"}
GROUP_FIELDS = ("video_id", "person_id", "exercise_id", "cam17_orientation", "exercise_subtype")
EXECCHECK_FINAL_BOUNDARY_OVERRUNS = {
    ("p4", "arm_circle", "incorrect"): 283,
    ("p4", "forward_lunge", "correct"): 622,
    ("p4", "squat", "correct"): 669,
    ("p6", "high_knee_raise", "incorrect"): 522,
    ("p6", "hip_abduction", "correct"): 465,
    ("p6", "hip_abduction", "incorrect"): 488,
}


@dataclass(frozen=True)
class Candidate:
    dataset: str
    source_sample_id: str
    split: str
    input_path: Path
    target_path: Path
    input_bounds: tuple[int, int]
    target_bounds: tuple[int, int]
    prompt: str
    source_uri: str
    optional: dict[str, Any]


def _percentile(values: Iterable[float], q: float) -> float:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return float("nan")
    position = (len(clean) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return clean[low]
    weight = position - low
    return clean[low] * (1 - weight) + clean[high] * weight


def _vector(a: list[float], b: list[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(vector: Iterable[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _angle(a: list[float], b: list[float], c: list[float]) -> float:
    first, second = _vector(a, b), _vector(c, b)
    denominator = _norm(first) * _norm(second)
    if denominator < 1e-9:
        return float("nan")
    cosine = sum(x * y for x, y in zip(first, second)) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _summary(series: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "p05": round(_percentile(values, 0.05), 5),
            "median": round(_percentile(values, 0.50), 5),
            "p95": round(_percentile(values, 0.95), 5),
            "range": round(_percentile(values, 0.95) - _percentile(values, 0.05), 5),
        }
        for name, values in series.items()
    }


def _load_execheck_pose(path: Path) -> tuple[list[str], list[list[list[float]]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = []
    for frame in payload["frames"]:
        bodies = frame.get("bodies", [])
        frames.append(bodies[0]["joint_positions"] if bodies else [])
    return payload["joint_names"], frames


def _execheck_features(names: list[str], frames: list[list[list[float]]]) -> dict[str, dict[str, float]]:
    joint = {name: index for index, name in enumerate(names)}
    required = {
        "HEAD", "NECK", "PELVIS", "SPINE_CHEST", "SHOULDER_LEFT", "SHOULDER_RIGHT",
        "ELBOW_LEFT", "ELBOW_RIGHT", "WRIST_LEFT", "WRIST_RIGHT", "HIP_LEFT",
        "HIP_RIGHT", "KNEE_LEFT", "KNEE_RIGHT", "ANKLE_LEFT", "ANKLE_RIGHT", "FOOT_LEFT",
    }
    if not required.issubset(joint):
        raise ValueError(f"ExeCheck pose is missing joints: {sorted(required - set(joint))}")
    valid = [frame for frame in frames if frame]
    if len(valid) / max(len(frames), 1) < 0.95:
        raise ValueError("ExeCheck pose coverage is below 0.95")
    heights = []
    for frame in valid:
        ankles = [(frame[joint["ANKLE_LEFT"]][axis] + frame[joint["ANKLE_RIGHT"]][axis]) / 2 for axis in range(3)]
        heights.append(_norm(_vector(frame[joint["HEAD"]], ankles)))
    body_height = max(statistics.median(heights), 1e-6)
    keys = (
        "knee_lift", "torso_forward", "torso_lateral_abs", "hand_height",
        "elbow_straightness", "hand_height_asymmetry", "forearm_lateral",
        "elbow_height_gap", "elbow_bend_error", "step_width", "knee_width_ratio",
        "knee_flexion", "right_knee_angle", "left_ankle_lateral", "head_lateral_abs",
    )
    result = {key: [] for key in keys}
    for frame in frames:
        if not frame:
            for values in result.values():
                values.append(float("nan"))
            continue
        pelvis, chest = frame[joint["PELVIS"]], frame[joint["SPINE_CHEST"]]
        shoulder_l, shoulder_r = frame[joint["SHOULDER_LEFT"]], frame[joint["SHOULDER_RIGHT"]]
        elbow_l, elbow_r = frame[joint["ELBOW_LEFT"]], frame[joint["ELBOW_RIGHT"]]
        wrist_l, wrist_r = frame[joint["WRIST_LEFT"]], frame[joint["WRIST_RIGHT"]]
        hip_l, hip_r = frame[joint["HIP_LEFT"]], frame[joint["HIP_RIGHT"]]
        knee_l, knee_r = frame[joint["KNEE_LEFT"]], frame[joint["KNEE_RIGHT"]]
        ankle_l, ankle_r = frame[joint["ANKLE_LEFT"]], frame[joint["ANKLE_RIGHT"]]
        torso = _vector(chest, pelvis)
        knee_angle_l, knee_angle_r = _angle(hip_l, knee_l, ankle_l), _angle(hip_r, knee_r, ankle_r)
        elbow_angle_l, elbow_angle_r = _angle(shoulder_l, elbow_l, wrist_l), _angle(shoulder_r, elbow_r, wrist_r)
        hand_l, hand_r = (pelvis[1] - wrist_l[1]) / body_height, (pelvis[1] - wrist_r[1]) / body_height
        ankle_width = abs(ankle_l[0] - ankle_r[0])
        result["knee_lift"].append(max((pelvis[1] - knee_l[1]) / body_height, (pelvis[1] - knee_r[1]) / body_height))
        result["torso_forward"].append(math.degrees(math.atan2(abs(torso[2]), max(abs(torso[1]), 1e-8))))
        result["torso_lateral_abs"].append(abs(math.degrees(math.atan2(torso[0], max(abs(torso[1]), 1e-8)))))
        result["hand_height"].append(max(hand_l, hand_r))
        result["elbow_straightness"].append((elbow_angle_l + elbow_angle_r) / 2)
        result["hand_height_asymmetry"].append(abs(hand_l - hand_r))
        result["forearm_lateral"].append((abs(wrist_l[0] - elbow_l[0]) + abs(wrist_r[0] - elbow_r[0])) / (2 * body_height))
        result["elbow_height_gap"].append((abs(shoulder_l[1] - elbow_l[1]) + abs(shoulder_r[1] - elbow_r[1])) / (2 * body_height))
        result["elbow_bend_error"].append((abs(elbow_angle_l - 90) + abs(elbow_angle_r - 90)) / 2)
        result["step_width"].append(ankle_width / body_height)
        result["knee_width_ratio"].append(abs(knee_l[0] - knee_r[0]) / max(ankle_width, 1e-8))
        result["knee_flexion"].append(min(knee_angle_l, knee_angle_r))
        result["right_knee_angle"].append(knee_angle_r)
        result["left_ankle_lateral"].append(abs(ankle_l[0] - pelvis[0]) / body_height)
        neck, head = frame[joint["NECK"]], frame[joint["HEAD"]]
        result["head_lateral_abs"].append(abs(math.degrees(math.atan2(head[0] - neck[0], max(abs(head[1] - neck[1]), 1e-8)))))
    return _summary(result)


def _execheck_prompt(exercise: str, input_summary: dict[str, dict[str, float]],
                     target_summary: dict[str, dict[str, float]]) -> tuple[str, list[dict[str, Any]]]:
    rules, closing = EXECCHECK_RULES[exercise]
    evidence, selected = [], []
    for feature, statistic, direction, threshold, instruction in rules:
        raw = target_summary[feature][statistic] - input_summary[feature][statistic]
        observed = raw if direction == "target-input" else -raw
        passed = math.isfinite(observed) and observed >= threshold
        evidence.append({"feature": feature, "statistic": statistic, "direction": direction,
                         "threshold": threshold, "observed": round(observed, 5), "passes": passed})
        if passed:
            selected.append(instruction)
    primary = any(item["passes"] for item in evidence[:2]) if exercise in PRIMARY_ANY else evidence[0]["passes"]
    return (" ".join([*selected, closing]) if primary else ""), evidence


def _read_execheck_bounds(path: Path) -> dict[tuple[str, str, str], list[int]]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if not row or not row[0].lower().endswith(".mkv"):
                continue
            normalized = row[0].replace("\\", "/")
            filename = Path(normalized).stem
            subject = next((part for part in Path(normalized).parts if part in SUBJECTS), None)
            label = "incorrect" if filename.endswith("_incorrect") else "correct"
            exercise = filename[: -(len(label) + 1)]
            values = [int(float(value)) for value in row[1:] if value.strip()]
            if subject is None or exercise not in EXERCISES or len(values) != 6:
                raise ValueError(f"invalid RepSeg row: {row}")
            result[(subject, exercise, label)] = values
    if len(result) != 140:
        raise ValueError(f"expected 140 ExeCheck RepSeg rows, got {len(result)}")
    return result


def _decoded_video_frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1 or not streams[0].get("nb_read_frames"):
        raise ValueError(f"cannot determine decoded frame count for ExeCheck source: {path}")
    return int(streams[0]["nb_read_frames"])


def _normalize_execheck_bounds(
    subject: str,
    exercise: str,
    label: str,
    values: list[int],
    video_path: Path,
) -> tuple[list[int], dict[str, Any] | None]:
    """Clamp only the six audited publisher final-boundary one-frame overruns."""
    key = (subject, exercise, label)
    audited_count = EXECCHECK_FINAL_BOUNDARY_OVERRUNS.get(key)
    if audited_count is not None and values[-1] != audited_count + 1:
        raise ValueError(
            f"ExeCheck audited boundary drift for {key}: RepSeg final end={values[-1]}, "
            f"expected={audited_count + 1}"
        )

    decoded_count = _decoded_video_frame_count(video_path) if video_path.is_file() else audited_count
    if decoded_count is None:
        return values, None
    if audited_count is not None and decoded_count != audited_count:
        raise ValueError(
            f"ExeCheck audited decoded-frame drift for {key}: decoded={decoded_count}, "
            f"expected={audited_count}"
        )
    if values[-1] <= decoded_count:
        return values, None

    overrun = values[-1] - decoded_count
    if overrun != 1 or key not in EXECCHECK_FINAL_BOUNDARY_OVERRUNS:
        raise ValueError(
            f"ExeCheck RepSeg bounds exceed decoded video for {key}: "
            f"final_end={values[-1]}, decoded_frames={decoded_count}"
        )
    normalized = [*values[:-1], decoded_count]
    return normalized, {
        "reason": "publisher_final_boundary_one_frame_past_decoded_video",
        "publisher_final_end_exclusive": values[-1],
        "applied_final_end_exclusive": decoded_count,
        "decoded_frame_count": decoded_count,
        "clamped_end_by_frames": overrun,
    }


def execheck_candidates(root: Path) -> tuple[list[Candidate], list[dict[str, Any]]]:
    bounds = _read_execheck_bounds(root / "processing_scripts" / "RepSeg.csv")
    candidates, exclusions = [], []
    for exercise in EXERCISES:
        for subject in SUBJECTS:
            input_video = root / "raw_data" / subject / f"{exercise}_incorrect.mkv"
            target_video = root / "raw_data" / subject / f"{exercise}_correct.mkv"
            input_names, input_frames = _load_execheck_pose(input_video.with_name(f"{exercise}_incorrect_sdk.json"))
            target_names, target_frames = _load_execheck_pose(target_video.with_name(f"{exercise}_correct_sdk.json"))
            if input_names != target_names:
                raise ValueError(f"pose joint mismatch for {subject}/{exercise}")
            input_raw_bounds = bounds[(subject, exercise, "incorrect")]
            target_raw_bounds = bounds[(subject, exercise, "correct")]
            input_bounds, input_adjustment = _normalize_execheck_bounds(
                subject, exercise, "incorrect", input_raw_bounds, input_video
            )
            target_bounds, target_adjustment = _normalize_execheck_bounds(
                subject, exercise, "correct", target_raw_bounds, target_video
            )
            for rep in range(5):
                candidate_id = f"{exercise}__{subject}__rep{rep + 1}"
                ib = tuple(input_bounds[rep:rep + 2])
                tb = tuple(target_bounds[rep:rep + 2])
                if min(ib[1] - ib[0], tb[1] - tb[0]) < 30:
                    exclusions.append({"candidate_id": candidate_id, "reason": "CLIP_TOO_SHORT"})
                    continue
                try:
                    input_summary = _execheck_features(input_names, input_frames[ib[0]:ib[1]])
                    target_summary = _execheck_features(target_names, target_frames[tb[0]:tb[1]])
                except ValueError as error:
                    exclusions.append({"candidate_id": candidate_id, "reason": "POSE_PARSE_OR_COVERAGE_FAILURE", "detail": str(error)})
                    continue
                prompt, evidence = _execheck_prompt(exercise, input_summary, target_summary)
                if not prompt:
                    exclusions.append({"candidate_id": candidate_id, "reason": "WEAK_CORRECTION_SIGNAL"})
                    continue
                if candidate_id in RGB_EXCLUSIONS:
                    exclusions.append({"candidate_id": candidate_id, "reason": "RGB_NEAR_DUPLICATE"})
                    continue
                split = "train" if subject in {"p0", "p1", "p2", "p3", "p4"} else ("validation" if subject == "p5" else "test")
                optional = {"source_role": "incorrect_to_correct_same_context", "subject": subject,
                            "exercise": exercise, "repetition": rep + 1,
                            "input_member": str(input_video.relative_to(root)),
                            "target_member": str(target_video.relative_to(root)),
                            "input_bounds_half_open": list(ib), "target_bounds_half_open": list(tb),
                            "pair_derivation": "same-index repetition joined from publisher RepSeg bounds",
                            "pose_rule_version": "task48-execheck-prompt-rules/0.4.1",
                            "pose_rule_evidence": evidence,
                            "context_group_id": f"execheck::{subject}::{exercise}"}
                boundary_adjustments = {}
                if rep == 4 and input_adjustment is not None:
                    boundary_adjustments["input"] = {
                        **input_adjustment,
                        "source_member": str(input_video.relative_to(root)),
                        "publisher_bounds_half_open": input_raw_bounds[rep:rep + 2],
                        "applied_bounds_half_open": list(ib),
                    }
                if rep == 4 and target_adjustment is not None:
                    boundary_adjustments["target"] = {
                        **target_adjustment,
                        "source_member": str(target_video.relative_to(root)),
                        "publisher_bounds_half_open": target_raw_bounds[rep:rep + 2],
                        "applied_bounds_half_open": list(tb),
                    }
                if boundary_adjustments:
                    optional["source_boundary_adjustments"] = boundary_adjustments
                candidates.append(Candidate(
                    dataset="ExeCheck", source_sample_id=candidate_id, split=split,
                    input_path=input_video, target_path=target_video, input_bounds=ib, target_bounds=tb,
                    prompt=prompt, source_uri=EXECCHECK_RAW_URI, optional=optional,
                ))
    if len(candidates) != 278:
        raise ValueError(f"expected 278 eligible ExeCheck candidates, got {len(candidates)}")
    return candidates, exclusions


REHAB_JOINT = {"hips": 0, "neck": 3, "head_end": 5, "left_arm": 7, "left_forearm": 8,
               "left_hand": 9, "right_arm": 12, "right_forearm": 13, "right_hand": 14,
               "left_upleg": 16, "left_leg": 17, "left_foot": 18, "left_toe_end": 20,
               "right_upleg": 21, "right_leg": 22, "right_foot": 23, "right_toe_end": 25}


def _np_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    first, second = a - b, c - b
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    cosine = np.sum(first * second, axis=1) / np.maximum(denominator, 1e-9)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _np_vertical(vector: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(vector[:, 1] / np.maximum(np.linalg.norm(vector, axis=1), 1e-9), -1.0, 1.0)))


def _extreme(values: np.ndarray, mode: str) -> float:
    return float(np.percentile(values, 5 if mode == "min" else 95))


def _rehab_features(clip: np.ndarray) -> dict[str, float]:
    xyz = np.asarray(clip[:, :, :3], dtype=np.float64)
    feet = (xyz[:, REHAB_JOINT["left_toe_end"]] + xyz[:, REHAB_JOINT["right_toe_end"]]) / 2
    height = float(np.median(np.linalg.norm(xyz[:, REHAB_JOINT["head_end"]] - feet, axis=1)))
    if not np.isfinite(height) or height < 0.5:
        raise ValueError(f"implausible REHAB body scale: {height}")
    normalized = xyz / height
    output = {"body_scale_m": height}
    trunk = normalized[:, REHAB_JOINT["neck"]] - normalized[:, REHAB_JOINT["hips"]]
    output["trunk_lean_max_deg"] = _extreme(_np_vertical(trunk), "max")
    output["hip_vertical_range"] = _extreme(normalized[:, REHAB_JOINT["hips"], 1], "max") - _extreme(normalized[:, REHAB_JOINT["hips"], 1], "min")
    bottom = normalized[:, REHAB_JOINT["hips"], 1] <= np.percentile(
        normalized[:, REHAB_JOINT["hips"], 1], 25
    )
    heel_lift = np.mean(
        np.stack(
            [
                normalized[:, REHAB_JOINT[f"{side}_foot"], 1]
                - normalized[:, REHAB_JOINT[f"{side}_toe_end"], 1]
                for side in ("left", "right")
            ],
            axis=1,
        ),
        axis=1,
    )
    output["mean_heel_lift_at_depth"] = float(np.percentile(heel_lift[bottom], 95))
    for side in ("left", "right"):
        arm, forearm, hand = (normalized[:, REHAB_JOINT[f"{side}_{part}"]] for part in ("arm", "forearm", "hand"))
        elbow, relative = _np_angle(arm, forearm, hand), hand - arm
        output[f"{side}_elbow_min_deg"] = _extreme(elbow, "min")
        output[f"{side}_hand_peak_y"] = _extreme(relative[:, 1], "max")
        output[f"{side}_hand_horizontal_max"] = _extreme(np.linalg.norm(relative[:, [0, 2]], axis=1), "max")
        upleg, leg, foot = (normalized[:, REHAB_JOINT[f"{side}_{part}"]] for part in ("upleg", "leg", "foot"))
        output[f"{side}_knee_min_deg"] = _extreme(_np_angle(upleg, leg, foot), "min")
        output[f"{side}_foot_horizontal_max"] = _extreme(np.linalg.norm((foot - normalized[:, REHAB_JOINT["hips"]])[:, [0, 2]], axis=1), "max")
    foot_difference = normalized[:, REHAB_JOINT["left_foot"]] - normalized[:, REHAB_JOINT["right_foot"]]
    output["feet_separation_horizontal_max"] = _extreme(np.linalg.norm(foot_difference[:, [0, 2]], axis=1), "max")
    output["mean_knee_min_deg"] = _extreme(np.mean(np.stack([
        _np_angle(normalized[:, REHAB_JOINT["left_upleg"]], normalized[:, REHAB_JOINT["left_leg"]], normalized[:, REHAB_JOINT["left_foot"]]),
        _np_angle(normalized[:, REHAB_JOINT["right_upleg"]], normalized[:, REHAB_JOINT["right_leg"]], normalized[:, REHAB_JOINT["right_foot"]]),
    ], axis=1), axis=1), "min")
    output["knee_asymmetry_at_depth_deg"] = abs(output["left_knee_min_deg"] - output["right_knee_min_deg"])
    return output


def _rehab_statements(row: dict[str, Any], input_: dict[str, float], target: dict[str, float]) -> list[dict[str, Any]]:
    statements = []
    def add(feature: str, threshold: float, positive: str, negative: str, phase: str) -> None:
        difference = target[feature] - input_[feature]
        if abs(difference) >= threshold:
            statements.append({"feature": feature, "delta": round(difference, 4), "phase": phase,
                               "instruction": positive if difference > 0 else negative,
                               "strength": round(abs(difference) / threshold, 3)})
    exercise = int(row["exercise_id"])
    if exercise == 1:
        add("right_hand_peak_y", .055, "raise the right hand higher", "stop the right hand lower", "at the top of the arm-abduction movement")
        add("right_hand_horizontal_max", .055, "move the right hand farther outward from the shoulder", "keep the right hand closer to the shoulder", "during the outward-raising phase")
        add("right_elbow_min_deg", 10, "keep the right elbow straighter", "bend the right elbow more", "through the raised portion")
    elif exercise == 2:
        for side in ("left", "right"):
            add(f"{side}_hand_peak_y", .05, f"raise the {side} hand higher", f"keep the {side} hand lower", "at the V position")
            add(f"{side}_elbow_min_deg", 10, f"keep the {side} elbow straighter", f"bend the {side} elbow more", "during the V-to-W transition")
    elif exercise == 3:
        for side in ("left", "right"):
            add(f"{side}_elbow_min_deg", 9, f"keep the {side} elbow straighter", f"bend the {side} elbow more", "at the deepest table push-up position")
        add("trunk_lean_max_deg", 7, "allow the torso to incline farther from vertical", "keep the torso more upright", "through the lowering phase")
    elif exercise == 4:
        side = "left" if "left" in str(row["exercise_subtype"]).lower() else "right"
        add(f"{side}_foot_horizontal_max", .06, f"move the {side} foot farther away from the hips", f"keep the {side} foot closer to the hips", "at the widest leg-abduction position")
        add(f"{side}_knee_min_deg", 10, f"keep the {side} knee straighter", f"bend the {side} knee more", "while the leg is abducted")
        add("trunk_lean_max_deg", 6, "allow more torso lean", "reduce torso lean and stay more upright", "during the leg lift")
    elif exercise == 5:
        side = "left" if "left" in str(row["exercise_subtype"]).lower() else "right"
        add("feet_separation_horizontal_max", .07, "use a longer front-to-back stance", "use a shorter front-to-back stance", "at the deepest lunge position")
        add(f"{side}_knee_min_deg", 9, f"keep the front {side} knee straighter", f"bend the front {side} knee more deeply", "at the deepest lunge position")
        add("hip_vertical_range", .045, "move the hips through a larger vertical range", "use a shallower hip descent", "during the lowering and rising phases")
        add("trunk_lean_max_deg", 7, "allow more torso lean", "keep the torso more upright", "throughout the lunge")
    elif exercise == 6:
        add("mean_knee_min_deg", 9, "keep both knees straighter and use a shallower squat", "bend both knees more deeply", "at the bottom of the squat")
        add("hip_vertical_range", .045, "move the hips through a larger vertical range", "use a shallower hip descent", "during the squat")
        add("trunk_lean_max_deg", 7, "allow more torso lean", "reduce torso lean and stay more upright", "throughout the squat")
        add("knee_asymmetry_at_depth_deg", 9, "allow more left-right knee asymmetry", "make the left and right knee bend more symmetrical", "at the bottom of the squat")
        baseline_statement_count = len(statements)
        heel_delta = target["mean_heel_lift_at_depth"] - input_["mean_heel_lift_at_depth"]
        if heel_delta <= -.012:
            statements = [
                {
                    "feature": "mean_heel_lift_at_depth",
                    "delta": round(heel_delta, 4),
                    "phase": "during the descent and at the bottom of the squat",
                    "instruction": "keep both heels planted on the floor instead of lifting them as in the input",
                    "strength": round(abs(heel_delta) / .012, 3),
                }
            ]
        if baseline_statement_count == 0:
            return []
    statements.sort(key=lambda item: item["strength"], reverse=True)
    return statements[:2]


def _rehab_rows(path: Path) -> list[dict[str, Any]]:
    integers = {"repetition_number", "exercise_id", "person_id", "first_frame", "last_frame",
                "mocap_erroneous", "extra_person_in_cam17", "correctness"}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [{key: int(value) if key in integers else value for key, value in row.items()}
                for row in csv.DictReader(handle, delimiter=";")]


def rehab_candidates(segmentation: Path, video_root: Path, pose_root: Path) -> tuple[list[Candidate], list[dict[str, Any]]]:
    rows = [row for row in _rehab_rows(segmentation) if row["video_id"] not in ANOMALOUS_RECORDINGS
            and row["mocap_erroneous"] == 0 and row["extra_person_in_cam17"] == 0
            and row["first_frame"] >= 0 and row["last_frame"] >= row["first_frame"]]
    correct = defaultdict(list)
    for row in rows:
        if row["correctness"] == 1:
            correct[tuple(row[field] for field in GROUP_FIELDS)].append(row)
    selected, seen = [], set()
    for row in rows:
        identity = (row["video_id"], row["repetition_number"], row["first_frame"], row["last_frame"])
        if row["correctness"] != 0 or identity in seen:
            continue
        seen.add(identity)
        targets = correct.get(tuple(row[field] for field in GROUP_FIELDS), [])
        if not targets or not (1 <= row["person_id"] <= 9):
            continue
        frames = row["last_frame"] - row["first_frame"] + 1
        target = min(targets, key=lambda item: (abs(frames - (item["last_frame"] - item["first_frame"] + 1)), item["repetition_number"], item["first_frame"]))
        selected.append((row, target))
    selected.sort(key=lambda pair: (pair[0]["person_id"], pair[0]["exercise_id"], pair[0]["video_id"].encode(), pair[0]["first_frame"], pair[0]["repetition_number"], pair[1]["repetition_number"]))
    if len(selected) != 263:
        raise ValueError(f"expected 263 clean REHAB candidates, got {len(selected)}")
    candidates, exclusions = [], []
    for row, target in selected:
        exercise = row["exercise_id"]
        pose = pose_root / f"Ex{exercise}" / f"{row['video_id']}-30fps.npy"
        video = video_root / f"Ex{exercise}" / f"{row['video_id']}-Camera17-30fps.mp4"
        recording = np.load(pose, mmap_mode="r")
        if max(row["last_frame"], target["last_frame"]) >= len(recording):
            raise ValueError(f"REHAB bounds exceed pose length: {pose}")
        input_features = _rehab_features(recording[row["first_frame"]:row["last_frame"] + 1])
        target_features = _rehab_features(recording[target["first_frame"]:target["last_frame"] + 1])
        statements = _rehab_statements(row, input_features, target_features)
        source_id = f"{row['video_id']}__rep{row['repetition_number']}"
        if not statements:
            exclusions.append({"candidate_id": source_id, "reason": "WEAK_CORRECTION_SIGNAL"})
            continue
        clauses = "; ".join(f"{item['phase']}, {item['instruction']}" for item in statements)
        prompt = (f"Correct the {REHAB_EXERCISE[exercise]} movement in the input video. Specifically, {clauses}. "
                  "Complete the movement smoothly and return under control. Preserve the same person, camera viewpoint, clothing, lighting, background, and overall video style.")
        split = "train" if row["person_id"] <= 7 else ("validation" if row["person_id"] == 8 else "test")
        candidates.append(Candidate(
            dataset="REHAB24-6", source_sample_id=source_id, split=split,
            input_path=video, target_path=video,
            input_bounds=(row["first_frame"], row["last_frame"] + 1),
            target_bounds=(target["first_frame"], target["last_frame"] + 1),
            prompt=prompt, source_uri=REHAB_RAW_URI,
            optional={"source_role": "incorrect_to_retrieved_correct_same_recording", "person_id": row["person_id"],
                      "exercise_id": exercise, "orientation": row["cam17_orientation"], "subtype": row["exercise_subtype"],
                      "input_repetition": row["repetition_number"], "target_repetition": target["repetition_number"],
                      "video_member": str(video.relative_to(video_root)), "pose_member": str(pose.relative_to(pose_root)),
                      "input_bounds_half_open": [row["first_frame"], row["last_frame"] + 1],
                      "target_bounds_half_open": [target["first_frame"], target["last_frame"] + 1],
                      "pair_derivation": "same-recording nearest-duration correct repetition",
                      "pose_rule_version": "task48-rehab-prompt-rules/1.1.0", "pose_rule_evidence": statements,
                      "context_group_id": f"rehab24::{row['video_id']}::{exercise}::{row['cam17_orientation']}::{row['exercise_subtype']}"},
        ))
    return candidates, exclusions


def census(segmentation: Path, video_root: Path, pose_root: Path, execheck_root: Path) -> tuple[list[Candidate], dict[str, Any]]:
    rehab, rehab_excluded = rehab_candidates(segmentation, video_root, pose_root)
    execheck, execheck_excluded = execheck_candidates(execheck_root)
    candidates = [*rehab, *execheck]
    report = {
        "schema": "task48-generation-census/1", "eligible": len(candidates),
        "by_dataset": dict(Counter(item.dataset for item in candidates)),
        "by_split": dict(Counter(item.split for item in candidates)),
        "exclusions": {
            "REHAB24-6": dict(Counter(item["reason"] for item in rehab_excluded)),
            "ExeCheck": dict(Counter(item["reason"] for item in execheck_excluded)),
        },
        "candidate_order_sha256": hashlib.sha256("\n".join(f"{item.dataset}:{item.source_sample_id}" for item in candidates).encode()).hexdigest(),
        "execheck_source_boundary_adjustment_candidates": [
            item.source_sample_id for item in execheck if "source_boundary_adjustments" in item.optional
        ],
    }
    return candidates, report


def _run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
    return result.stdout


def render_clip(source: Path, bounds: tuple[int, int], destination: Path) -> None:
    start, end = bounds
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
          "-map", "0:v:0", "-vf", f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,fps={FPS},scale=640:360:force_original_aspect_ratio=decrease:out_range=tv,pad=640:360:(ow-iw)/2:(oh-ih)/2:black,setsar=1,format=yuv420p",
          "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_range", "tv",
          "-movflags", "+faststart", str(destination)])


def probe_clip(path: Path, expected_frames: int) -> dict[str, Any]:
    streams = json.loads(_run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                               "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
                               "-of", "json", str(path)]))["streams"]
    videos = [item for item in streams if item.get("codec_type") == "video"]
    if len(videos) != 1 or any(item.get("codec_type") == "audio" for item in streams):
        raise ValueError(f"media stream invariant failure for {path}: {streams}")
    payload = videos[0]
    if payload.get("codec_name") != "h264" or payload.get("pix_fmt") != "yuv420p":
        raise ValueError(f"media codec invariant failure for {path}: {payload}")
    numerator, denominator = (int(value) for value in payload["r_frame_rate"].split("/"))
    result = {"width": int(payload["width"]), "height": int(payload["height"]),
              "fps": numerator / denominator, "num_frames": int(payload["nb_read_frames"])}
    if result != {"width": 640, "height": 360, "fps": 30.0, "num_frames": expected_frames}:
        raise ValueError(f"media invariant failure for {path}: {result}, expected_frames={expected_frames}")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sample(candidate: Candidate, sample_id: str, output_root: Path, commit: str) -> dict[str, Any]:
    from core import compute_sample_fingerprint, validate_metadata
    destination = output_root / sample_id
    destination.mkdir(parents=True, exist_ok=False)
    input_path, target_path = destination / "input_video.mp4", destination / "target_video.mp4"
    render_clip(candidate.input_path, candidate.input_bounds, input_path)
    render_clip(candidate.target_path, candidate.target_bounds, target_path)
    input_media = probe_clip(input_path, candidate.input_bounds[1] - candidate.input_bounds[0])
    target_media = probe_clip(target_path, candidate.target_bounds[1] - candidate.target_bounds[0])
    optional = dict(candidate.optional)
    optional["media_sha256"] = {"input_video.mp4": _sha256(input_path), "target_video.mp4": _sha256(target_path)}
    metadata = {
        "schema_version": "1.2", "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": candidate.dataset, "split": candidate.split,
                   "sample_id": candidate.source_sample_id, "uri": candidate.source_uri},
        "media": {"input": {"file": "input_video.mp4", **input_media},
                  "target": {"file": "target_video.mp4", **target_media}},
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional, "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    (destination / "prompt.txt").write_text(candidate.prompt.strip() + "\n", encoding="utf-8")
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if {path.name for path in destination.iterdir()} != {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
        raise ValueError(f"four-file invariant failure: {destination}")
    return {"sample_id": sample_id, "dataset": candidate.dataset, "split": candidate.split,
            "source_sample_id": candidate.source_sample_id,
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"]}


def audit_existing_sample(candidate: Candidate, sample_id: str, output_root: Path, commit: str) -> dict[str, Any]:
    from core import validate_metadata
    destination = output_root / sample_id
    expected_files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if not destination.is_dir() or {path.name for path in destination.iterdir()} != expected_files:
        raise ValueError(f"incomplete or non-canonical resume sample: {destination}")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    if metadata["source"]["dataset"] != candidate.dataset or metadata["source"]["sample_id"] != candidate.source_sample_id:
        raise ValueError(f"resume source identity mismatch: {destination}")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != candidate.prompt.strip() + "\n":
        raise ValueError(f"resume prompt mismatch: {destination}")
    for role in ("input", "target"):
        filename = f"{role}_video.mp4"
        if _sha256(destination / filename) != metadata["optional"]["media_sha256"][filename]:
            raise ValueError(f"resume media hash mismatch: {destination / filename}")
        probe_clip(destination / filename, metadata["media"][role]["num_frames"])
    return {"sample_id": sample_id, "dataset": candidate.dataset, "split": candidate.split,
            "source_sample_id": candidate.source_sample_id,
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"]}


def generate(candidates: list[Candidate], output_root: Path, commit: str,
             indexes: list[int]) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    generated = []
    for index in indexes:
        if index < 0 or index >= len(candidates):
            raise ValueError(f"sample index out of range: {index}")
        sample_id = f"{SAMPLE_ID_PREFIX}{index:09d}"
        if (output_root / sample_id).exists():
            generated.append(audit_existing_sample(candidates[index], sample_id, output_root, commit))
        else:
            generated.append(write_sample(candidates[index], sample_id, output_root, commit))
    manifest = {"schema": "task48-generation-run-manifest/1", "task_id": TASK_ID,
                "pipeline_commit": commit, "pipeline_version": PIPELINE_VERSION,
                "eligible_total": len(candidates), "generated_count": len(generated),
                "sample_index_policy": (
                    f"{SAMPLE_ID_PREFIX}<zero-based 9-digit position in deterministic combined census>"
                ),
                "samples": generated}
    manifest_path = output_root.parent / f"{output_root.name}_generation_run_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise FileExistsError(f"run manifest collision does not match validated resume: {manifest_path}")
        return {**manifest, "manifest_path": str(manifest_path), "resume_verified": True}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "resume_verified": False}
