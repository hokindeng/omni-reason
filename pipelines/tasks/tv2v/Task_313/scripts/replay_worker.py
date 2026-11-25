#!/usr/bin/env python3
"""Run pinned ManiSkill contact replay and emit deterministic Task 313 bundles.

Execute this file from the matching source commit's Python environment. `scan` performs action
replay, requires all three roles to remain visible, and prints the stable first two
distinct-episode windows. `scan-full` records one deterministic state-rich candidate or
exclusion for every source episode with create-only resume. `run-window` renders one selected
window and writes one repeat. The caller must invoke `run-window` in three independent
processes and require identical `record.json` before forming a replay bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import h5py
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
from mani_skill.trajectory import utils as trajectory_utils

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src import config
from src.source import (
    discover_transition_windows,
    minimum_repeat_frame_mapping,
    select_full_window,
    topology_coverage_score,
    transition_labels_for_span,
)
from src.topology import (
    contact_active,
    engagement_from_object_contact,
    measure_replay_state_difference,
)

OBJECT_ATTRIBUTES = {
    "pull_cube_tool": {"tool": "l_shape_tool", "cube": "cube"},
    "poke_cube": {"peg": "peg", "cube": "cube"},
    "peg_insertion_side": {"peg": "peg", "socket": "box"},
    "plug_charger": {"charger": "charger", "receptacle": "receptacle"},
}


class ReplayRejected(RuntimeError):
    """One source episode is ineligible because action replay failed a frozen contract."""


class RenderVisibilityRejected(RuntimeError):
    """One candidate window cannot show every required role in every source frame."""


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def bool0(value: Any) -> bool:
    return bool(as_numpy(value).reshape(-1)[0])


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def environment_kwargs(metadata: dict, spec: config.EnvironmentSpec) -> dict:
    kwargs = dict(metadata["env_info"]["env_kwargs"])
    kwargs["num_envs"] = 1
    kwargs["obs_mode"] = "none"
    kwargs["render_mode"] = "rgb_array"
    kwargs["control_mode"] = spec.control_mode
    kwargs["sim_backend"] = spec.runtime_backend
    kwargs["reward_mode"] = "none"
    return kwargs


def make_environment(metadata: dict, spec: config.EnvironmentSpec):
    env = gym.make(spec.env_id, **environment_kwargs(metadata, spec))
    return env, env.unwrapped


def reset_episode(env, episode: dict) -> None:
    reset_kwargs = dict(episode.get("reset_kwargs") or {})
    seed = int(reset_kwargs.pop("seed", episode["episode_seed"]))
    reset_kwargs.pop("options", None)
    env.reset(
        seed=seed,
        options=episode.get("reset_kwargs", {}).get("options", {}),
        **reset_kwargs,
    )


def state_leaves(value: Mapping[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    result = {}
    for key in sorted(value):
        path = f"{prefix}/{key}" if prefix else key
        child = value[key]
        if isinstance(child, Mapping):
            result.update(state_leaves(child, path))
        else:
            array = as_numpy(child)
            if array.ndim and array.shape[0] == 1:
                array = array[0]
            if path.startswith("actors/") and array.shape == (13,):
                result[f"{path}/position"] = array[:3]
                result[f"{path}/quaternion"] = array[3:7]
                result[f"{path}/linear_velocity"] = array[7:10]
                result[f"{path}/angular_velocity"] = array[10:13]
            elif (
                path.startswith("articulations/")
                and array.ndim == 1
                and (len(array) - 13) % 2 == 0
            ):
                dof = (len(array) - 13) // 2
                result[f"{path}/root_position"] = array[:3]
                result[f"{path}/root_quaternion"] = array[3:7]
                result[f"{path}/root_linear_velocity"] = array[7:10]
                result[f"{path}/root_angular_velocity"] = array[10:13]
                result[f"{path}/qpos"] = array[13 : 13 + dof]
                result[f"{path}/qvel"] = array[13 + dof :]
            else:
                result[path] = array
    return result


def maximum_state_difference_by_component(
    error_maps: list[dict[str, float]],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in error_maps:
        for key, value in item.items():
            component = key.rsplit("/", 1)[-1]
            result[component] = max(result.get(component, 0.0), float(value))
    return dict(sorted(result.items()))


def task_objects(base, spec: config.EnvironmentSpec) -> dict[str, Any]:
    return {
        role: getattr(base, attribute)
        for role, attribute in OBJECT_ATTRIBUTES[spec.slug].items()
    }


def pair_force(base, left: str, right: str, objects: Mapping[str, Any]) -> float:
    def forces(link, actor) -> float:
        return float(
            np.linalg.norm(
                as_numpy(base.scene.get_pairwise_contact_forces(link, actor))
            )
        )

    if left == "gripper":
        actor = objects[right]
        return forces(base.agent.finger1_link, actor) + forces(
            base.agent.finger2_link, actor
        )
    return forces(objects[left], objects[right])


def signal_after_action(
    base, spec: config.EnvironmentSpec, info: Mapping[str, Any]
) -> dict[str, bool]:
    objects = task_objects(base, spec)
    force_map = {pair: pair_force(base, *pair, objects) for pair in spec.contact_pairs}
    contacts = {
        f"contact/{left}-{right}": contact_active(force)
        for (left, right), force in force_map.items()
    }
    grasp_actor = objects[spec.grasp_pair[1]]
    grasped = bool0(base.agent.is_grasping(grasp_actor))
    object_pair_key = f"contact/{spec.engaged_pair[0]}-{spec.engaged_pair[1]}"
    success = bool0(info.get("success", base.evaluate()["success"]))
    return {
        **contacts,
        "grasped": grasped,
        "engaged": engagement_from_object_contact(contacts[object_pair_key]),
        "success": success,
    }


def role_ids(base, spec: config.EnvironmentSpec) -> dict[str, set[int]]:
    objects = task_objects(base, spec)

    def ids(item) -> set[int]:
        # Some historical ManiSkill agents expose optional finger-pad links as
        # attributes whose value is None.  They have no render bodies, so they
        # must not invalidate the rendered IDs of the two physical fingers.
        if item is None:
            return set()
        bodies = getattr(item, "_bodies", ())
        return {
            int(body.entity.per_scene_id)
            for body in bodies
            if getattr(body, "entity", None) is not None
        }

    gripper_links = [base.agent.finger1_link, base.agent.finger2_link]
    for attribute in ("finger1pad_link", "finger2pad_link"):
        if hasattr(base.agent, attribute):
            gripper_links.append(getattr(base.agent, attribute))
    result = {"gripper": set().union(*(ids(link) for link in gripper_links))}
    result.update({role: ids(actor) for role, actor in objects.items()})
    if set(result) != set(spec.roles):
        raise RuntimeError("render role inventory differs from frozen roles")
    return result


def render_state(
    base, spec: config.EnvironmentSpec, state: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    base.set_state_dict(state)
    base.scene.update_render()
    camera = base._human_render_cameras["render_camera"]
    camera.capture()
    try:
        observation = camera.get_obs(
            rgb=True, depth=False, position=False, segmentation=True
        )
        rgb_batch = as_numpy(observation["rgb"])
        segmentation_batch = as_numpy(observation["segmentation"])
    except TypeError:
        # ManiSkill before the shader-config camera API returns raw textures.
        # Color is float RGB in [0, 1], and the actor ID is channel 3 of the
        # PositionSegmentation texture.
        observation = camera.get_obs()
        rgb_batch = as_numpy(observation["Color"])[..., :3]
        segmentation_batch = as_numpy(observation["PositionSegmentation"])[..., [3]]
        if np.issubdtype(rgb_batch.dtype, np.floating):
            rgb_batch = np.rint(np.clip(rgb_batch, 0.0, 1.0) * 255.0)
    if rgb_batch.ndim == 4:
        rgb_batch = rgb_batch[0]
    if segmentation_batch.ndim == 4:
        segmentation_batch = segmentation_batch[0]
    rgb = rgb_batch.astype(np.uint8, copy=False)
    segmentation = segmentation_batch[..., 0]
    masks = np.stack(
        [
            np.isin(segmentation, sorted(role_ids(base, spec)[role]))
            for role in spec.roles
        ]
    )
    if rgb.shape[:2] != masks.shape[1:]:
        raise RuntimeError("rendered RGB and role-mask shapes differ")
    if not all(np.any(mask) for mask in masks):
        raise RenderVisibilityRejected("rendered role mask is empty")
    return rgb, masks


def closest_contact_pixel(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Deterministic visible-surface marker for a physically active pair."""
    left_edge = np.argwhere(left)
    right_edge = np.argwhere(right)
    if not len(left_edge) or not len(right_edge):
        raise RuntimeError("cannot place contact marker for invisible role")
    best = None
    # Exact on 512x512 masks but bounded by retaining boundary-like pixels only.
    for y, x in left_edge[:: max(1, len(left_edge) // 512)]:
        distances = np.sum((right_edge - (y, x)) ** 2, axis=1)
        index = int(np.argmin(distances))
        candidate = (
            int(distances[index]),
            int(y),
            int(x),
            int(right_edge[index, 0]),
            int(right_edge[index, 1]),
        )
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    _, ly, lx, ry, rx = best
    return ((lx + rx) / 2.0, (ly + ry) / 2.0)


def replay_episode(
    contact_env,
    contact_base,
    group,
    episode,
    spec,
    *,
    stop_step: int | None = None,
) -> tuple[list[dict[str, bool]], list[dict[str, float]]]:
    reset_episode(contact_env, episode)
    states = trajectory_utils.dict_to_list_of_dicts(group["env_states"])
    actions = np.asarray(group["actions"])
    successes = np.asarray(group["success"], dtype=bool)
    if stop_step is not None:
        actions = actions[:stop_step]
        successes = successes[:stop_step]
    signals, maximum_errors = [], []
    for index, action in enumerate(actions):
        contact_base.set_state_dict(states[index])
        _, _, _, _, info = contact_env.step(action)
        signal = signal_after_action(contact_base, spec, info)
        if signal["success"] != bool(successes[index]):
            raise ReplayRejected(f"success signal drift at step {index}")
        try:
            errors = measure_replay_state_difference(
                state_leaves(contact_base.get_state_dict()),
                state_leaves(states[index + 1]),
            )
        except ValueError as error:
            raise ReplayRejected(f"structural replay state invalid at step {index}: {error}") from error
        signals.append(signal)
        maximum_errors.append(errors)
    return signals, maximum_errors


def source_paths(raw_root: Path, spec: config.EnvironmentSpec) -> tuple[Path, Path]:
    base = raw_root / "demos" / spec.env_id
    return base / spec.h5_name, base / spec.json_name


def load_metadata(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_runtime_commit(runtime_root: Path, spec: config.EnvironmentSpec) -> None:
    head = subprocess.run(
        ["git", "-C", str(runtime_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != spec.source_commit:
        raise RuntimeError(f"ManiSkill runtime commit differs: {head}")
    if subprocess.run(
        ["git", "-C", str(runtime_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout:
        raise RuntimeError("ManiSkill runtime worktree is not clean")


def episode_record(metadata: dict, episode_id: int) -> dict:
    matches = [
        item for item in metadata["episodes"] if int(item["episode_id"]) == episode_id
    ]
    if len(matches) != 1:
        raise RuntimeError(f"episode metadata identity differs: {episode_id}")
    return matches[0]


def scan(args) -> int:
    spec = config.ENV_BY_SLUG[args.env_slug]
    h5_path, json_path = source_paths(args.raw_root, spec)
    metadata = load_metadata(json_path)
    contact_env, contact_base = make_environment(metadata, spec)
    selected = []
    preferred = []
    rejected_episodes = []
    scanned_episodes = 0
    diagnostic_errors: dict[str, list[float]] = {}
    render_env = render_base = None
    try:
        with h5py.File(h5_path, "r") as handle:
            for episode in metadata["episodes"]:
                episode_id = int(episode["episode_id"])
                key = f"traj_{episode_id}"
                if key not in handle:
                    continue
                scanned_episodes += 1
                try:
                    signals, error_maps = replay_episode(
                        contact_env,
                        contact_base,
                        handle[key],
                        episode,
                        spec,
                    )
                except ReplayRejected as error:
                    if args.diagnostic_episodes:
                        raise
                    rejected_episodes.append(
                        {"episode_id": episode_id, "reason": str(error)}
                    )
                    continue
                if args.diagnostic_episodes:
                    for error_map in error_maps:
                        for leaf, value in error_map.items():
                            diagnostic_errors.setdefault(leaf, []).append(value)
                    if len(selected) + 1 >= args.diagnostic_episodes:
                        break
                    selected.append({"diagnostic_episode": episode_id})
                    continue
                windows = discover_transition_windows(spec.slug, episode_id, signals)
                if windows:
                    if render_env is None:
                        render_env, render_base = make_environment(metadata, spec)
                    reset_episode(render_env, episode)
                    states = trajectory_utils.dict_to_list_of_dicts(
                        handle[key]["env_states"]
                    )
                    window = None
                    render_rejected_candidates = 0
                    visibility_checked_frames = 0
                    for item in sorted(
                        windows,
                        key=lambda candidate: topology_coverage_score(
                            candidate, signals
                        ),
                        reverse=True,
                    ):
                        try:
                            for index in range(item.start_step, item.stop_step):
                                visibility_checked_frames += 1
                                render_state(render_base, spec, states[index + 1])
                        except RenderVisibilityRejected:
                            render_rejected_candidates += 1
                            continue
                        window = item
                        break
                    if window is None:
                        rejected_episodes.append(
                            {
                                "episode_id": episode_id,
                                "reason": "no-fully-visible-topology-transition-window",
                            }
                        )
                        continue
                    candidate = {
                        "source_window_id": window.source_window_id,
                        "env_slug": spec.slug,
                        "episode_id": episode_id,
                        "start_step": window.start_step,
                        "stop_step": window.stop_step,
                        "transitions": list(window.transitions),
                        "scan_maximum_replay_state_difference_by_component": maximum_state_difference_by_component(
                            error_maps[window.start_step : window.stop_step]
                        ),
                        "replay_state_difference_policy": "diagnostic-only-no-numeric-rejection",
                        "render_visibility_policy": "all-three-role-masks-nonempty-every-source-frame",
                        "render_rejected_higher_ranked_candidate_count": render_rejected_candidates,
                        "render_visibility_checked_frame_count": visibility_checked_frames,
                    }
                    selected.append(candidate)
                    if topology_coverage_score(window, signals)[0]:
                        preferred.append(candidate)
                if len(preferred) == config.SAMPLES_PER_ENVIRONMENT:
                    break
    finally:
        contact_env.close()
        if render_env is not None:
            render_env.close()
    if args.diagnostic_episodes:
        summary = {
            leaf: {
                "count": len(values),
                "maximum": max(values),
                "p50": float(np.quantile(values, 0.50)),
                "p95": float(np.quantile(values, 0.95)),
                "p99": float(np.quantile(values, 0.99)),
            }
            for leaf, values in sorted(diagnostic_errors.items())
        }
        print(
            json.dumps(
                {"schema": "tv2v-task313-drift-diagnostic/1", "leaves": summary},
                indent=2,
            )
        )
        return 0
    selected = (preferred + [item for item in selected if item not in preferred])[
        : config.SAMPLES_PER_ENVIRONMENT
    ]
    if len(selected) != config.SAMPLES_PER_ENVIRONMENT:
        raise RuntimeError("fewer than two distinct qualifying episodes")
    print(
        json.dumps(
            {
                "schema": "tv2v-task313-selection/1",
                "samples": selected,
                "rejected_episodes": rejected_episodes,
            },
            indent=2,
        )
    )
    return 0


def _write_json_create_only(path: Path, record: dict[str, Any]) -> bool:
    payload = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"completed Full scan record differs: {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True


def scan_full(args) -> int:
    """Replay the complete immutable source census with per-episode resume records."""
    spec = config.ENV_BY_SLUG[args.env_slug]
    h5_path, json_path = source_paths(args.raw_root, spec)
    metadata = load_metadata(json_path)
    episodes = sorted(metadata["episodes"], key=lambda item: int(item["episode_id"]))
    expected_count = config.SOURCE_EPISODE_COUNTS[spec.slug]
    if len(episodes) != expected_count:
        raise RuntimeError(
            f"{spec.slug} source episode census differs: {len(episodes)} != {expected_count}"
        )
    output_root = args.output / spec.slug
    existing = (
        {path.name for path in output_root.glob("episode-*.json") if path.is_file()}
        if output_root.exists()
        else set()
    )
    expected_names = {
        f"episode-{int(item['episode_id']):06d}.json" for item in episodes
    }
    if existing - expected_names:
        raise FileExistsError(
            f"unexpected Full scan records: {sorted(existing - expected_names)}"
        )
    created = resumed = accepted = excluded = 0
    contact_env = contact_base = None
    render_env = render_base = None
    try:
        with h5py.File(h5_path, "r") as handle:
            for episode in episodes:
                episode_id = int(episode["episode_id"])
                destination = output_root / f"episode-{episode_id:06d}.json"
                if destination.exists():
                    record = json.loads(destination.read_text(encoding="utf-8"))
                    if (
                        record.get("schema") != "tv2v-task313-full-scan-unit/1"
                        or record.get("env_slug") != spec.slug
                        or int(record.get("episode_id", -1)) != episode_id
                        or record.get("status") not in {"accepted", "excluded"}
                    ):
                        raise ValueError(
                            f"invalid resumed Full scan record: {destination}"
                        )
                    resumed += 1
                else:
                    key = f"traj_{episode_id}"
                    if key not in handle:
                        record = {
                            "schema": "tv2v-task313-full-scan-unit/1",
                            "env_slug": spec.slug,
                            "episode_id": episode_id,
                            "status": "excluded",
                            "reason": "missing-trajectory-group",
                        }
                    else:
                        if contact_env is None:
                            contact_env, contact_base = make_environment(metadata, spec)
                        try:
                            signals, error_maps = replay_episode(
                                contact_env,
                                contact_base,
                                handle[key],
                                episode,
                                spec,
                            )
                        except ReplayRejected as error:
                            record = {
                                "schema": "tv2v-task313-full-scan-unit/1",
                                "env_slug": spec.slug,
                                "episode_id": episode_id,
                                "status": "excluded",
                                "reason": f"replay-rejected:{error}",
                            }
                        else:
                            windows = discover_transition_windows(
                                spec.slug, episode_id, signals
                            )
                            if not windows:
                                record = {
                                    "schema": "tv2v-task313-full-scan-unit/1",
                                    "env_slug": spec.slug,
                                    "episode_id": episode_id,
                                    "status": "excluded",
                                    "reason": "no-whitelisted-topology-transition",
                                }
                            else:
                                if render_env is None:
                                    render_env, render_base = make_environment(
                                        metadata, spec
                                    )
                                reset_episode(render_env, episode)
                                states = trajectory_utils.dict_to_list_of_dicts(
                                    handle[key]["env_states"]
                                )
                                visibility_checked_frames = 0
                                render_rejected_candidates = 0

                                def fully_visible(
                                    candidate,
                                    *,
                                    render_base=render_base,
                                    states=states,
                                ) -> bool:
                                    nonlocal visibility_checked_frames
                                    nonlocal render_rejected_candidates
                                    try:
                                        for index in range(
                                            candidate.start_step,
                                            candidate.stop_step,
                                        ):
                                            visibility_checked_frames += 1
                                            render_state(
                                                render_base,
                                                spec,
                                                states[index + 1],
                                            )
                                    except RenderVisibilityRejected:
                                        render_rejected_candidates += 1
                                        return False
                                    return True

                                window = select_full_window(
                                    spec.slug,
                                    episode_id,
                                    signals,
                                    eligible=fully_visible,
                                )
                                if window is None:
                                    record = {
                                        "schema": "tv2v-task313-full-scan-unit/1",
                                        "env_slug": spec.slug,
                                        "episode_id": episode_id,
                                        "status": "excluded",
                                        "reason": "no-fully-visible-topology-transition-window",
                                        "render_candidate_count": len(windows),
                                        "render_rejected_candidate_count": render_rejected_candidates,
                                        "render_visibility_checked_frame_count": visibility_checked_frames,
                                    }
                                else:
                                    record = {
                                        "schema": "tv2v-task313-full-scan-unit/1",
                                        "env_slug": spec.slug,
                                        "episode_id": episode_id,
                                        "status": "accepted",
                                        "source_window_id": window.source_window_id,
                                        "start_step": window.start_step,
                                        "stop_step_exclusive": window.stop_step,
                                        "source_frame_count": window.stop_step
                                        - window.start_step,
                                        "output_frame_count": config.WINDOW_STEPS,
                                        "repeated_frame_count": (
                                            config.WINDOW_STEPS
                                            - (window.stop_step - window.start_step)
                                        ),
                                        "transitions": list(window.transitions),
                                        "scan_maximum_replay_state_difference_by_component": maximum_state_difference_by_component(
                                            error_maps[window.start_step : window.stop_step]
                                        ),
                                        "replay_state_difference_policy": "diagnostic-only-no-numeric-rejection",
                                        "render_visibility_policy": "all-three-role-masks-nonempty-every-source-frame",
                                        "render_rejected_higher_ranked_candidate_count": render_rejected_candidates,
                                        "render_visibility_checked_frame_count": visibility_checked_frames,
                                    }
                    _write_json_create_only(destination, record)
                    created += 1
                if record["status"] == "accepted":
                    accepted += 1
                else:
                    excluded += 1
    finally:
        if contact_env is not None:
            contact_env.close()
        if render_env is not None:
            render_env.close()
    summary = {
        "schema": "tv2v-task313-full-scan-summary/1",
        "env_slug": spec.slug,
        "source_unit_count": expected_count,
        "accepted_count": accepted,
        "excluded_count": excluded,
        "created_count": created,
        "resumed_count": resumed,
        "complete": created + resumed == expected_count,
    }
    print(json.dumps(summary, indent=2))
    return 0


def run_window(args) -> int:
    spec = config.ENV_BY_SLUG[args.env_slug]
    h5_path, json_path = source_paths(args.raw_root, spec)
    metadata = load_metadata(json_path)
    episode = episode_record(metadata, args.episode_id)
    contact_env, contact_base = make_environment(metadata, spec)
    render_env, render_base = make_environment(metadata, spec)
    try:
        reset_episode(render_env, episode)
        with h5py.File(h5_path, "r") as handle:
            group = handle[f"traj_{args.episode_id}"]
            stop = args.stop_step
            source_frame_count = stop - args.start_step
            if source_frame_count <= 0 or source_frame_count > config.WINDOW_STEPS:
                raise ValueError("source span must contain between 1 and 81 frames")
            signals, error_maps = replay_episode(
                contact_env,
                contact_base,
                group,
                episode,
                spec,
                stop_step=stop,
            )
            states = trajectory_utils.dict_to_list_of_dicts(group["env_states"])
            transition_labels = transition_labels_for_span(
                signals,
                start_step=args.start_step,
                stop_step=stop,
            )
            episode_phase_indices = config.monotonic_state_phase_indices(
                grasped=[bool(signal["grasped"]) for signal in signals],
                engaged=[bool(signal["engaged"]) for signal in signals],
                success=[bool(signal["success"]) for signal in signals],
            )
            rgbs, masks, contacts = [], [], []
            grasped, engaged, success, phase_indices = [], [], [], []
            for index in range(args.start_step, stop):
                rgb, role_mask = render_state(render_base, spec, states[index + 1])
                rgbs.append(rgb)
                masks.append(role_mask)
                signal = signals[index]
                points = []
                for pair in spec.contact_pairs:
                    if signal[f"contact/{pair[0]}-{pair[1]}"]:
                        left = role_mask[spec.roles.index(pair[0])]
                        right = role_mask[spec.roles.index(pair[1])]
                        points.append(closest_contact_pixel(left, right))
                contacts.append(points)
                grasped.append(signal["grasped"])
                engaged.append(signal["engaged"])
                success.append(signal["success"])
                phase_indices.append(episode_phase_indices[index])
    finally:
        contact_env.close()
        render_env.close()
    max_points = max(1, max(map(len, contacts)))
    contact_array = np.full(
        (source_frame_count, max_points, 2), np.nan, dtype=np.float32
    )
    for index, points in enumerate(contacts):
        if points:
            contact_array[index, : len(points)] = np.asarray(points, dtype=np.float32)
    source_arrays = {
        "input_rgb": np.stack(rgbs),
        "role_masks": np.stack(masks),
        "contact_xy": contact_array,
        "grasped": np.asarray(grasped, dtype=bool),
        "engaged": np.asarray(engaged, dtype=bool),
        "success": np.asarray(success, dtype=bool),
        "phase_index": np.asarray(phase_indices, dtype=np.uint8),
    }
    frame_mapping = minimum_repeat_frame_mapping(source_frame_count)
    mapping_array = np.asarray(frame_mapping, dtype=np.int64)
    arrays = {key: value[mapping_array] for key, value in source_arrays.items()}
    record = {
        "schema": "tv2v-task313-repeat/1",
        "env_slug": spec.slug,
        "episode_id": args.episode_id,
        "start_step": args.start_step,
        "stop_step": stop,
        "source_frame_count": source_frame_count,
        "output_frame_count": config.WINDOW_STEPS,
        "frame_mapping_source_steps": [
            args.start_step + source_index for source_index in frame_mapping
        ],
        "all_source_frames_used": True,
        "repeated_frame_count": config.WINDOW_STEPS - source_frame_count,
        "minimum_repeated_frame_count": config.WINDOW_STEPS - source_frame_count,
        "transition_labels": list(transition_labels),
        "maximum_replay_state_difference_by_component": maximum_state_difference_by_component(
            error_maps[args.start_step : stop]
        ),
        "replay_state_difference_policy": "diagnostic-only-no-numeric-rejection",
        "array_sha256": {
            key: sha256_array(value) for key, value in sorted(arrays.items())
        },
        "marker_source": "physically_active_pair_closest_visible_surfaces",
        "success": [bool(value) for value in success],
        "phase_progression_policy": "episode-forward-only-no-regression",
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{args.output.name}.", dir=args.output.parent
    ) as temporary:
        staging = Path(temporary) / args.output.name
        staging.mkdir()
        np.savez_compressed(staging / "frames.npz", **arrays)
        (staging / "record.json").write_text(
            json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(staging, args.output)
    print(json.dumps(record, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--env-slug", choices=sorted(config.ENV_BY_SLUG), required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    scan_parser = subparsers.add_parser("scan")
    scan_parser.add_argument("--diagnostic-episodes", type=int, default=0)
    scan_parser.set_defaults(handler=scan)
    full_scan_parser = subparsers.add_parser("scan-full")
    full_scan_parser.add_argument("--output", type=Path, required=True)
    full_scan_parser.set_defaults(handler=scan_full)
    run_parser = subparsers.add_parser("run-window")
    run_parser.add_argument("--episode-id", type=int, required=True)
    run_parser.add_argument("--start-step", type=int, required=True)
    run_parser.add_argument("--stop-step", type=int, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.set_defaults(handler=run_window)
    args = parser.parse_args()
    assert_runtime_commit(args.runtime_root, config.ENV_BY_SLUG[args.env_slug])
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
