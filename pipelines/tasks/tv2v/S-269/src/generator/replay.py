"""CALVIN simulator adapter and fail-closed arbitrary-order replay engine."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .task_graph import TASK_SPECS


CALVIN_ENV_COMMIT = "797142c588c21e76717268b7b430958dbd13bf48"


def _logical_light_state(info: dict[str, Any], light_name: str) -> int:
    try:
        value = info["scene_info"]["lights"][light_name]["logical_state"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"CALVIN info is missing logical state for light: {light_name}") from error
    if value not in (0, 1):
        raise ValueError(f"invalid logical state for light {light_name}: {value!r}")
    return int(value)


def _assert_led_button_reset_consistency(info: dict[str, Any]) -> None:
    """Fail closed if CALVIN restored the LED and its button inconsistently."""
    led_state = _logical_light_state(info, "led")
    try:
        button_state = info["scene_info"]["buttons"]["base__button"]["logical_state"]
    except (KeyError, TypeError) as error:
        raise ValueError("CALVIN info is missing base__button logical state") from error
    if button_state not in (0, 1):
        raise ValueError(f"invalid base__button logical state: {button_state!r}")
    if int(button_state) != led_state:
        raise ValueError(
            "CALVIN LED/button reset mismatch: "
            f"button={int(button_state)}, led={led_state}"
        )


def _assert_expected_light_delta(
    task: str, start_info: dict[str, Any], end_info: dict[str, Any]
) -> None:
    expected = {
        "turn_on_led": ("led", 0, 1),
        "turn_off_led": ("led", 1, 0),
        "turn_on_lightbulb": ("lightbulb", 0, 1),
        "turn_off_lightbulb": ("lightbulb", 1, 0),
    }.get(task)
    if expected is None:
        return
    light_name, expected_start, expected_end = expected
    observed = (
        _logical_light_state(start_info, light_name),
        _logical_light_state(end_info, light_name),
    )
    if observed != (expected_start, expected_end):
        raise ValueError(
            f"direct {task} logical-state delta mismatch: "
            f"expected {expected_start}->{expected_end}, "
            f"observed {observed[0]}->{observed[1]}"
        )


class Runtime(Protocol):
    def reset(self, robot_obs: np.ndarray, scene_obs: np.ndarray) -> dict[str, Any]: ...

    def step(self, absolute_action: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def state(self) -> np.ndarray: ...

    def info(self) -> dict[str, Any]: ...

    def achieved(
        self, start_info: dict[str, Any], end_info: dict[str, Any], tasks: set[str]
    ) -> set[str]: ...

    def close(self) -> None: ...


class CalvinRuntime:
    """Pinned official CALVIN/PyBullet runtime loaded from a dataset split."""

    def __init__(
        self,
        split_root: str | Path,
        *,
        use_egl: bool = False,
        verify_commit: bool = True,
    ):
        try:
            import calvin_env
            import hydra
            from omegaconf import OmegaConf
        except ImportError as error:  # pragma: no cover - depends on official runtime
            raise RuntimeError(
                "CALVIN runtime is not installed; follow README Runtime setup"
            ) from error

        calvin_repository = Path(calvin_env.__file__).resolve().parents[1]
        if verify_commit:
            try:
                installed_commit = subprocess.run(
                    ["git", "-C", str(calvin_repository), "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                ).stdout.strip()
            except subprocess.CalledProcessError as error:
                raise RuntimeError(
                    "formal generation requires calvin_env installed from its pinned Git checkout"
                ) from error
            if installed_commit != CALVIN_ENV_COMMIT:
                raise RuntimeError(
                    "calvin_env commit mismatch: "
                    f"expected {CALVIN_ENV_COMMIT}, observed {installed_commit}"
                )

        split_root = Path(split_root)
        config_path = split_root / ".hydra" / "merged_config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        config = OmegaConf.load(config_path)
        config.data_path = str(calvin_repository / "data")
        for camera_name in list(config.cameras.keys()):
            if camera_name != "static":
                del config.cameras[camera_name]
        config.env.use_egl = bool(use_egl)
        config.env.show_gui = False
        config.env.use_vr = False
        config.env.use_scene_info = True
        random.seed(0)
        np.random.seed(0)
        if not hydra.core.global_hydra.GlobalHydra.instance().is_initialized():
            hydra.initialize(config_path=None)
        self._env = hydra.utils.instantiate(
            config.env, show_gui=False, use_vr=False, use_scene_info=True
        )
        self._oracle = hydra.utils.instantiate(config.tasks)

    def reset(self, robot_obs: np.ndarray, scene_obs: np.ndarray) -> dict[str, Any]:
        observation = self._env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        _assert_led_button_reset_consistency(self._env.get_info())
        return observation

    @staticmethod
    def _absolute_tuple(action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        value = np.asarray(action, dtype=np.float64)
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError("absolute CALVIN action must be one finite 7-vector")
        return value[:3], value[3:6], value[6:7]

    def step(self, absolute_action: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        observation, _, _, info = self._env.step(self._absolute_tuple(absolute_action))
        return observation, info

    def state(self) -> np.ndarray:
        return np.asarray(self._env.get_state_obs()["robot_obs"], dtype=np.float64)

    def info(self) -> dict[str, Any]:
        return self._env.get_info()

    def achieved(
        self, start_info: dict[str, Any], end_info: dict[str, Any], tasks: set[str]
    ) -> set[str]:
        return set(self._oracle.get_task_info_for_set(start_info, end_info, tasks))

    def close(self) -> None:
        env = getattr(self, "_env", None)
        if env is None:
            return
        try:
            env.close()
        finally:
            # Official PlayTableSimEnv.__del__ calls close again.  Clear its
            # ownership before dropping the reference so a stale destructor
            # cannot disconnect a newer PyBullet client that reused the ID.
            env.ownsPhysicsClient = False
            env.cid = -1
            self._env = None


@dataclass(frozen=True)
class PhaseAudit:
    task: str
    transition_frames: int
    action_frames: int
    completion_action_frame: int
    achieved_during_transition: tuple[str, ...]
    achieved_in_action_phase: tuple[str, ...]
    achieved_at_phase_end: tuple[str, ...]


@dataclass(frozen=True)
class BranchResult:
    order: tuple[str, ...]
    frames: tuple[np.ndarray, ...]
    phases: tuple[PhaseAudit, ...]
    first_frame_sha256: str
    last_frame_sha256: str

    def audit_dict(self) -> dict[str, Any]:
        return {
            "order": list(self.order),
            "frame_count": len(self.frames),
            "first_frame_sha256": self.first_frame_sha256,
            "last_frame_sha256": self.last_frame_sha256,
            "phases": [
                {
                    "task": phase.task,
                    "transition_frames": phase.transition_frames,
                    "action_frames": phase.action_frames,
                    "completion_action_frame": phase.completion_action_frame,
                    "achieved_during_transition": list(phase.achieved_during_transition),
                    "achieved_in_action_phase": list(phase.achieved_in_action_phase),
                    "achieved_at_phase_end": list(phase.achieved_at_phase_end),
                }
                for phase in self.phases
            ],
        }


def _rgb(observation: dict[str, Any]) -> np.ndarray:
    frame = np.asarray(observation["rgb_obs"]["rgb_static"], dtype=np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError(f"invalid rgb_static frame shape: {frame.shape}")
    return frame.copy()


def _frame_sha256(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def _shortest_euler_delta(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    return (end - start + np.pi) % (2.0 * np.pi) - np.pi


def transition_actions(
    robot_state: np.ndarray, target_action: np.ndarray, frame_count: int
) -> tuple[np.ndarray, ...]:
    """Create a fixed-length Cartesian transition using shortest Euler arcs."""
    if frame_count < 1:
        raise ValueError("transition frame count must be positive")
    state = np.asarray(robot_state, dtype=np.float64)
    target = np.asarray(target_action, dtype=np.float64)
    if state.shape[0] < 6 or target.shape != (7,):
        raise ValueError("invalid robot state or target action")
    start_pos = state[:3]
    start_orn = state[3:6]
    orn_delta = _shortest_euler_delta(start_orn, target[3:6])
    values = []
    for step in range(1, frame_count + 1):
        alpha = step / frame_count
        action = np.empty(7, dtype=np.float64)
        action[:3] = start_pos + alpha * (target[:3] - start_pos)
        action[3:6] = start_orn + alpha * orn_delta
        action[6] = target[6]
        values.append(action)
    return tuple(values)


def _hold_action(robot_state: np.ndarray) -> np.ndarray:
    state = np.asarray(robot_state, dtype=np.float64)
    action = np.empty(7, dtype=np.float64)
    action[:6] = state[:6]
    action[6] = 1.0 if state[-1] >= 0 else -1.0
    return action


class ReplayEngine:
    def __init__(
        self,
        runtime: Runtime,
        *,
        transition_frames: int = 45,
        settle_frames: int = 8,
    ):
        if transition_frames < 1 or settle_frames < 0:
            raise ValueError("invalid transition or settle frame count")
        self.runtime = runtime
        self.transition_frames = transition_frames
        self.settle_frames = settle_frames

    def render_branch(
        self,
        *,
        robot_obs: np.ndarray,
        scene_obs: np.ndarray,
        order: Sequence[str],
        actions_by_task: dict[str, np.ndarray],
    ) -> BranchResult:
        normalized_order = tuple(str(task) for task in order)
        if len(normalized_order) < 2 or len(set(normalized_order)) != len(normalized_order):
            raise ValueError("Task 30 branch order must contain at least two distinct tasks")
        if set(normalized_order) != set(actions_by_task):
            raise ValueError("branch order and available task action sequences must match")
        observation = self.runtime.reset(robot_obs, scene_obs)
        frames: list[np.ndarray] = [_rgb(observation)]
        task_universe = set(TASK_SPECS)
        settle_start = self.runtime.info()
        achieved_during_settle: set[str] = set()
        for _ in range(self.settle_frames):
            observation, settle_info = self.runtime.step(
                _hold_action(self.runtime.state())
            )
            frames.append(_rgb(observation))
            achieved_during_settle.update(
                self.runtime.achieved(settle_start, settle_info, task_universe)
            )
        if achieved_during_settle:
            raise ValueError(
                "initial settle accidentally completed task(s): "
                + ", ".join(sorted(achieved_during_settle))
            )

        phase_audits: list[PhaseAudit] = []
        for expected_task in normalized_order:
            actions = np.asarray(actions_by_task[expected_task], dtype=np.float64)
            if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0:
                raise ValueError(f"invalid action sequence for {expected_task}")

            transition_start = self.runtime.info()
            during_transition: set[str] = set()
            for action in transition_actions(
                self.runtime.state(), actions[0], self.transition_frames
            ):
                observation, transition_info = self.runtime.step(action)
                frames.append(_rgb(observation))
                during_transition.update(
                    self.runtime.achieved(
                        transition_start, transition_info, task_universe
                    )
                )
            if during_transition:
                raise ValueError(
                    "Cartesian transition accidentally completed task(s): "
                    + ", ".join(sorted(during_transition))
                )

            phase_start = self.runtime.info()
            completion_frame = -1
            observed: set[str] = set()
            achieved_at_end: set[str] = set()
            for action_index, action in enumerate(actions):
                observation, info = self.runtime.step(action)
                frames.append(_rgb(observation))
                achieved = self.runtime.achieved(phase_start, info, task_universe)
                achieved_at_end = achieved
                observed.update(achieved)
                if completion_frame < 0 and expected_task in achieved:
                    completion_frame = action_index
            _assert_expected_light_delta(expected_task, phase_start, info)
            if expected_task not in achieved_at_end:
                raise ValueError(f"CALVIN oracle did not confirm task: {expected_task}")
            unexpected = observed - {expected_task}
            if unexpected:
                raise ValueError(
                    f"task phase {expected_task} also completed: {sorted(unexpected)}"
                )
            phase_audits.append(
                PhaseAudit(
                    task=expected_task,
                    transition_frames=self.transition_frames,
                    action_frames=len(actions),
                    completion_action_frame=completion_frame,
                    achieved_during_transition=tuple(sorted(during_transition)),
                    achieved_in_action_phase=tuple(sorted(observed)),
                    achieved_at_phase_end=tuple(sorted(achieved_at_end)),
                )
            )

        result = BranchResult(
            order=normalized_order,
            frames=tuple(frames),
            phases=tuple(phase_audits),
            first_frame_sha256=_frame_sha256(frames[0]),
            last_frame_sha256=_frame_sha256(frames[-1]),
        )
        return result


def validate_pair(input_result: BranchResult, target_result: BranchResult) -> dict[str, Any]:
    if len(input_result.order) < 2:
        raise ValueError("Task 30 requires at least two actions")
    if len(set(input_result.order)) != len(input_result.order):
        raise ValueError("input branch task labels must be distinct")
    if (
        len(target_result.order) != len(input_result.order)
        or len(set(target_result.order)) != len(target_result.order)
        or set(input_result.order) != set(target_result.order)
    ):
        raise ValueError("input and target must contain the exact same task set")
    if input_result.order == target_result.order:
        raise ValueError("target branch must use a non-identity task permutation")
    if input_result.first_frame_sha256 != target_result.first_frame_sha256:
        raise ValueError("input and target do not begin from the same rendered state")
    if len(input_result.frames) != len(target_result.frames):
        raise ValueError("paired videos must have equal frame counts")
    return {
        "valid": True,
        "input": input_result.audit_dict(),
        "target": target_result.audit_dict(),
        "pair_audit_sha256": hashlib.sha256(
            json.dumps(
                {
                    "input": input_result.audit_dict(),
                    "target": target_result.audit_dict(),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }
