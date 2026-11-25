"""Analytical cross-sections, deterministic relaxation, and scenario validation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from . import config
from .models import BranchGeometry, FrameState, RateWitness, Scenario


class CounterRNG:
    """Counter-mode SHA-256 pseudo-random stream with no process entropy."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.counter = 0

    def _integer(self) -> int:
        payload = f"task409:{self.seed}:{self.counter}".encode("ascii")
        self.counter += 1
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def unit(self) -> float:
        return (self._integer() >> 11) / float(1 << 245)

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.unit()

    def randint(self, low: int, high: int) -> int:
        if high < low:
            raise ValueError("invalid deterministic integer range")
        return low + self._integer() % (high - low + 1)

    def choice(self, values: Sequence[int]) -> int:
        if not values:
            raise ValueError("cannot choose from an empty sequence")
        return values[self._integer() % len(values)]

    def shuffle(self, values: list[str]) -> None:
        for index in range(len(values) - 1, 0, -1):
            other = self._integer() % (index + 1)
            values[index], values[other] = values[other], values[index]


def clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def width_at(branch: BranchGeometry, height: float) -> float:
    bounded = clamp(height, 0.0, branch.rim_height)
    unit = bounded / branch.rim_height
    c0, c1, c2 = branch.width_coefficients
    return c0 + c1 * unit + c2 * unit * unit


def center_at(branch: BranchGeometry, height: float) -> float:
    if branch.curve_amplitude == 0.0:
        return branch.center_x
    unit = clamp(height, 0.0, branch.rim_height) / branch.rim_height
    return branch.center_x + branch.curve_amplitude * math.sin(
        math.pi * unit + branch.curve_phase
    ) * math.sin(math.pi * unit)


def branch_volume(branch: BranchGeometry, height: float) -> float:
    bounded = clamp(height, 0.0, branch.rim_height)
    c0, c1, c2 = branch.width_coefficients
    rim = branch.rim_height
    return (
        c0 * bounded
        + c1 * bounded * bounded / (2.0 * rim)
        + c2 * bounded * bounded * bounded / (3.0 * rim * rim)
    )


def invert_branch_volume(branch: BranchGeometry, volume: float) -> float:
    maximum = branch_volume(branch, branch.rim_height)
    if volume < -config.VOLUME_TOLERANCE or volume > maximum + config.VOLUME_TOLERANCE:
        raise ValueError("branch volume lies outside its analytical capacity")
    target = clamp(volume, 0.0, maximum)
    low = 0.0
    high = branch.rim_height
    for _ in range(config.ROOT_ITERATIONS):
        middle = (low + high) * 0.5
        if branch_volume(branch, middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) * 0.5


def total_volume(branches: Sequence[BranchGeometry], common_height: float) -> float:
    return sum(branch_volume(branch, common_height) for branch in branches)


def solve_common_height(
    branches: Sequence[BranchGeometry], retained_volume: float
) -> float:
    capacity_height = min(branch.rim_height for branch in branches)
    capacity = total_volume(branches, capacity_height)
    if (
        retained_volume < -config.VOLUME_TOLERANCE
        or retained_volume > capacity + config.VOLUME_TOLERANCE
    ):
        raise ValueError("retained volume lies outside connected-vessel capacity")
    target = clamp(retained_volume, 0.0, capacity)
    low = 0.0
    high = capacity_height
    for _ in range(config.ROOT_ITERATIONS):
        middle = (low + high) * 0.5
        if total_volume(branches, middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) * 0.5


def _shape_order(branch_count: int, difficulty: str, rng: CounterRNG) -> list[str]:
    if difficulty == "easy":
        templates = {
            2: ["wide", "narrow"],
            3: ["wide", "narrow", "wide"],
            4: ["wide", "narrow", "wide", "narrow"],
            5: ["wide", "narrow", "wide", "narrow", "wide"],
        }
    elif difficulty == "medium":
        templates = {
            2: ["cone", "curved"],
            3: ["wide", "narrow", "cone"],
            4: ["wide", "narrow", "cone", "curved"],
            5: ["wide", "narrow", "cone", "curved", "cone"],
        }
    elif difficulty == "hard":
        templates = {
            2: ["bulb", "curved"],
            3: ["cone", "curved", "bulb"],
            4: ["wide", "narrow", "cone", "curved"],
            5: ["wide", "narrow", "cone", "curved", "bulb"],
        }
    else:
        raise ValueError("unknown difficulty tier")
    result = list(templates[branch_count])
    rng.shuffle(result)
    return result


def _shape_parameters(
    shape: str, rng: CounterRNG
) -> tuple[tuple[float, float, float], float, float]:
    if shape == "wide":
        coefficients = (rng.uniform(43.0, 50.0), rng.uniform(-2.0, 4.0), 0.0)
        amplitude = 0.0
    elif shape == "narrow":
        coefficients = (rng.uniform(15.0, 19.0), rng.uniform(-1.0, 3.0), 0.0)
        amplitude = 0.0
    elif shape == "cone":
        coefficients = (rng.uniform(17.0, 21.0), rng.uniform(32.0, 39.0), 0.0)
        amplitude = 0.0
    elif shape == "curved":
        coefficients = (rng.uniform(15.0, 19.0), rng.uniform(0.0, 3.0), 0.0)
        amplitude = rng.uniform(6.0, 10.0)
    elif shape == "bulb":
        coefficients = (
            rng.uniform(27.0, 32.0),
            rng.uniform(55.0, 63.0),
            rng.uniform(-52.0, -46.0),
        )
        amplitude = rng.uniform(0.0, 4.0)
    else:
        raise ValueError("unknown branch shape")
    phase = rng.uniform(-0.35, 0.35) if amplitude else 0.0
    return coefficients, amplitude, phase


def _build_branches(
    branch_count: int,
    difficulty: str,
    overflow: bool,
    rng: CounterRNG,
) -> tuple[tuple[BranchGeometry, ...], int | None]:
    spacing = (
        0.0
        if branch_count == 1
        else (config.BRANCH_CENTER_RIGHT - config.BRANCH_CENTER_LEFT)
        / (branch_count - 1)
    )
    shapes = _shape_order(branch_count, difficulty, rng)
    shape_parameters = [_shape_parameters(shape, rng) for shape in shapes]
    nominal_widths = [
        coefficients[0] + coefficients[1] * 0.45 + coefficients[2] * 0.45**2
        for coefficients, _, _ in shape_parameters
    ]
    spill_index = (
        max(range(branch_count), key=lambda index: nominal_widths[index])
        if overflow
        else None
    )
    if spill_index is not None:
        shortest = rng.uniform(config.RIM_HEIGHT_MIN, config.RIM_HEIGHT_MIN + 8.0)
        rims = [
            (
                shortest
                if index == spill_index
                else min(
                    config.RIM_HEIGHT_MAX,
                    shortest + rng.uniform(18.0, 39.0),
                )
            )
            for index in range(branch_count)
        ]
    else:
        rims = [
            rng.uniform(config.RIM_HEIGHT_MIN + 12.0, config.RIM_HEIGHT_MAX)
            for _ in range(branch_count)
        ]

    branches: list[BranchGeometry] = []
    for index, (shape, rim, parameters) in enumerate(
        zip(shapes, rims, shape_parameters, strict=True)
    ):
        coefficients, amplitude, phase = parameters
        branches.append(
            BranchGeometry(
                branch_index=index,
                shape=shape,
                center_x=config.BRANCH_CENTER_LEFT + spacing * index,
                rim_height=rim,
                width_coefficients=coefficients,
                curve_amplitude=amplitude,
                curve_phase=phase,
            )
        )
    return tuple(branches), spill_index


def _initial_state(
    branches: Sequence[BranchGeometry],
    difficulty: str,
    outcome_slot: int,
    rng: CounterRNG,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    capacity_height = min(branch.rim_height for branch in branches)
    if difficulty == "easy" and outcome_slot % 2 == 0:
        common_height = 0.0
    elif difficulty == "easy":
        common_height = capacity_height * rng.uniform(0.055, 0.09)
    elif difficulty == "medium":
        common_height = capacity_height * rng.uniform(0.08, 0.13)
    else:
        common_height = capacity_height * rng.uniform(0.12, 0.18)

    volumes = [branch_volume(branch, common_height) for branch in branches]
    if difficulty == "hard":
        widths = [width_at(branch, common_height) for branch in branches]
        narrow = min(range(len(branches)), key=lambda index: widths[index])
        wide = max(range(len(branches)), key=lambda index: widths[index])
        amount = min(sum(volumes) * 0.13, volumes[wide] * 0.42)
        volumes[narrow] += amount
        volumes[wide] -= amount
    heights = [
        invert_branch_volume(branch, volume)
        for branch, volume in zip(branches, volumes, strict=True)
    ]
    return common_height, tuple(volumes), tuple(heights)


def _volume_corrected_relaxation(
    branches: Sequence[BranchGeometry],
    pre_volumes: Sequence[float],
    retained_volume: float,
    equilibrium_height: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if retained_volume <= config.VOLUME_TOLERANCE:
        zeros = tuple(0.0 for _ in branches)
        return zeros, zeros
    pre_heights = [
        invert_branch_volume(branch, volume)
        for branch, volume in zip(branches, pre_volumes, strict=True)
    ]
    widths = [width_at(branch, height) for branch, height in zip(branches, pre_heights, strict=True)]
    reference_width = sum(widths) / len(widths)
    tentative: list[float] = []
    for branch, height, width in zip(branches, pre_heights, widths, strict=True):
        rate_factor = reference_width / width
        alpha = math.exp(
            -config.FRAME_DT * rate_factor / config.RELAXATION_TAU_SECONDS
        )
        tentative.append(
            clamp(
                equilibrium_height + (height - equilibrium_height) * alpha,
                0.0,
                branch.rim_height,
            )
        )

    maximum_rim = max(branch.rim_height for branch in branches)
    low = -maximum_rim
    high = maximum_rim
    for _ in range(config.ROOT_ITERATIONS):
        correction = (low + high) * 0.5
        observed = sum(
            branch_volume(branch, clamp(height + correction, 0.0, branch.rim_height))
            for branch, height in zip(branches, tentative, strict=True)
        )
        if observed < retained_volume:
            low = correction
        else:
            high = correction
    correction = (low + high) * 0.5
    heights = tuple(
        clamp(height + correction, 0.0, branch.rim_height)
        for branch, height in zip(branches, tentative, strict=True)
    )
    volumes = tuple(
        branch_volume(branch, height)
        for branch, height in zip(branches, heights, strict=True)
    )
    return volumes, heights


def _distribute_retained_increment(
    branches: Sequence[BranchGeometry],
    pre_volumes: Sequence[float],
    increment: float,
    pour_branch_index: int,
) -> list[float]:
    """Place one frame's retained inflow without overfilling a branch.

    The nozzle branch receives most of the instantaneous inflow, which creates the
    visible non-equilibrium cue.  Any share that would exceed a rim is
    deterministically redistributed among branches with remaining capacity before
    the connected-vessel relaxation step.
    """

    result = list(pre_volumes)
    remaining = max(0.0, increment)
    if remaining <= config.VOLUME_TOLERANCE:
        return result

    branch_count = len(branches)
    source_weight = 0.72
    other_weight = (1.0 - source_weight) / (branch_count - 1)
    weights = [
        source_weight if index == pour_branch_index else other_weight
        for index in range(branch_count)
    ]

    for _ in range(branch_count + 1):
        active = [
            index
            for index, branch in enumerate(branches)
            if branch_volume(branch, branch.rim_height) - result[index]
            > config.VOLUME_TOLERANCE
        ]
        if not active or remaining <= config.VOLUME_TOLERANCE:
            break
        active_weight = sum(weights[index] for index in active)
        allocated = 0.0
        for index in active:
            branch = branches[index]
            capacity_left = branch_volume(branch, branch.rim_height) - result[index]
            share = remaining * weights[index] / active_weight
            addition = min(capacity_left, share)
            result[index] += addition
            allocated += addition
        remaining -= allocated

    if remaining > config.VOLUME_TOLERANCE:
        raise ValueError("retained inflow exceeds aggregate branch capacity")
    if remaining > 0.0:
        for index, branch in enumerate(branches):
            capacity_left = branch_volume(branch, branch.rim_height) - result[index]
            if capacity_left + config.VOLUME_TOLERANCE >= remaining:
                result[index] += remaining
                remaining = 0.0
                break
    return result


def _pipe_x(
    frame_index: int, pipe_start_x: float, destination_x: float
) -> float:
    if frame_index >= config.PIPE_MOVE_END_FRAME:
        return destination_x
    progress = frame_index / float(config.PIPE_MOVE_END_FRAME)
    eased = progress * progress * (3.0 - 2.0 * progress)
    return pipe_start_x + (destination_x - pipe_start_x) * eased


def _simulate(
    branches: Sequence[BranchGeometry],
    initial_volumes: Sequence[float],
    pour_branch_index: int,
    spill_branch_index: int | None,
    pipe_start_x: float,
    pour_stop_frame: int,
    flow_rate: float,
    final_retained_volume: float,
) -> tuple[tuple[FrameState, ...], float | None, int | None]:
    initial_total = sum(initial_volumes)
    capacity_height = min(branch.rim_height for branch in branches)
    capacity_volume = total_volume(branches, capacity_height)
    start_time = config.POUR_START_FRAME / float(config.FPS)
    stop_time = pour_stop_frame / float(config.FPS)
    duration = stop_time - start_time
    current_volumes = list(initial_volumes)
    previous_retained = initial_total
    states: list[FrameState] = []

    analytic_overflow_time = (
        start_time + (capacity_volume - initial_total) / flow_rate
        if spill_branch_index is not None
        else None
    )
    analytic_overflow_frame: int | None = None

    for frame_index in range(config.TOTAL_FRAMES):
        time_seconds = frame_index / float(config.FPS)
        elapsed = clamp(time_seconds - start_time, 0.0, duration)
        injected = flow_rate * elapsed
        raw_total = initial_total + injected
        retained = (
            min(raw_total, capacity_volume)
            if spill_branch_index is not None
            else raw_total
        )
        retained = min(retained, final_retained_volume)
        spilled = max(0.0, raw_total - retained)
        equilibrium_height = solve_common_height(branches, retained)

        if frame_index > 0:
            retained_increment = retained - previous_retained
            if retained_increment < -config.VOLUME_TOLERANCE:
                raise ValueError("retained volume cannot decrease")
            current_volumes = _distribute_retained_increment(
                branches,
                current_volumes,
                retained_increment,
                pour_branch_index,
            )
            if (
                frame_index >= config.FORCE_SETTLE_FRAME
                and frame_index >= pour_stop_frame
            ):
                current_volumes = [
                    branch_volume(branch, equilibrium_height) for branch in branches
                ]
                heights = tuple(equilibrium_height for _ in branches)
            else:
                corrected, heights = _volume_corrected_relaxation(
                    branches,
                    current_volumes,
                    retained,
                    equilibrium_height,
                )
                current_volumes = list(corrected)
        else:
            heights = tuple(
                invert_branch_volume(branch, volume)
                for branch, volume in zip(branches, current_volumes, strict=True)
            )

        pouring = config.POUR_START_FRAME <= frame_index < pour_stop_frame
        spill_active = spilled > config.VOLUME_TOLERANCE and frame_index <= pour_stop_frame + 3
        if spilled > config.VOLUME_TOLERANCE and analytic_overflow_frame is None:
            analytic_overflow_frame = frame_index
        state = FrameState(
            frame_index=frame_index,
            time_seconds=time_seconds,
            pipe_x=_pipe_x(
                frame_index, pipe_start_x, branches[pour_branch_index].center_x
            ),
            pouring=pouring,
            injected_volume=injected,
            retained_volume=retained,
            spilled_volume=spilled,
            equilibrium_height=equilibrium_height,
            branch_volumes=tuple(current_volumes),
            branch_heights=heights,
            spill_active=spill_active,
        )
        states.append(state)
        previous_retained = retained

    return tuple(states), analytic_overflow_time, analytic_overflow_frame


def _rate_witness(
    branches: Sequence[BranchGeometry],
    final_height: float,
    states: Sequence[FrameState],
    pour_stop_frame: int,
) -> RateWitness:
    analysis_height = max(1.0, final_height * 0.55)
    widths = [width_at(branch, analysis_height) for branch in branches]
    narrow = min(range(len(branches)), key=lambda index: widths[index])
    wide = max(range(len(branches)), key=lambda index: widths[index])
    peaks: list[float] = []
    for branch_index in range(len(branches)):
        rises = [
            max(
                0.0,
                (states[frame].branch_heights[branch_index]
                 - states[frame - 1].branch_heights[branch_index])
                * config.FPS,
            )
            for frame in range(config.POUR_START_FRAME + 1, pour_stop_frame)
        ]
        peaks.append(max(rises, default=0.0))
    return RateWitness(
        narrow_branch_index=narrow,
        wide_branch_index=wide,
        analysis_height=analysis_height,
        narrow_width=widths[narrow],
        wide_width=widths[wide],
        inverse_area_response_ratio=widths[wide] / widths[narrow],
        narrow_peak_rise_per_second=peaks[narrow],
        wide_peak_rise_per_second=peaks[wide],
    )


def construct_scenario(candidate_index: int) -> Scenario:
    stratum = config.candidate_stratum(candidate_index)
    seed = config.candidate_seed(candidate_index)
    rng = CounterRNG(seed)
    branches, spill_branch = _build_branches(
        stratum.branch_count, stratum.difficulty, stratum.overflow, rng
    )
    initial_common, initial_volumes, initial_heights = _initial_state(
        branches, stratum.difficulty, stratum.outcome_slot, rng
    )
    capacity_height = min(branch.rim_height for branch in branches)
    capacity_volume = total_volume(branches, capacity_height)
    initial_total = sum(initial_volumes)

    analysis_height = capacity_height * 0.45
    widths = [width_at(branch, analysis_height) for branch in branches]
    pour_options = list(range(len(branches)))
    if spill_branch is not None:
        pour_options = [index for index in pour_options if index != spill_branch]
    pour_branch = min(pour_options, key=lambda index: widths[index])

    stop_frame = rng.randint(config.POUR_STOP_MIN_FRAME, config.POUR_STOP_MAX_FRAME)
    if stratum.overflow:
        final_retained = capacity_volume
        excess = capacity_volume * rng.uniform(0.055, 0.11)
        planned_injected = capacity_volume - initial_total + excess
        final_height = capacity_height
    else:
        final_height = capacity_height * rng.uniform(0.62, 0.84)
        final_retained = total_volume(branches, final_height)
        planned_injected = final_retained - initial_total
    duration = (stop_frame - config.POUR_START_FRAME) / float(config.FPS)
    flow_rate = planned_injected / duration
    pipe_start_x = 18.0 if branches[pour_branch].center_x > config.WIDTH / 2 else 366.0

    trajectory, overflow_time, overflow_frame = _simulate(
        branches,
        initial_volumes,
        pour_branch,
        spill_branch,
        pipe_start_x,
        stop_frame,
        flow_rate,
        final_retained,
    )
    witness = _rate_witness(branches, final_height, trajectory, stop_frame)
    scenario = Scenario(
        candidate_index=candidate_index,
        candidate_id=config.candidate_id(candidate_index),
        seed=seed,
        branch_count=stratum.branch_count,
        difficulty=stratum.difficulty,
        outcome="overflow" if stratum.overflow else "retained",
        branches=branches,
        pour_branch_index=pour_branch,
        spill_branch_index=spill_branch,
        pipe_start_x=pipe_start_x,
        pour_start_frame=config.POUR_START_FRAME,
        pour_stop_frame=stop_frame,
        flow_rate=flow_rate,
        planned_injected_volume=planned_injected,
        initial_common_height=initial_common,
        initial_branch_volumes=initial_volumes,
        initial_branch_heights=initial_heights,
        capacity_height=capacity_height,
        capacity_volume=capacity_volume,
        analytic_final_height=final_height,
        final_retained_volume=final_retained,
        analytic_overflow_time_seconds=overflow_time,
        analytic_overflow_frame=overflow_frame,
        trajectory=trajectory,
        rate_witness=witness,
    )
    validate_scenario(scenario)
    return scenario


def validate_scenario(scenario: Scenario) -> None:
    branches = scenario.branches
    if len(branches) != scenario.branch_count or not 2 <= len(branches) <= 5:
        raise ValueError("branch count violates Task_409 contract")
    for branch in branches:
        prior = -1.0
        for step in range(config.WIDTH_VALIDATION_SAMPLES):
            height = branch.rim_height * step / (config.WIDTH_VALIDATION_SAMPLES - 1)
            if width_at(branch, height) <= 0.0:
                raise ValueError("cross-section width is not strictly positive")
            volume = branch_volume(branch, height)
            if step > 0 and volume <= prior:
                raise ValueError("branch volume function is not strictly increasing")
            prior = volume

    capacity_height = min(branch.rim_height for branch in branches)
    if abs(capacity_height - scenario.capacity_height) > config.HEIGHT_TOLERANCE:
        raise ValueError("capacity height drift")
    if abs(total_volume(branches, capacity_height) - scenario.capacity_volume) > config.VOLUME_TOLERANCE:
        raise ValueError("capacity volume drift")
    if len(scenario.trajectory) != config.TOTAL_FRAMES:
        raise ValueError("trajectory frame count drift")

    previous_injected = -1.0
    for state in scenario.trajectory:
        if state.injected_volume + config.VOLUME_TOLERANCE < previous_injected:
            raise ValueError("injected volume is not monotonic")
        previous_injected = state.injected_volume
        if abs(sum(state.branch_volumes) - state.retained_volume) > config.VOLUME_TOLERANCE:
            raise ValueError("visible branch volumes do not conserve retained volume")
        solved = solve_common_height(branches, state.retained_volume)
        if abs(solved - state.equilibrium_height) > config.HEIGHT_TOLERANCE:
            raise ValueError("stored equilibrium height disagrees with independent root")
        for branch, volume, height in zip(
            branches, state.branch_volumes, state.branch_heights, strict=True
        ):
            if not -config.HEIGHT_TOLERANCE <= height <= branch.rim_height + config.HEIGHT_TOLERANCE:
                raise ValueError("visible branch height exceeds its rim")
            if abs(branch_volume(branch, height) - volume) > config.VOLUME_TOLERANCE:
                raise ValueError("stored branch height and volume disagree")

    cut = scenario.trajectory[config.INPUT_FRAMES - 1]
    if not cut.pouring:
        raise ValueError("Input must end while pouring remains active")
    if max(cut.branch_heights) - min(cut.branch_heights) < config.MIN_INPUT_CUT_LEVEL_SPREAD:
        raise ValueError("Input cut does not show visibly unequal branch levels")
    if scenario.difficulty == "hard":
        if max(scenario.initial_branch_heights) - min(scenario.initial_branch_heights) < 4.0:
            raise ValueError("hard initial state is not visibly non-equilibrium")
    else:
        if max(scenario.initial_branch_heights) - min(scenario.initial_branch_heights) > config.HEIGHT_TOLERANCE:
            raise ValueError("easy/medium initial state must be common-height")

    witness = scenario.rate_witness
    if witness.inverse_area_response_ratio < config.MIN_NARROW_WIDE_RESPONSE_RATIO:
        raise ValueError("narrow/wide inverse-area response contrast is insufficient")
    if witness.narrow_peak_rise_per_second <= witness.wide_peak_rise_per_second:
        raise ValueError("visible narrow branch does not rise faster than wide branch")

    monotonic_rise_end = (
        scenario.analytic_overflow_frame
        if scenario.analytic_overflow_frame is not None
        else scenario.pour_stop_frame
    )
    for frame_index in range(config.POUR_START_FRAME + 1, monotonic_rise_end):
        previous = scenario.trajectory[frame_index - 1]
        current = scenario.trajectory[frame_index]
        if any(
            after + config.HEIGHT_TOLERANCE < before
            for before, after in zip(
                previous.branch_heights, current.branch_heights, strict=True
            )
        ):
            raise ValueError("a branch descends during retained pre-capacity pouring")

    previous_spread = None
    for state in scenario.trajectory[scenario.pour_stop_frame :]:
        spread = max(state.branch_heights) - min(state.branch_heights)
        if (
            previous_spread is not None
            and spread > previous_spread + config.HEIGHT_TOLERANCE
        ):
            raise ValueError("post-pour branch spread does not converge monotonically")
        previous_spread = spread

    final_states = scenario.trajectory[config.FORCE_SETTLE_FRAME :]
    if len(final_states) != 10:
        raise ValueError("final static-frame count drift")
    for state in final_states:
        if state.pouring or state.spill_active:
            raise ValueError("final static interval still shows active pour/spill")
        if max(state.branch_heights) - min(state.branch_heights) > config.HEIGHT_TOLERANCE:
            raise ValueError("final branch heights are not exactly equal")
        if any(
            abs(height - scenario.analytic_final_height) > config.HEIGHT_TOLERANCE
            for height in state.branch_heights
        ):
            raise ValueError("final visible height disagrees with analytical solution")
        if abs(state.retained_volume - scenario.final_retained_volume) > config.VOLUME_TOLERANCE:
            raise ValueError("final retained volume drift")

    overflow_states = [
        state.frame_index
        for state in scenario.trajectory
        if state.spilled_volume > config.VOLUME_TOLERANCE
    ]
    if scenario.outcome == "overflow":
        if scenario.spill_branch_index is None or scenario.analytic_overflow_frame is None:
            raise ValueError("overflow scenario lacks its analytic event")
        minimum = min(branch.rim_height for branch in branches)
        shortest = [
            branch.branch_index
            for branch in branches
            if abs(branch.rim_height - minimum) <= config.HEIGHT_TOLERANCE
        ]
        if shortest != [scenario.spill_branch_index]:
            raise ValueError("overflow branch is not the unique lowest rim")
        if not overflow_states or overflow_states[0] != scenario.analytic_overflow_frame:
            raise ValueError("overflow frame disagrees with capacity crossing")
        expected_time = (
            config.POUR_START_FRAME / float(config.FPS)
            + (scenario.capacity_volume - sum(scenario.initial_branch_volumes))
            / scenario.flow_rate
        )
        if (
            scenario.analytic_overflow_time_seconds is None
            or abs(expected_time - scenario.analytic_overflow_time_seconds) > 1e-9
        ):
            raise ValueError("analytic overflow time drift")
    else:
        if scenario.spill_branch_index is not None or overflow_states:
            raise ValueError("retained scenario must never spill")
        solved_final = solve_common_height(branches, scenario.final_retained_volume)
        if abs(solved_final - scenario.analytic_final_height) > config.HEIGHT_TOLERANCE:
            raise ValueError("retained final height drift")
