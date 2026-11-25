"""Minimal deterministic parser and forward kinematics for CMU ASF/AMC files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Bone:
    name: str
    direction: tuple[float, float, float]
    length: float
    axis_angles: tuple[float, float, float]
    axis_order: str
    dof: tuple[str, ...]


@dataclass(frozen=True)
class Skeleton:
    bones: dict[str, Bone]
    parents: dict[str, str]
    order: tuple[str, ...]
    root_order: tuple[str, ...]
    root_axis_order: str
    root_position: tuple[float, float, float]
    root_orientation: tuple[float, float, float]


@dataclass(frozen=True)
class Motion:
    frames: tuple[dict[str, tuple[float, ...]], ...]


def _tokens(line: str) -> list[str]:
    return line.strip().split()


def parse_asf(text: str) -> Skeleton:
    lines = [line.strip() for line in text.replace("\r", "").splitlines()]
    root: dict[str, tuple[str, ...]] = {}
    bones: dict[str, Bone] = {}
    parents: dict[str, str] = {}
    section = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith(":"):
            section = line[1:].lower()
            continue
        if section == "root":
            parts = _tokens(line)
            if parts and parts[0] in {"order", "axis", "position", "orientation"}:
                root[parts[0]] = tuple(parts[1:])
            continue
        if section == "bonedata" and line.lower() == "begin":
            fields: dict[str, tuple[str, ...]] = {}
            while index < len(lines):
                current = lines[index]
                index += 1
                if not current or current.startswith("#"):
                    continue
                parts = _tokens(current)
                if not parts:
                    continue
                if parts[0].lower() == "end":
                    break
                if parts[0].lower() in {"name", "direction", "length", "axis", "dof"}:
                    fields[parts[0].lower()] = tuple(parts[1:])
            required = {"name", "direction", "length", "axis"}
            if not required.issubset(fields):
                raise ValueError(f"incomplete ASF bone: {sorted(fields)}")
            name = fields["name"][0]
            bones[name] = Bone(
                name=name,
                direction=tuple(float(value) for value in fields["direction"]),
                length=float(fields["length"][0]),
                axis_angles=tuple(float(value) for value in fields["axis"][:3]),
                axis_order=fields["axis"][3].upper(),
                dof=tuple(value.lower() for value in fields.get("dof", ())),
            )
            continue
        if section == "hierarchy" and line.lower() not in {"begin", "end"}:
            parts = _tokens(line)
            if len(parts) >= 2:
                for child in parts[1:]:
                    if child in parents:
                        raise ValueError(f"duplicate ASF parent for {child}")
                    parents[child] = parts[0]

    if set(parents) != set(bones):
        missing = sorted(set(bones) - set(parents))
        extra = sorted(set(parents) - set(bones))
        raise ValueError(f"ASF hierarchy/bone mismatch: missing={missing}, extra={extra}")
    required_root = {"order", "axis", "position", "orientation"}
    if not required_root.issubset(root):
        raise ValueError(f"incomplete ASF root: {sorted(root)}")
    ordered: list[str] = []
    pending = set(bones)
    while pending:
        ready = sorted(name for name in pending if parents[name] == "root" or parents[name] in ordered)
        if not ready:
            raise ValueError("ASF hierarchy is cyclic or disconnected")
        ordered.extend(ready)
        pending.difference_update(ready)
    return Skeleton(
        bones=bones,
        parents=parents,
        order=tuple(ordered),
        root_order=tuple(value.lower() for value in root["order"]),
        root_axis_order=root["axis"][0].upper(),
        root_position=tuple(float(value) for value in root["position"]),
        root_orientation=tuple(float(value) for value in root["orientation"]),
    )


def parse_amc(text: str) -> Motion:
    frames: list[dict[str, tuple[float, ...]]] = []
    current: dict[str, tuple[float, ...]] | None = None
    expected_number = 1
    for raw_line in text.replace("\r", "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(":"):
            continue
        if line.isdigit():
            number = int(line)
            if number != expected_number:
                raise ValueError(f"non-contiguous AMC frame: expected {expected_number}, found {number}")
            if current is not None:
                frames.append(current)
            current = {}
            expected_number += 1
            continue
        if current is None:
            raise ValueError("AMC channel row appeared before the first frame")
        parts = _tokens(line)
        name = parts[0]
        if name in current:
            raise ValueError(f"duplicate AMC joint row: {name}")
        current[name] = tuple(float(value) for value in parts[1:])
    if current is not None:
        frames.append(current)
    if not frames:
        raise ValueError("AMC contains no frames")
    if any("root" not in frame for frame in frames):
        raise ValueError("AMC frame is missing root channels")
    return Motion(frames=tuple(frames))


def _euler(order: str, angles: list[float] | tuple[float, ...]) -> Rotation:
    if not order:
        return Rotation.identity()
    return Rotation.from_euler(order.upper(), angles, degrees=True)


def forward_kinematics(
    skeleton: Skeleton,
    motion: Motion,
    start: int,
    end: int,
) -> tuple[list[str], list[tuple[int, int]], np.ndarray]:
    if start < 0 or end > len(motion.frames) or start >= end:
        raise ValueError("invalid AMC frame window")
    names = ["root", *skeleton.order]
    indices = {name: index for index, name in enumerate(names)}
    edges = [(indices[skeleton.parents[name]], indices[name]) for name in skeleton.order]
    positions = np.zeros((end - start, len(names), 3), dtype=np.float64)
    static_root = _euler(skeleton.root_axis_order, skeleton.root_orientation)
    axis_rotations = {
        name: _euler(bone.axis_order, bone.axis_angles)
        for name, bone in skeleton.bones.items()
    }
    origin: np.ndarray | None = None
    for output_index, frame in enumerate(motion.frames[start:end]):
        root_values = frame["root"]
        if len(root_values) != len(skeleton.root_order):
            raise ValueError("AMC root channel count does not match ASF root order")
        translation = np.asarray(skeleton.root_position, dtype=np.float64)
        root_axes: list[str] = []
        root_angles: list[float] = []
        for channel, value in zip(skeleton.root_order, root_values):
            if channel.startswith("t"):
                translation["xyz".index(channel[1])] += value
            elif channel.startswith("r"):
                root_axes.append(channel[1])
                root_angles.append(value)
        if origin is None:
            origin = translation.copy()
        positions[output_index, 0] = translation - origin
        rotations: dict[str, Rotation] = {
            "root": static_root * _euler("".join(root_axes), root_angles)
        }
        for name in skeleton.order:
            bone = skeleton.bones[name]
            values = frame.get(name, ())
            if len(values) != len(bone.dof):
                raise ValueError(f"AMC/ASF channel mismatch for {name}")
            motion_axes = "".join(channel[1] for channel in bone.dof)
            coordinate = axis_rotations[name]
            local = coordinate * _euler(motion_axes, values) * coordinate.inv()
            parent = skeleton.parents[name]
            parent_index = indices[parent]
            positions[output_index, indices[name]] = (
                positions[output_index, parent_index]
                + rotations[parent].apply(np.asarray(bone.direction) * bone.length)
            )
            rotations[name] = rotations[parent] * local
    return names, edges, positions
