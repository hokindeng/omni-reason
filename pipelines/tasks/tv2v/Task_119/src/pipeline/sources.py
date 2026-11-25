"""Discover Carla-RS and BS-RSC rolling/global-shutter pairs deterministically."""
from __future__ import annotations

import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_CARLA_INPUT = re.compile(r"^(\d{4})_rs\.png$")
_CARLA_TARGET = re.compile(r"^(\d{4})_gs_m\.png$")
_BSRSC_FRAME = re.compile(r"^(\d{5})\.png$")
_CARLA_FRAME_IDS = tuple(f"{index:04d}" for index in range(10))
_BSRSC_FRAME_IDS = tuple(f"{index:05d}" for index in range(50))
_SPLIT_RANK = {"train": 0, "val": 1, "test": 2}
_DATASET_RANK = {"Carla-RS": 0, "BS-RSC": 1}


@dataclass
class SceneSource:
    dataset: str
    split: str
    town: str | None
    scene: str
    archive_name: str
    frame_ids: tuple[str, ...]
    fps: float
    width: int
    height: int
    input_member: Callable[[str], str]
    target_member: Callable[[str], str]
    read_input: Callable[[str], bytes]
    read_target: Callable[[str], bytes]
    close: Callable[[], None] = lambda: None

    @property
    def stable_key(self) -> str:
        if self.town is not None:
            return f"{self.split}/{self.town}/{self.scene}"
        return f"{self.split}/{self.scene}"

    @property
    def sort_key(self) -> tuple[int, int, str, int, str]:
        prefix = "seq_" if self.town is not None else "Scene"
        token = self.scene.removeprefix(prefix)
        scene_number = int(token) if token.isdigit() else -1
        return (
            _DATASET_RANK[self.dataset],
            _SPLIT_RANK.get(self.split, 99),
            self.town or "",
            scene_number,
            self.scene,
        )


def _validate_ids(
    dataset: str,
    key: str,
    inputs: set[str],
    targets: set[str],
    expected_ids: tuple[str, ...],
) -> None:
    expected = set(expected_ids)
    if inputs != expected or targets != expected:
        raise ValueError(
            f"Invalid {dataset} scene {key}: expected paired frame IDs "
            f"{expected_ids[0]}..{expected_ids[-1]}; "
            f"inputs={sorted(inputs)}, targets={sorted(targets)}"
        )


def _carla_scene_parts(parent: PurePosixPath) -> tuple[str, str, str] | None:
    parts = parent.parts
    for index, part in enumerate(parts):
        if part in _SPLIT_RANK and len(parts) >= index + 3:
            split, town, scene = parts[index:index + 3]
            if town.startswith("Carla_town") and scene.startswith("seq_"):
                return split, town, scene
    return None


def _bsrsc_scene_parts(parent: PurePosixPath) -> tuple[str, str, str] | None:
    parts = parent.parts
    for index, part in enumerate(parts):
        if part in _SPLIT_RANK and len(parts) >= index + 3:
            split, scene, role = parts[index:index + 3]
            if scene.startswith("Scene") and role in {"RS", "GS"}:
                return split, scene, role
    return None


def _carla_from_zip(path: Path) -> list[SceneSource]:
    archive = zipfile.ZipFile(path)
    grouped: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    try:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"ZIP contains duplicate member names: {path}")
        for name in sorted(names):
            item = PurePosixPath(name)
            match = _CARLA_INPUT.match(item.name) or _CARLA_TARGET.match(item.name)
            if not match:
                continue
            identity = _carla_scene_parts(item.parent)
            if identity is None:
                continue
            role = "input" if _CARLA_INPUT.match(item.name) else "target"
            frames = grouped.setdefault(identity, {"input": {}, "target": {}})[role]
            if match.group(1) in frames:
                raise ValueError(f"Duplicate Carla-RS {role} frame: {name}")
            frames[match.group(1)] = name

        scenes: list[SceneSource] = []
        for (split, town, scene), roles in grouped.items():
            key = f"{split}/{town}/{scene}"
            _validate_ids(
                "Carla-RS", key, set(roles["input"]), set(roles["target"]), _CARLA_FRAME_IDS
            )
            scenes.append(SceneSource(
                dataset="Carla-RS",
                split=split,
                town=town,
                scene=scene,
                archive_name=path.name,
                frame_ids=_CARLA_FRAME_IDS,
                fps=20.0,
                width=640,
                height=448,
                input_member=lambda frame_id, roles=roles: roles["input"][frame_id],
                target_member=lambda frame_id, roles=roles: roles["target"][frame_id],
                read_input=lambda frame_id, roles=roles, archive=archive: archive.read(
                    roles["input"][frame_id]
                ),
                read_target=lambda frame_id, roles=roles, archive=archive: archive.read(
                    roles["target"][frame_id]
                ),
                close=archive.close,
            ))
        if not scenes:
            archive.close()
        return scenes
    except Exception:
        archive.close()
        raise


def _bsrsc_from_zip(path: Path) -> list[SceneSource]:
    archive = zipfile.ZipFile(path)
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    try:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"ZIP contains duplicate member names: {path}")
        for name in sorted(names):
            item = PurePosixPath(name)
            match = _BSRSC_FRAME.match(item.name)
            identity = _bsrsc_scene_parts(item.parent)
            if match is None or identity is None:
                continue
            split, scene, source_role = identity
            role = "input" if source_role == "RS" else "target"
            frames = grouped.setdefault((split, scene), {"input": {}, "target": {}})[role]
            if match.group(1) in frames:
                raise ValueError(f"Duplicate BS-RSC {role} frame: {name}")
            frames[match.group(1)] = name

        scenes: list[SceneSource] = []
        for (split, scene), roles in grouped.items():
            key = f"{split}/{scene}"
            _validate_ids(
                "BS-RSC", key, set(roles["input"]), set(roles["target"]), _BSRSC_FRAME_IDS
            )
            scenes.append(SceneSource(
                dataset="BS-RSC",
                split=split,
                town=None,
                scene=scene,
                archive_name="BS-RSC/archives/BS-RSC.zip",
                frame_ids=_BSRSC_FRAME_IDS,
                fps=25.0,
                width=1024,
                height=768,
                input_member=lambda frame_id, roles=roles: roles["input"][frame_id],
                target_member=lambda frame_id, roles=roles: roles["target"][frame_id],
                read_input=lambda frame_id, roles=roles, archive=archive: archive.read(
                    roles["input"][frame_id]
                ),
                read_target=lambda frame_id, roles=roles, archive=archive: archive.read(
                    roles["target"][frame_id]
                ),
                close=archive.close,
            ))
        if not scenes:
            archive.close()
        return scenes
    except Exception:
        archive.close()
        raise


def _carla_from_extracted(root: Path) -> list[SceneSource]:
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Path]]] = {}
    for path in sorted(root.rglob("*.png")):
        match = _CARLA_INPUT.match(path.name) or _CARLA_TARGET.match(path.name)
        if not match:
            continue
        identity = _carla_scene_parts(PurePosixPath(path.parent.relative_to(root).as_posix()))
        if identity is None:
            continue
        role = "input" if _CARLA_INPUT.match(path.name) else "target"
        frames = grouped.setdefault(identity, {"input": {}, "target": {}})[role]
        if match.group(1) in frames:
            raise ValueError(f"Duplicate extracted Carla-RS {role} frame: {path}")
        frames[match.group(1)] = path

    scenes: list[SceneSource] = []
    for (split, town, scene), roles in grouped.items():
        key = f"{split}/{town}/{scene}"
        _validate_ids(
            "Carla-RS", key, set(roles["input"]), set(roles["target"]), _CARLA_FRAME_IDS
        )
        archive_name = "carla_rs_test.zip" if split == "test" else "carla_rs_train.zip"
        scenes.append(SceneSource(
            dataset="Carla-RS",
            split=split,
            town=town,
            scene=scene,
            archive_name=archive_name,
            frame_ids=_CARLA_FRAME_IDS,
            fps=20.0,
            width=640,
            height=448,
            input_member=lambda frame_id: f"{frame_id}_rs.png",
            target_member=lambda frame_id: f"{frame_id}_gs_m.png",
            read_input=lambda frame_id, roles=roles: roles["input"][frame_id].read_bytes(),
            read_target=lambda frame_id, roles=roles: roles["target"][frame_id].read_bytes(),
        ))
    return scenes


def _bsrsc_from_extracted(root: Path) -> list[SceneSource]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Path]]] = {}
    for path in sorted(root.rglob("*.png")):
        match = _BSRSC_FRAME.match(path.name)
        identity = _bsrsc_scene_parts(PurePosixPath(path.parent.relative_to(root).as_posix()))
        if match is None or identity is None:
            continue
        split, scene, source_role = identity
        role = "input" if source_role == "RS" else "target"
        frames = grouped.setdefault((split, scene), {"input": {}, "target": {}})[role]
        if match.group(1) in frames:
            raise ValueError(f"Duplicate extracted BS-RSC {role} frame: {path}")
        frames[match.group(1)] = path

    scenes: list[SceneSource] = []
    for (split, scene), roles in grouped.items():
        key = f"{split}/{scene}"
        _validate_ids(
            "BS-RSC", key, set(roles["input"]), set(roles["target"]), _BSRSC_FRAME_IDS
        )
        scenes.append(SceneSource(
            dataset="BS-RSC",
            split=split,
            town=None,
            scene=scene,
            archive_name="BS-RSC/archives/BS-RSC.zip",
            frame_ids=_BSRSC_FRAME_IDS,
            fps=25.0,
            width=1024,
            height=768,
            input_member=lambda frame_id: f"RS/{frame_id}.png",
            target_member=lambda frame_id: f"GS/{frame_id}.png",
            read_input=lambda frame_id, roles=roles: roles["input"][frame_id].read_bytes(),
            read_target=lambda frame_id, roles=roles: roles["target"][frame_id].read_bytes(),
        ))
    return scenes


def discover_scenes(dataset_root: Path) -> list[SceneSource]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    extracted = (
        _carla_from_extracted(dataset_root) + _bsrsc_from_extracted(dataset_root)
        if dataset_root.is_dir() else []
    )
    by_key = {(scene.dataset, scene.stable_key): scene for scene in extracted}
    zip_paths = [dataset_root] if dataset_root.suffix.lower() == ".zip" else sorted(
        dataset_root.rglob("*.zip")
    )
    for zip_path in zip_paths:
        if zip_path.name in {"carla_rs_train.zip", "carla_rs_test.zip"}:
            zip_scenes = _carla_from_zip(zip_path)
        elif zip_path.name == "BS-RSC.zip":
            zip_scenes = _bsrsc_from_zip(zip_path)
        else:
            continue
        retained = False
        for scene in zip_scenes:
            key = (scene.dataset, scene.stable_key)
            if key not in by_key:
                by_key[key] = scene
                retained = True
        if zip_scenes and not retained:
            zip_scenes[0].close()

    scenes = sorted(by_key.values(), key=lambda scene: scene.sort_key)
    if not scenes:
        raise FileNotFoundError(f"No Carla-RS or BS-RSC scenes found under {dataset_root}")
    return scenes
