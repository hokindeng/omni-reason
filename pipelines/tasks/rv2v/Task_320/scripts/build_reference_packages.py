#!/usr/bin/env python3
"""Build private, self-contained Task320 embodiment Reference packages.

The source repositories must already be checked out at the revisions declared
below. This script never fetches a branch, downloads Raw video, writes S3, or
substitutes a placeholder for an unavailable embodiment.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from typing import Any
from xml.etree import ElementTree

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.reference_contract import (  # noqa: E402
    stable_mime_type,
    validate_reference_bundle,
)


class ReferenceBuildError(RuntimeError):
    """A pinned source cannot form a closed Reference package."""


REPOSITORIES: dict[str, dict[str, str]] = {
    "ability": {
        "directory": "ability-hand-api-34c9a93",
        "repository": "https://github.com/psyonicinc/ability-hand-api",
        "revision": "34c9a9324d3739d976e6de441e56ccefafd0000b",
        "license": "MIT",
        "license_file": "LICENSE",
    },
    "dexrobot": {
        "directory": "dexrobot-urdf-eb5ecde",
        "repository": "https://github.com/DexRobot/dexrobot_urdf",
        "revision": "eb5ecde3c71d5e88964d4bc37685bdaafea8e949",
        "license": "Apache-2.0",
        "license_file": "LICENSE",
    },
    "orcahand": {
        "directory": "orcahand-description-b9b349a",
        "repository": "https://github.com/orcahand/orcahand_description",
        "revision": "b9b349a21ee0238c62b6cf92ae7597027867adf8",
        "license": "MIT",
        "license_file": "LICENSE",
    },
    "revo2": {
        "directory": "revo2-description-92cc697",
        "repository": "https://github.com/BrainCoTech/revo2_description",
        "revision": "92cc697c7fa691db59404ce52344f3969a5ef7a6",
        "license": "Apache-2.0",
        "license_file": "LICENSE",
    },
    "rohand": {
        "directory": "rohand-urdf-363581e",
        "repository": "https://github.com/oymotion/rohand_urdf_ros2",
        "revision": "363581e2f05a16085cb08ae64a0350484b5cee77",
        "license": "MIT",
        "license_file": "LICENSE",
    },
    "leap": {
        "directory": "leap-hand-sim-150bc3d",
        "repository": "https://github.com/leap-hand/LEAP_Hand_Sim",
        "revision": "150bc3d4b61fd6619193ba5a8ef209f3609ced89",
        "license": "MIT",
        "license_file": "LICENSE.txt",
    },
    "dexco": {
        "directory": "dexcodesign-0b4aa33",
        "repository": "https://github.com/Randle-Github/DexCoDesign",
        "revision": "0b4aa335872c1dd8a5813055bd5f9d51f98c8b75",
        "license": "BSD-3-Clause",
        "license_file": "LICENSE",
    },
    "shadow": {
        "directory": "shadow-sr-common-172c3d9",
        "repository": "https://github.com/shadow-robot/sr_common",
        "revision": "172c3d9c3715ee75eb10dfe4ee57e26a342b4529",
        "license": "BSD-3-Clause",
        "license_file": "LICENSE",
    },
    "schunk": {
        "directory": "schunk-svh-9fe72b2",
        "repository": "https://github.com/SCHUNK-SE-Co-KG/schunk_svh_ros_driver",
        "revision": "9fe72b2bff01841ffd1c146db919efec08293e78",
        "license": "GPL-3.0-only",
        "license_file": "LICENSE",
    },
    "ur": {
        "directory": "ur-description-89bbe79",
        "repository": "https://github.com/UniversalRobots/Universal_Robots_ROS2_Description",
        "revision": "89bbe795f38a7ab00fb66fe8831dfff79dc99edf",
        "license": "BSD-3-Clause",
        "license_file": "LICENSE",
    },
    "xarm": {
        "directory": "xarm-ros-aad7e16",
        "repository": "https://github.com/xArm-Developer/xarm_ros",
        "revision": "aad7e1611c9c46eb719045414394bfdd42dcb0f8",
        "license": "BSD-3-Clause",
        "license_file": "LICENSE",
    },
    "franka": {
        "directory": "franka-ros-ddd2fff",
        "repository": "https://github.com/frankarobotics/franka_ros",
        "revision": "ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98",
        "license": "Apache-2.0",
        "license_file": "LICENSE",
    },
    "rm65": {
        "directory": "rm-models-bdb12ca",
        "repository": "https://github.com/RealManRobot/rm_models",
        "revision": "bdb12ca3db532cb677ae33fa94795ac9c1b01f98",
        "license": "Apache-2.0",
        "license_file": "LICENSE",
    },
    "handedit-render": {
        "directory": "handedit-reference-6445579",
        "repository": "https://github.com/HandEdit/HandEdit",
        "revision": "644557940e0bca000460da3a7bded1b93fb1e4a1",
        "license": "NOASSERTION",
        "license_file": "",
    },
}


HAND_MODELS: dict[str, dict[str, Any]] = {
    "ability": {
        "repository": "ability",
        "urdf": "URDF/ability_hand_right_large.urdf",
    },
    "allegro": {
        "repository": "dexco",
        "urdf": "assets/robot_hands/allegro_hand_v5/models/right.canonical.urdf",
        "license": "MIT",
        "license_file": "assets/robot_hands/allegro_hand_v5/LICENSE",
    },
    "dexhand021": {
        "repository": "dexrobot",
        "urdf": "urdf/dexhand021_right.urdf",
    },
    "leap": {
        "repository": "leap",
        "urdf": "assets/leap_hand/robot.urdf",
    },
    "orcahand": {
        "repository": "orcahand",
        "urdf": "v2/models/urdf/orcahand_right.urdf",
        "packages": {"orcahand_description": "."},
    },
    "revo2": {
        "repository": "revo2",
        "urdf": "urdf/revo2_right_hand.urdf",
        "packages": {"revo2_description": "."},
    },
    "rh56dfx": {
        "repository": "dexco",
        "urdf": "assets/robot_hands/direct_motor/inspire_rh56dfx/right/hand.urdf",
        "license": "MIT",
        "license_file": "assets/robot_hands/inspire_rh56dfx/LICENSE",
    },
    "rohand": {
        "repository": "rohand",
        "urdf": "urdf/rohand_right.urdf",
        "packages": {"rohand_urdf_ros2": "."},
    },
    "schunk-svh": {
        "repository": "dexco",
        "urdf": "assets/robot_hands/direct_motor/schunk_svh/right/hand.urdf",
        "license": "GPL-3.0-only",
        "license_repository": "schunk",
        "license_file": "LICENSE",
        "extra_notices": [
            ["dexco", "assets/robot_hands/schunk_svh/LICENSE-SPIDER"]
        ],
    },
    "shadow": {
        "repository": "dexco",
        "urdf": "assets/robot_hands/direct_motor/shadow_hand_e/right/hand.urdf",
        "license": "BSD-3-Clause",
        "license_file": "assets/robot_hands/shadow_hand_e/LICENSE",
    },
    "sharpa": {
        "repository": "dexco",
        "urdf": "assets/robot_hands/sharpa_wave_01/models/right.urdf",
        "license": "Apache-2.0",
        "license_file": "assets/robot_hands/sharpa_wave_01/LICENSE.txt",
        "extra_notices": [
            ["dexco", "assets/robot_hands/sharpa_wave_01/NOTICE.txt"]
        ],
    },
    "wuji": {
        "repository": "dexco",
        "urdf": "assets/robot_hands/wuji_hand_2/source/body/urdf/right.canonical.urdf",
        "license": "MIT",
        "license_file": "assets/robot_hands/wuji_hand_2/LICENSE",
    },
}


ARM_MODELS: dict[str, dict[str, Any]] = {
    "panda": {
        "repository": "franka",
        "urdf": "franka_gazebo/test/launch/panda-gazebo.urdf",
        "packages": {"franka_description": "franka_description"},
        "mount_link": "panda_link8",
    },
    "rm65": {
        "repository": "rm65",
        "urdf": "RM65/urdf/RM65-B/urdf/RM65-B.urdf",
        "packages": {"RM65-B": "RM65/urdf/RM65-B"},
        "mount_link": "link_6",
    },
    "ur5": {
        "repository": "ur",
        "xacro": "urdf/ur.urdf.xacro",
        "packages": {"ur_description": "."},
        "mappings": {"name": "ur5", "ur_type": "ur5"},
        "mount_link": "tool0",
    },
    "xarm7": {
        "repository": "xarm",
        "xacro": "xarm_description/urdf/xarm_device.urdf.xacro",
        "packages": {"xarm_description": "xarm_description"},
        "mappings": {
            "dof": "7",
            "robot_type": "xarm",
            "add_gripper": "false",
            "add_vacuum_gripper": "false",
            "add_bio_gripper": "false",
        },
        "mount_link": "link_eef",
    },
}


BUNDLES: dict[str, dict[str, str]] = {
    "hand-only/ability": {"hand": "ability"},
    "hand-only/allegro": {"hand": "allegro"},
    "hand-only/dexhand021": {"hand": "dexhand021"},
    "hand-only/leap": {"hand": "leap"},
    "hand-only/orcahand": {"hand": "orcahand"},
    "hand-only/revo2": {"hand": "revo2"},
    "hand-only/rh56dfx": {"hand": "rh56dfx"},
    "hand-only/rohand": {"hand": "rohand"},
    "hand-only/schunk-svh": {"hand": "schunk-svh"},
    "hand-only/shadow": {"hand": "shadow"},
    "hand-only/sharpa": {"hand": "sharpa"},
    "hand-only/wuji": {"hand": "wuji"},
    "hand-arm/panda-allegro": {"arm": "panda", "hand": "allegro"},
    "hand-arm/rm65-brainco": {"arm": "rm65", "hand": "revo2"},
    "hand-arm/ur5-schunk-hand": {"arm": "ur5", "hand": "schunk-svh"},
    "hand-arm/ur5-shadow-hand": {"arm": "ur5", "hand": "shadow"},
    "hand-arm/ur5-wuji": {"arm": "ur5", "hand": "wuji"},
    "hand-arm/xarm-ability": {"arm": "xarm7", "hand": "ability"},
    "hand-arm/xarm-leap": {"arm": "xarm7", "hand": "leap"},
}


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_repository(source_root: Path, name: str) -> tuple[dict[str, str], Path]:
    spec = REPOSITORIES[name]
    root = (source_root / spec["directory"]).resolve()
    if not root.is_dir():
        raise ReferenceBuildError(f"pinned repository is missing: {name}")
    return spec, root


def package_roots(source_root: Path, model: dict[str, Any]) -> dict[str, Path]:
    _, repository_root = source_repository(source_root, model["repository"])
    return {
        package: (repository_root / relative).resolve()
        for package, relative in model.get("packages", {}).items()
    }


def load_model(source_root: Path, model: dict[str, Any]) -> tuple[ElementTree.Element, Path]:
    _, repository_root = source_repository(source_root, model["repository"])
    relative = model.get("urdf") or model.get("xacro")
    model_path = (repository_root / relative).resolve()
    if not model_path.is_file() or not model_path.is_relative_to(repository_root):
        raise ReferenceBuildError(f"model source is missing or escaped: {model_path}")
    if "xacro" not in model:
        return ElementTree.parse(model_path).getroot(), model_path

    import xacro
    import xacro.substitution_args

    roots = package_roots(source_root, model)

    def resolve_package(package: str) -> str:
        try:
            return str(roots[package])
        except KeyError as error:
            raise ReferenceBuildError(f"undeclared xacro package: {package}") from error

    xacro.substitution_args._eval_find = resolve_package
    document = xacro.process_file(
        str(model_path),
        mappings={str(key): str(value) for key, value in model.get("mappings", {}).items()},
    )
    return ElementTree.fromstring(document.toxml()), model_path


def resolve_dependency(
    value: str,
    *,
    model_path: Path,
    repository_root: Path,
    packages: dict[str, Path],
) -> Path:
    if value.startswith("package://"):
        package_value = value[len("package://") :]
        package, separator, relative = package_value.partition("/")
        if not separator or package not in packages:
            raise ReferenceBuildError(f"undeclared package dependency: {value}")
        path = (packages[package] / relative).resolve()
    else:
        pure = PurePosixPath(value)
        if pure.is_absolute() or value.startswith(("file://", "http://", "https://")):
            raise ReferenceBuildError(f"non-portable asset dependency: {value}")
        path = (model_path.parent / pure.as_posix()).resolve()
    if not path.is_file() or not path.is_relative_to(repository_root):
        raise ReferenceBuildError(f"asset dependency is missing or escaped: {value} -> {path}")
    return path


def lfs_pointer(path: Path) -> bool:
    return path.stat().st_size < 1024 and path.read_bytes().startswith(
        b"version https://git-lfs.github.com/spec/v1"
    )


def materialized_payload(path: Path, repository_root: Path) -> Path:
    """Resolve a checked-out Git LFS pointer through the pinned local object store."""
    if not lfs_pointer(path):
        return path
    text = path.read_text(encoding="utf-8")
    oid_match = re.search(r"^oid sha256:([0-9a-f]{64})$", text, re.MULTILINE)
    size_match = re.search(r"^size ([0-9]+)$", text, re.MULTILINE)
    if oid_match is None or size_match is None:
        raise ReferenceBuildError(f"invalid Git LFS pointer: {path}")
    oid = oid_match.group(1)
    expected_size = int(size_match.group(1))
    payload = repository_root / ".git/lfs/objects" / oid[:2] / oid[2:4] / oid
    if not payload.is_file():
        raise ReferenceBuildError(f"Git LFS payload was not fetched: {path} ({oid})")
    if payload.stat().st_size != expected_size or sha256_path(payload) != oid:
        raise ReferenceBuildError(f"Git LFS payload identity differs: {path} ({oid})")
    return payload


def copy_dependencies(
    root: ElementTree.Element,
    *,
    role: str,
    model: dict[str, Any],
    model_path: Path,
    source_root: Path,
    output_root: Path,
) -> None:
    _, repository_root = source_repository(source_root, model["repository"])
    packages = package_roots(source_root, model)
    copied: dict[Path, str] = {}

    def copy_asset(source: Path) -> str:
        source = source.resolve()
        if source in copied:
            return copied[source]
        if not source.is_file() or not source.is_relative_to(repository_root):
            raise ReferenceBuildError(f"recursive asset escaped repository: {source}")
        payload = materialized_payload(source, repository_root)
        source_digest = sha256_path(payload)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.name)
        relative = f"assets/{role}/{source_digest[:16]}-{safe_name}"
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ReferenceBuildError(f"refusing to overwrite Reference asset: {destination}")
        copied[source] = relative

        suffix = source.suffix.lower()
        if suffix in {".obj", ".mtl"}:
            lines = payload.read_text(encoding="utf-8", errors="strict").splitlines()
            rewritten: list[str] = []
            for line in lines:
                stripped = line.strip()
                key = stripped.split(maxsplit=1)[0].lower() if stripped else ""
                values: list[str] = []
                if key == "mtllib":
                    values = stripped.split()[1:]
                elif suffix == ".mtl" and key.startswith("map_") and len(stripped.split()) >= 2:
                    values = [stripped.split()[-1]]
                if not values:
                    rewritten.append(line)
                    continue
                mapped = []
                for value in values:
                    dependency = (source.parent / value).resolve()
                    dependency_relative = copy_asset(dependency)
                    mapped.append(PurePosixPath(dependency_relative).name)
                prefix = line[: len(line) - len(line.lstrip())]
                if key == "mtllib":
                    rewritten.append(f"{prefix}mtllib {' '.join(mapped)}")
                else:
                    tokens = stripped.split()
                    tokens[-1] = mapped[0]
                    rewritten.append(prefix + " ".join(tokens))
            destination.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
        elif suffix == ".dae":
            tree = ElementTree.parse(payload)
            changed = False
            for element in tree.getroot().iter():
                if element.tag.rsplit("}", 1)[-1] != "init_from" or not element.text:
                    continue
                value = element.text.strip()
                if not value or value.startswith("#"):
                    continue
                dependency = (source.parent / value).resolve()
                if not dependency.is_file():
                    continue
                dependency_relative = copy_asset(dependency)
                element.text = PurePosixPath(dependency_relative).name
                changed = True
            if changed:
                tree.write(destination, encoding="utf-8", xml_declaration=True)
            else:
                shutil.copyfile(payload, destination)
        else:
            shutil.copyfile(payload, destination)
        return relative

    for tag in ("mesh", "texture"):
        for element in root.iter(tag):
            value = element.attrib.get("filename")
            if value:
                source = resolve_dependency(
                    value,
                    model_path=model_path,
                    repository_root=repository_root,
                    packages=packages,
                )
                element.attrib["filename"] = copy_asset(source)


def filtered_model(root: ElementTree.Element) -> ElementTree.Element:
    result = ElementTree.Element("robot", {"name": root.attrib.get("name", "robot")})
    for child in root:
        if child.tag.rsplit("}", 1)[-1] in {"link", "joint", "material"}:
            result.append(copy.deepcopy(child))
    links = {element.attrib["name"] for element in result.findall("link")}
    for joint in list(result.findall("joint")):
        parent = joint.find("parent")
        child = joint.find("child")
        if (
            parent is None
            or child is None
            or parent.attrib.get("link") not in links
            or child.attrib.get("link") not in links
        ):
            result.remove(joint)
    return result


def root_link(root: ElementTree.Element) -> str:
    links = {element.attrib["name"] for element in root.findall("link")}
    children = {
        child.attrib["link"]
        for joint in root.findall("joint")
        for child in [joint.find("child")]
        if child is not None and child.attrib.get("link") in links
    }
    roots = sorted(links - children)
    if len(roots) != 1:
        raise ReferenceBuildError(f"model does not have exactly one root link: {roots}")
    return roots[0]


def namespaced(root: ElementTree.Element, prefix: str) -> ElementTree.Element:
    root = copy.deepcopy(root)
    link_names = {element.attrib["name"] for element in root.findall("link")}
    joint_names = {element.attrib["name"] for element in root.findall("joint")}
    material_names = {element.attrib["name"] for element in root.findall("material")}
    for element in root.findall("link"):
        element.attrib["name"] = prefix + element.attrib["name"]
    for element in root.findall("joint"):
        element.attrib["name"] = prefix + element.attrib["name"]
        parent = element.find("parent")
        child = element.find("child")
        if parent is not None and parent.attrib.get("link") in link_names:
            parent.attrib["link"] = prefix + parent.attrib["link"]
        if child is not None and child.attrib.get("link") in link_names:
            child.attrib["link"] = prefix + child.attrib["link"]
        mimic = element.find("mimic")
        if mimic is not None and mimic.attrib.get("joint") in joint_names:
            mimic.attrib["joint"] = prefix + mimic.attrib["joint"]
    for element in root.iter("material"):
        if element.attrib.get("name") in material_names:
            element.attrib["name"] = prefix + element.attrib["name"]
    return root


def merge_models(
    arm: ElementTree.Element,
    hand: ElementTree.Element,
    *,
    mount_link: str,
    robot_name: str,
) -> ElementTree.Element:
    arm = filtered_model(arm)
    hand = namespaced(filtered_model(hand), "hand_")
    arm_links = {element.attrib["name"] for element in arm.findall("link")}
    if mount_link not in arm_links:
        raise ReferenceBuildError(f"arm mount link is absent: {mount_link}")
    hand_root = root_link(hand)
    result = ElementTree.Element("robot", {"name": robot_name})
    for component in (arm, hand):
        for child in component:
            result.append(copy.deepcopy(child))
    joint = ElementTree.SubElement(result, "joint", {"name": "task320_hand_mount", "type": "fixed"})
    ElementTree.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ElementTree.SubElement(joint, "parent", {"link": mount_link})
    ElementTree.SubElement(joint, "child", {"link": hand_root})
    root_link(result)
    return result


def source_entry(
    source_root: Path,
    output_root: Path,
    *,
    role: str,
    model: dict[str, Any],
) -> dict[str, str]:
    geometry_repository = model["repository"]
    geometry_spec, _ = source_repository(source_root, geometry_repository)
    license_repository = model.get("license_repository", geometry_repository)
    license_spec, license_root = source_repository(source_root, license_repository)
    license_relative = model.get("license_file", license_spec["license_file"])
    license_source = (license_root / license_relative).resolve()
    if not license_source.is_file() or not license_source.is_relative_to(license_root):
        raise ReferenceBuildError(f"license source is missing: {license_source}")
    license_name = f"licenses/{role}-{license_repository}-LICENSE.txt"
    license_destination = output_root / license_name
    license_destination.parent.mkdir(parents=True, exist_ok=True)
    if license_destination.exists():
        raise ReferenceBuildError(f"refusing to overwrite license: {license_destination}")
    shutil.copyfile(license_source, license_destination)
    for index, (notice_repository, notice_relative) in enumerate(
        model.get("extra_notices", []),
        start=1,
    ):
        _, notice_root = source_repository(source_root, notice_repository)
        notice_source = (notice_root / notice_relative).resolve()
        notice_destination = output_root / f"licenses/{role}-NOTICE-{index}.txt"
        shutil.copyfile(notice_source, notice_destination)
    entry = {
        "role": role,
        "repository": geometry_spec["repository"],
        "revision": geometry_spec["revision"],
        "license": model.get("license", geometry_spec["license"]),
        "license_path": license_name,
    }
    if license_repository != geometry_repository:
        entry["license_repository"] = license_spec["repository"]
        entry["license_revision"] = license_spec["revision"]
    return entry


def asset_identity(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    return {
        "path": relative,
        "mime_type": stable_mime_type(relative),
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def build_bundle(
    source_root: Path,
    output_parent: Path,
    roster_by_id: dict[str, dict[str, Any]],
    embodiment_id: str,
    components: dict[str, str],
) -> dict[str, Any]:
    bundle_root = output_parent / embodiment_id
    if bundle_root.exists():
        raise ReferenceBuildError(f"refusing to overwrite Reference bundle: {bundle_root}")
    bundle_root.mkdir(parents=True)

    hand_model = HAND_MODELS[components["hand"]]
    hand_root, hand_path = load_model(source_root, hand_model)
    copy_dependencies(
        hand_root,
        role="hand",
        model=hand_model,
        model_path=hand_path,
        source_root=source_root,
        output_root=bundle_root,
    )
    sources = [
        source_entry(
            source_root,
            bundle_root,
            role="geometry-hand",
            model=hand_model,
        )
    ]

    if "arm" in components:
        arm_model = ARM_MODELS[components["arm"]]
        arm_root, arm_path = load_model(source_root, arm_model)
        copy_dependencies(
            arm_root,
            role="arm",
            model=arm_model,
            model_path=arm_path,
            source_root=source_root,
            output_root=bundle_root,
        )
        robot_root = merge_models(
            arm_root,
            hand_root,
            mount_link=arm_model["mount_link"],
            robot_name=embodiment_id.replace("/", "_"),
        )
        sources.insert(
            0,
            source_entry(
                source_root,
                bundle_root,
                role="geometry-arm",
                model=arm_model,
            ),
        )
    else:
        robot_root = filtered_model(hand_root)
        robot_root.attrib["name"] = embodiment_id.replace("/", "_")
        root_link(robot_root)

    ElementTree.ElementTree(robot_root).write(
        bundle_root / "robot.urdf",
        encoding="utf-8",
        xml_declaration=True,
    )

    render_spec, render_root = source_repository(source_root, "handedit-render")
    render_relative = roster_by_id[embodiment_id]["canonical_render_path"]
    render_source = (render_root / render_relative).resolve()
    if not render_source.is_file() or not render_source.is_relative_to(render_root):
        raise ReferenceBuildError(f"canonical render is missing: {render_source}")
    shutil.copyfile(render_source, bundle_root / "canonical_render.png")
    render_notice = bundle_root / "licenses/visual-identity-render-NOASSERTION.txt"
    render_notice.parent.mkdir(parents=True, exist_ok=True)
    render_notice.write_text(
        "HandEdit reference-render repository commit "
        f"{render_spec['revision']} declares no repository-level LICENSE.\n"
        "This canonical render is retained only for private internal Task320 "
        "technical review. Public or anonymous publication and downstream "
        "distribution are prohibited. This notice is provenance metadata, "
        "not a license grant.\n",
        encoding="utf-8",
    )
    sources.append(
        {
            "role": "visual-identity-render",
            "repository": render_spec["repository"],
            "revision": render_spec["revision"],
            "license": "NOASSERTION",
            "license_path": render_notice.relative_to(bundle_root).as_posix(),
            "authorization": "private-internal-only; no public or downstream distribution",
        }
    )

    assets = sorted(
        [
            asset_identity(path, bundle_root)
            for path in bundle_root.rglob("*")
            if path.is_file() and path.name != "embodiment.json"
        ],
        key=lambda item: item["path"],
    )
    manifest = {
        "schema_version": "task320-embodiment-reference/1",
        "embodiment_id": embodiment_id,
        "replacement_scope": embodiment_id.split("/", 1)[0],
        "sources": sources,
        "assets": assets,
    }
    (bundle_root / "embodiment.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validate_reference_bundle(bundle_root, embodiment_id)
    return {
        "embodiment_id": embodiment_id,
        "asset_count": len(assets),
        "bytes": sum(int(asset["bytes"]) for asset in assets),
        "manifest_sha256": sha256_path(bundle_root / "embodiment.json"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output root: {args.output}")
    roster = json.loads(args.roster.read_text(encoding="utf-8"))
    roster_by_id = {item["id"]: item for item in roster["embodiments"]}
    missing = sorted(set(BUNDLES) - set(roster_by_id))
    if missing:
        raise ReferenceBuildError(f"bundle IDs are absent from roster: {missing}")
    args.output.mkdir(parents=True)
    results = [
        build_bundle(
            args.source_root.resolve(),
            args.output.resolve(),
            roster_by_id,
            embodiment_id,
            BUNDLES[embodiment_id],
        )
        for embodiment_id in sorted(BUNDLES)
    ]
    summary = {
        "schema_version": "task320-reference-build-summary/1",
        "status": "PARTIAL_REFERENCE_SET_COMPLETE",
        "bundle_count": len(results),
        "bundles": results,
        "intentionally_unavailable": [
            "hand-only/rh5dg2",
            "hand-arm/ur5-rh5dg2",
        ],
    }
    (args.output / "build-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
