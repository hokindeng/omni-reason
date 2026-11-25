"""Self-contained target-embodiment Reference validation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree

from .config import SCOPES

TASK_ROOT = Path(__file__).resolve().parents[2]
ROSTER_PATH = TASK_ROOT / "design/2026-08-23_embodiment-roster.json"
DIGEST = re.compile(r"^[0-9a-f]{64}$")
MIME_BY_SUFFIX = {
    ".urdf": "application/xml",
    ".xml": "application/xml",
    ".obj": "model/obj",
    ".stl": "model/stl",
    ".dae": "model/vnd.collada+xml",
    ".gltf": "model/gltf+json",
    ".glb": "model/gltf-binary",
    ".mtl": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
    ".txt": "text/plain",
}


class ReferenceContractError(ValueError):
    """A target embodiment Reference is incomplete or identity-ambiguous."""


def _canonical_alias(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def load_roster(path: Path = ROSTER_PATH) -> dict[str, Any]:
    roster = json.loads(path.read_text(encoding="utf-8"))
    if roster.get("schema_version") != "task320-embodiment-roster/1":
        raise ReferenceContractError("embodiment roster schema differs")
    items = roster.get("embodiments")
    if not isinstance(items, list) or len(items) != 26:
        raise ReferenceContractError("embodiment roster must contain exactly 26 entries")
    ids: set[str] = set()
    aliases: set[tuple[str, str]] = set()
    render_paths: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ReferenceContractError("roster entry must be an object")
        embodiment_id = item.get("id")
        scope = item.get("scope")
        render_path = item.get("canonical_render_path")
        if not isinstance(embodiment_id, str) or embodiment_id in ids:
            raise ReferenceContractError("roster embodiment ID is missing or duplicated")
        if scope not in SCOPES or not embodiment_id.startswith(f"{scope}/"):
            raise ReferenceContractError(f"roster scope differs: {embodiment_id}")
        if not isinstance(render_path, str) or render_path in render_paths:
            raise ReferenceContractError("canonical render path is missing or duplicated")
        ids.add(embodiment_id)
        render_paths.add(render_path)
        for alias in item.get("aliases", []):
            key = (scope, _canonical_alias(str(alias)))
            if not key[1] or key in aliases:
                raise ReferenceContractError(f"roster alias is empty or duplicated: {key}")
            aliases.add(key)
    return roster


def _target_name_from_source_path(source_path: str) -> str:
    pure = PurePosixPath(source_path)
    try:
        marker = pure.parts.index("sequence_shards")
        target_directory = pure.parts[marker + 1]
    except (ValueError, IndexError) as error:
        raise ReferenceContractError(
            "source path does not expose a target directory after sequence_shards/"
        ) from error
    return target_directory.replace("_", " ")


def resolve_embodiment(
    scope: str,
    raw_target_name: str,
    *,
    source_path: str | None = None,
) -> dict[str, Any]:
    if scope not in SCOPES:
        raise ReferenceContractError(f"invalid replacement scope: {scope}")
    alias = _canonical_alias(raw_target_name)
    if alias == "target robot":
        if source_path is None:
            raise ReferenceContractError(
                "generic target name requires the immutable source path"
            )
        alias = _canonical_alias(_target_name_from_source_path(source_path))
    matches = [
        item
        for item in load_roster()["embodiments"]
        if item["scope"] == scope
        and alias in {_canonical_alias(value) for value in item["aliases"]}
    ]
    if len(matches) != 1:
        raise ReferenceContractError(
            f"target name must resolve to exactly one {scope} embodiment: "
            f"{raw_target_name!r} ({source_path!r})"
        )
    return matches[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_mime_type(relative: str) -> str:
    """Return a host-independent MIME type for declared robot assets."""
    suffix = PurePosixPath(relative).suffix.lower()
    if suffix not in MIME_BY_SUFFIX:
        raise ReferenceContractError(f"Reference asset suffix is not declared: {relative}")
    return MIME_BY_SUFFIX[suffix]


def _safe_relative(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ReferenceContractError(f"{field} must be a non-empty relative path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or value.startswith(("package://", "file://")):
        raise ReferenceContractError(f"{field} escapes the Reference root")
    return pure.as_posix()


def _urdf_dependencies(path: Path) -> set[str]:
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as error:
        raise ReferenceContractError(f"invalid URDF XML: {error}") from error
    dependencies: set[str] = set()
    for tag in ("mesh", "texture"):
        for element in root.iter(tag):
            if "filename" in element.attrib:
                dependencies.add(_safe_relative(element.attrib["filename"], f"URDF {tag}"))
    return dependencies


def _validate_kinematic_tree(path: Path) -> None:
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as error:
        raise ReferenceContractError(f"invalid URDF XML: {error}") from error
    links = {
        element.attrib["name"]
        for element in root.findall("link")
        if element.attrib.get("name")
    }
    if not links:
        raise ReferenceContractError("Reference URDF contains no links")
    children_by_parent: dict[str, set[str]] = {link: set() for link in links}
    parent_by_child: dict[str, str] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        parent_name = parent.attrib.get("link") if parent is not None else None
        child_name = child.attrib.get("link") if child is not None else None
        if parent_name not in links or child_name not in links:
            raise ReferenceContractError("Reference URDF joint references an absent link")
        if child_name in parent_by_child:
            raise ReferenceContractError("Reference URDF link has multiple parents")
        parent_by_child[child_name] = parent_name
        children_by_parent[parent_name].add(child_name)
    roots = sorted(links - set(parent_by_child))
    if len(roots) != 1:
        raise ReferenceContractError(
            f"Reference URDF must contain exactly one kinematic root: {roots}"
        )
    reachable: set[str] = set()
    pending = [roots[0]]
    while pending:
        link = pending.pop()
        if link in reachable:
            raise ReferenceContractError("Reference URDF kinematic graph contains a cycle")
        reachable.add(link)
        pending.extend(sorted(children_by_parent[link], reverse=True))
    if reachable != links:
        raise ReferenceContractError("Reference URDF contains disconnected links")


def _nested_asset_path(owner: str, value: str, field: str) -> str:
    value = value.strip()
    if not value or value.startswith(("#", "data:")):
        raise ReferenceContractError(f"{field} is empty or embedded")
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or ".." in pure.parts
        or value.startswith(("package://", "file://", "http://", "https://"))
    ):
        raise ReferenceContractError(f"{field} escapes the Reference root")
    return (PurePosixPath(owner).parent / pure).as_posix()


def _secondary_asset_dependencies(path: Path, relative: str) -> set[str]:
    suffix = path.suffix.lower()
    dependencies: set[str] = set()
    if suffix in {".obj", ".mtl"}:
        for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tokens = stripped.split()
            key = tokens[0].lower()
            values: list[str] = []
            if key == "mtllib":
                values = tokens[1:]
            elif suffix == ".mtl" and key.startswith("map_") and len(tokens) >= 2:
                values = [tokens[-1]]
            for value in values:
                dependencies.add(
                    _nested_asset_path(relative, value, f"{relative} dependency")
                )
    elif suffix == ".dae":
        try:
            root = ElementTree.parse(path).getroot()
        except ElementTree.ParseError as error:
            raise ReferenceContractError(f"invalid COLLADA XML: {relative}: {error}") from error
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1] != "init_from" or not element.text:
                continue
            value = element.text.strip()
            if not value or value.startswith(("#", "data:")):
                continue
            suffix = PurePosixPath(value).suffix.lower()
            if suffix in MIME_BY_SUFFIX:
                dependencies.add(
                    _nested_asset_path(relative, value, f"{relative} COLLADA dependency")
                )
    return dependencies


def _is_lfs_pointer(path: Path) -> bool:
    return path.stat().st_size < 1024 and path.read_bytes().startswith(
        b"version https://git-lfs.github.com/spec/v1"
    )


def validate_reference_bundle(root: Path, expected_embodiment_id: str) -> dict[str, Any]:
    """Validate identities, kinematics, and recursive asset path closure."""
    root = root.resolve()
    manifest_path = root / "embodiment.json"
    if not manifest_path.is_file():
        raise ReferenceContractError("reference/embodiment.json is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "task320-embodiment-reference/1":
        raise ReferenceContractError("Reference manifest schema differs")
    if manifest.get("embodiment_id") != expected_embodiment_id:
        raise ReferenceContractError("Reference embodiment identity differs")
    scope = manifest.get("replacement_scope")
    if scope not in SCOPES or not expected_embodiment_id.startswith(f"{scope}/"):
        raise ReferenceContractError("Reference replacement scope differs")
    sources = manifest.get("sources")
    if sources is None:
        source = manifest.get("source")
        sources = [source] if isinstance(source, dict) else None
    if not isinstance(sources, list) or not sources:
        raise ReferenceContractError("Reference source provenance is missing")
    source_roles: set[str] = set()
    declared_license_paths: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ReferenceContractError("Reference source entry must be an object")
        for field in ("repository", "revision", "license"):
            if not isinstance(source.get(field), str) or not source[field].strip():
                raise ReferenceContractError(f"Reference source.{field} is missing")
        role = source.get("role")
        if role is not None:
            if not isinstance(role, str) or not role.strip() or role in source_roles:
                raise ReferenceContractError("Reference source.role is empty or duplicated")
            source_roles.add(role)
        license_path = source.get("license_path")
        if license_path is not None:
            declared_license_paths.add(
                _safe_relative(license_path, "Reference source.license_path")
            )
        license_repository = source.get("license_repository")
        license_revision = source.get("license_revision")
        if (license_repository is None) != (license_revision is None):
            raise ReferenceContractError(
                "Reference source external license provenance is incomplete"
            )
        if license_repository is not None:
            if not isinstance(license_repository, str) or not license_repository.strip():
                raise ReferenceContractError("Reference source.license_repository is empty")
            if not isinstance(license_revision, str) or not license_revision.strip():
                raise ReferenceContractError("Reference source.license_revision is empty")

    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ReferenceContractError("Reference asset inventory is empty")
    paths = [_safe_relative(item.get("path"), "Reference asset path") for item in assets]
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise ReferenceContractError("Reference asset paths must be unique and sorted")
    observed_files = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    )
    if paths != observed_files:
        raise ReferenceContractError("Reference inventory differs from on-disk files")
    by_path = dict(zip(paths, assets))
    missing_license_paths = sorted(declared_license_paths - set(by_path))
    if missing_license_paths:
        raise ReferenceContractError(
            f"Reference source license files are absent: {missing_license_paths}"
        )
    for relative, item in by_path.items():
        path = root / relative
        if not path.resolve().is_relative_to(root):
            raise ReferenceContractError(f"Reference asset escapes root: {relative}")
        if _is_lfs_pointer(path):
            raise ReferenceContractError(f"Reference contains a Git LFS pointer: {relative}")
        if isinstance(item.get("bytes"), bool) or item.get("bytes") != path.stat().st_size:
            raise ReferenceContractError(f"Reference byte count differs: {relative}")
        if DIGEST.fullmatch(str(item.get("sha256", ""))) is None or item["sha256"] != _sha256(path):
            raise ReferenceContractError(f"Reference SHA-256 differs: {relative}")
        expected_mime = stable_mime_type(relative)
        if item.get("mime_type") != expected_mime:
            raise ReferenceContractError(f"Reference MIME type differs: {relative}")

    required = {"robot.urdf", "canonical_render.png"}
    if not required.issubset(by_path):
        raise ReferenceContractError("Reference lacks robot.urdf or canonical_render.png")
    _validate_kinematic_tree(root / "robot.urdf")
    dependencies = _urdf_dependencies(root / "robot.urdf")
    for relative in by_path:
        dependencies.update(_secondary_asset_dependencies(root / relative, relative))
    missing = sorted(path for path in dependencies if path not in by_path)
    if missing:
        raise ReferenceContractError(f"URDF dependencies are absent from inventory: {missing}")
    return manifest
