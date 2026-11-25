"""Deterministic OpenSurfaces release inspection and candidate pairing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SOURCE_DATASET, SOURCE_RELEASE_URI, TASK_ID, TASK_NAME

PLACEHOLDER_NAMES = {"not on list", "unknown", "other", "none", "n/a"}


def _load(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"expected JSON array: {path}")
    return value


def _records(root: Path, name: str) -> dict[int, dict[str, Any]]:
    return {int(item["pk"]): item["fields"] for item in _load(root / name)}


def _csv_floats(value: Any) -> tuple[float, ...]:
    if not isinstance(value, str):
        return ()
    try:
        return tuple(float(item) for item in value.split(",") if item != "")
    except ValueError:
        return ()


def _csv_ints(value: Any) -> tuple[int, ...]:
    if not isinstance(value, str):
        return ()
    try:
        return tuple(int(item) for item in value.split(",") if item != "")
    except ValueError:
        return ()


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_default(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Candidate:
    index: int
    shape_id: int
    photo_id: int
    sample_id: str
    image_path: Path
    image_release_path: str
    source_uri: str
    license_id: int
    license_name: str
    substance_id: int
    substance: str
    material_name_id: int
    material_name: str
    bsdf_id: int | None
    reflectance: dict[str, Any] | None
    vertices: tuple[float, ...]
    triangles: tuple[int, ...]
    label_position: tuple[float, float]
    area: float

    @property
    def geometry_sha256(self) -> str:
        value = {"vertices": self.vertices, "triangles": self.triangles}
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def inspect_source(raw_root: str | Path, photo_cache: str | Path) -> list[Candidate]:
    root = Path(raw_root)
    cache = Path(photo_cache)
    required = {
        "shapes": "shapes.materialshape.json",
        "photos": "photos.photo.json",
        "licenses": "licenses.license.json",
        "substances": "shapes.shapesubstance.json",
        "names": "shapes.shapename.json",
        "bsdfs": "shapes.shapebsdflabel_wd.json",
    }
    missing = [filename for filename in required.values() if not (root / filename).is_file()]
    if missing:
        raise ValueError(f"missing OpenSurfaces release files: {', '.join(missing)}")
    photos = _records(root, required["photos"])
    licenses = _records(root, required["licenses"])
    substances = _records(root, required["substances"])
    names = _records(root, required["names"])
    bsdfs = _records(root, required["bsdfs"])
    admitted: list[dict[str, Any]] = []
    missing_images: list[str] = []
    for record in sorted(_load(root / required["shapes"]), key=lambda item: int(item["pk"])):
        shape_id = int(record["pk"])
        fields = record["fields"]
        if fields.get("invalid") or fields.get("special") or fields.get("high_quality") is not True:
            continue
        photo_id = _optional_int(fields.get("photo"))
        substance_id = _optional_int(fields.get("substance"))
        material_name_id = _optional_int(fields.get("name"))
        if photo_id is None or substance_id is None or material_name_id is None:
            continue
        photo = photos.get(photo_id)
        substance = substances.get(substance_id)
        name = names.get(material_name_id)
        if not photo or not substance or not name:
            continue
        license_id = _optional_int(photo.get("license"))
        if license_id is None:
            continue
        license_record = licenses.get(license_id)
        if (
            not license_record
            or license_record.get("publishable") is not True
            or photo.get("inappropriate") is True
            or substance.get("active") is not True
            or substance.get("fail") is True
            or name.get("fail") is True
        ):
            continue
        material_name = str(name.get("name", "")).strip()
        substance_name = str(substance.get("name", "")).strip()
        if (
            not material_name
            or material_name.casefold() in PLACEHOLDER_NAMES
            or not substance_name
        ):
            continue
        vertices = _csv_floats(fields.get("vertices"))
        triangles = _csv_ints(fields.get("triangles"))
        if len(vertices) < 6 or len(vertices) % 2 or len(triangles) < 3 or len(triangles) % 3:
            continue
        vertex_count = len(vertices) // 2
        if min(triangles) < 0 or max(triangles) >= vertex_count:
            continue
        if any(value < 0.0 or value > 1.0 for value in vertices):
            continue
        release_path = str(photo.get("image_orig", "")).strip()
        if not release_path:
            continue
        image_path = cache / Path(release_path).name
        if not image_path.is_file() or image_path.stat().st_size <= 0:
            missing_images.append(release_path)
            continue
        bsdf_id = _optional_int(fields.get("bsdf_wd"))
        reflectance = bsdfs.get(bsdf_id) if bsdf_id is not None else None
        if reflectance and (reflectance.get("invalid") or reflectance.get("give_up")):
            reflectance = None
            bsdf_id = None
        elif reflectance:
            reflectance = {
                "color": reflectance.get("color"),
                "doi": reflectance.get("doi"),
                "contrast": reflectance.get("contrast"),
                "metallic": bool(reflectance.get("metallic")),
                "color_correct": bool(reflectance.get("color_correct")),
                "gloss_correct": bool(reflectance.get("gloss_correct")),
            }
        admitted.append(
            {
                "shape_id": shape_id,
                "photo_id": photo_id,
                "image_path": image_path,
                "image_release_path": release_path,
                "license_id": license_id,
                "license_name": str(license_record.get("name", f"license-{license_id}")),
                "substance_id": substance_id,
                "substance": substance_name,
                "material_name_id": material_name_id,
                "material_name": material_name,
                "bsdf_id": bsdf_id,
                "reflectance": reflectance,
                "vertices": vertices,
                "triangles": triangles,
                "label_position": (
                    _float_or_default(fields.get("label_pos_x"), 0.5),
                    _float_or_default(fields.get("label_pos_y"), 0.5),
                ),
                "area": _float_or_default(fields.get("area"), 0.0),
            }
        )
    if missing_images:
        preview = ", ".join(sorted(set(missing_images))[:5])
        raise ValueError(
            f"photo cache is incomplete for {len(missing_images)} admissible shapes; "
            f"first missing paths: {preview}"
        )
    candidates: list[Candidate] = []
    for index, values in enumerate(admitted):
        candidates.append(
            Candidate(
                index=index,
                sample_id=f"{TASK_ID}_{TASK_NAME}_{index:09d}",
                source_uri=f"{SOURCE_RELEASE_URI}#{values['image_release_path']}",
                **values,
            )
        )
    if not candidates:
        raise ValueError(f"no admissible {SOURCE_DATASET} candidates")
    return candidates
