#!/usr/bin/env python3
"""Build an exact-version, candidate-frame-only privacy review bundle."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.population import validate_sealed_population
from src.pipeline.privacy_evidence import (
    privacy_human_review_set,
    privacy_human_review_set_sha256,
)
from src.pipeline.source import (
    POLICY_ALLOWED,
    SOURCE_TARTANAIR,
    ArchiveRecord,
    SceneArchiveResolver,
    SceneContent,
    SceneRecord,
    canonical_group_split,
    parse_tartanair_raw_receipt,
)

TASK_ROOT = PIPELINE_ROOT
REPOSITORY_ROOT = TASK_ROOT.parents[2]
BUNDLE_SCHEMA = "task305-tartanair-privacy-review-bundle/1"
MEDIA_KEYS = [
    "source_frame_path",
    "face_candidate",
    "plate_candidate",
    "bytes",
    "sha256",
    "review_media_path",
]
BUNDLE_KEYS = [
    "schema_version",
    "task_id",
    "population_sha256",
    "review_set_sha256",
    "reviewed_candidate_count",
    "reviewed_candidate_frame_count",
    "candidates",
    "status",
]
BUNDLE_CANDIDATE_KEYS = [
    "logical_id",
    "archive_official_path",
    "archive_version_id",
    "archive_sha256",
    "selected_frame_content_sha256",
    "face_candidate_box_count",
    "plate_candidate_box_count",
    "face_candidate_frame_paths",
    "plate_candidate_frame_paths",
    "media",
]


def json_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_external(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    repository = REPOSITORY_ROOT.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError(f"{label} must stay outside the Git repository")
    return resolved


def write_new_or_same(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing to write through a symlink: {path}")
    try:
        with path.open("xb") as handle:
            handle.write(payload)
        return "created"
    except FileExistsError:
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different evidence: {path}")
        return "verified-existing"


def _safe_frame_path(value: str, scene: SceneRecord) -> Path:
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or len(pure.parts) != 2
        or pure.parts[0] != "image_lcam_front"
        or ".." in pure.parts
        or "." in pure.parts
    ):
        raise ValueError("privacy candidate frame path is unsafe")
    start = scene.content.window_start
    stop = start + scene.content.window_frame_count
    expected = {
        f"image_lcam_front/{index:06d}_lcam_front.png"
        for index in range(start, stop)
    }
    if value not in expected:
        raise ValueError("privacy candidate frame is outside the frozen window")
    return Path(*pure.parts)


def _load_scene(
    candidate: dict[str, Any],
    archive: dict[str, Any],
    *,
    ordinal: int,
) -> SceneRecord:
    receipt_path = Path(archive["raw_receipt_path"])
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("privacy review Raw receipt is absent or unsafe")
    receipt_payload = receipt_path.read_bytes()
    if sha256_bytes(receipt_payload) != archive["raw_receipt_sha256"]:
        raise ValueError("privacy review Raw receipt digest has drifted")
    receipt = parse_tartanair_raw_receipt(
        json.loads(receipt_payload.decode("utf-8"))
    )
    raw = receipt["archive"]
    if (
        raw["official_path"] != archive["official_path"]
        or raw["version_id"] != archive["version_id"]
        or raw["bytes"] != archive["bytes"]
        or raw["sha256"] != archive["sha256"]
        or candidate["archive_official_path"] != raw["official_path"]
        or candidate["archive_version_id"] != raw["version_id"]
        or candidate["archive_bytes"] != raw["bytes"]
        or candidate["archive_sha256"] != raw["sha256"]
    ):
        raise ValueError("privacy review archive binding has drifted")
    content = candidate["content"]
    environment = candidate["environment"]
    return SceneRecord(
        ordinal=ordinal,
        batch=candidate["difficulty"],
        scene_hash=hashlib.sha256(
            candidate["logical_id"].encode("utf-8")
        ).hexdigest(),
        split=canonical_group_split(SOURCE_TARTANAIR, environment),
        archive=ArchiveRecord(
            uri=raw["uri"],
            version_id=raw["version_id"],
            bytes=raw["bytes"],
            sha256=raw["sha256"],
            relative_path=Path(raw["relative_path"]),
        ),
        content=SceneContent(
            scene_root=Path(content["scene_root"]),
            transforms_path=Path(content["pose_path"]),
            transforms_sha256=content["pose_sha256"],
            image_directory=Path(content["image_directory"]),
            image_width=content["image_width"],
            image_height=content["image_height"],
            source_frame_count=content["source_frame_count"],
            window_start=content["window_start"],
            window_frame_count=content["window_frame_count"],
            selected_frame_paths_sha256=content["selected_frame_paths_sha256"],
            selected_frame_content_sha256=content[
                "selected_frame_content_sha256"
            ],
            pose_format=content["pose_format"],
            pose_conversion=content["pose_conversion"],
            camera_name=content["camera_name"],
        ),
        source_family=SOURCE_TARTANAIR,
        logical_id=candidate["logical_id"],
        group_id=environment,
        policy_status=POLICY_ALLOWED,
        dataset="TartanAir V2",
        dataset_repository_revision=receipt["dataset_revision"],
    )


def build_bundle_manifest(
    population: dict[str, Any],
    media_by_logical_id: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    bindings = privacy_human_review_set(population)
    expected_ids = [row["logical_id"] for row in bindings]
    if set(media_by_logical_id) != set(expected_ids):
        raise ValueError("privacy review media does not exactly cover candidates")
    rows: list[dict[str, Any]] = []
    total_frames = 0
    for binding in bindings:
        logical_id = binding["logical_id"]
        media = media_by_logical_id[logical_id]
        expected_paths = sorted(
            set(binding["face_candidate_frame_paths"])
            | set(binding["plate_candidate_frame_paths"])
        )
        if (
            not isinstance(media, list)
            or any(not isinstance(row, dict) for row in media)
            or [row.get("source_frame_path") for row in media] != expected_paths
        ):
            raise ValueError("privacy review media frame coverage disagrees")
        for row in media:
            if list(row) != MEDIA_KEYS:
                raise ValueError("privacy review media record schema drifted")
            source_frame_path = row["source_frame_path"]
            if (
                row["face_candidate"]
                != (source_frame_path in binding["face_candidate_frame_paths"])
                or row["plate_candidate"]
                != (source_frame_path in binding["plate_candidate_frame_paths"])
                or not isinstance(row["bytes"], int)
                or isinstance(row["bytes"], bool)
                or row["bytes"] <= 0
                or not isinstance(row["sha256"], str)
                or len(row["sha256"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in row["sha256"]
                )
                or not isinstance(row["review_media_path"], str)
                or not row["review_media_path"].startswith("media/")
            ):
                raise ValueError("privacy review media record is invalid")
        rows.append({**binding, "media": media})
        total_frames += len(media)
    return {
        "schema_version": BUNDLE_SCHEMA,
        "task_id": "Task_305",
        "population_sha256": population["population_sha256"],
        "review_set_sha256": privacy_human_review_set_sha256(population),
        "reviewed_candidate_count": len(rows),
        "reviewed_candidate_frame_count": total_frames,
        "candidates": rows,
        "status": "READY_FOR_HUMAN_REVIEW",
    }



def validate_bundle_manifest(
    population: dict[str, Any],
    manifest: dict[str, Any],
    *,
    bundle_root: Path,
) -> dict[str, Any]:
    """Reopen every review image and verify the complete bundle."""
    if not isinstance(manifest, dict) or list(manifest) != BUNDLE_KEYS:
        raise ValueError("privacy review bundle top-level schema drifted")
    candidate_rows = manifest.get("candidates")
    if not isinstance(candidate_rows, list):
        raise ValueError("privacy review bundle candidates are invalid")
    media_by_logical_id: dict[str, list[dict[str, Any]]] = {}
    for row in candidate_rows:
        if not isinstance(row, dict) or list(row) != BUNDLE_CANDIDATE_KEYS:
            raise ValueError("privacy review bundle candidate schema drifted")
        logical_id = row["logical_id"]
        if logical_id in media_by_logical_id:
            raise ValueError("privacy review bundle repeats a candidate")
        media_by_logical_id[logical_id] = row["media"]
    if build_bundle_manifest(population, media_by_logical_id) != manifest:
        raise ValueError("privacy review bundle does not bind the population")

    root = bundle_root.resolve()
    seen_paths: set[str] = set()
    for media in media_by_logical_id.values():
        for row in media:
            relative_value = row["review_media_path"]
            pure = PurePosixPath(relative_value)
            if (
                pure.is_absolute()
                or ".." in pure.parts
                or "." in pure.parts
                or relative_value in seen_paths
            ):
                raise ValueError("privacy review media path is unsafe or duplicated")
            seen_paths.add(relative_value)
            path = (root / Path(*pure.parts)).resolve()
            if (
                root not in path.parents
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != row["bytes"]
                or sha256_file(path) != row["sha256"]
            ):
                raise ValueError("privacy review media file verification failed")
    return manifest


def _render_html(manifest: dict[str, Any], manifest_sha256: str) -> bytes:
    sections: list[str] = []
    for index, candidate in enumerate(manifest["candidates"], start=1):
        cards: list[str] = []
        for media in candidate["media"]:
            badges = []
            if media["face_candidate"]:
                badges.append('<span class="face">face candidate</span>')
            if media["plate_candidate"]:
                badges.append('<span class="plate">plate candidate</span>')
            cards.append(
                '<figure><img loading="lazy" src="'
                + html.escape(media["review_media_path"], quote=True)
                + '" alt="privacy candidate frame"><figcaption>'
                + " ".join(badges)
                + "<br><code>"
                + html.escape(media["source_frame_path"])
                + "</code><br>sha256 "
                + html.escape(media["sha256"][:16])
                + "...</figcaption></figure>"
            )
        sections.append(
            '<section><h2>'
            + str(index)
            + ". "
            + html.escape(candidate["logical_id"])
            + "</h2><p>Raw VersionId: <code>"
            + html.escape(candidate["archive_version_id"])
            + "</code><br>face boxes: "
            + str(candidate["face_candidate_box_count"])
            + " | plate boxes: "
            + str(candidate["plate_candidate_box_count"])
            + '</p><div class="grid">'
            + "".join(cards)
            + "</div></section>"
        )
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task305 TartanAir privacy candidate review</title>
<style>
:root{font-family:system-ui,sans-serif;color:#e8edf5;background:#10141b}
body{max-width:1500px;margin:auto;padding:24px;overflow-wrap:anywhere}h1,h2{color:#fff}
.meta,section{background:#171e29;border:1px solid #2d394b;border-radius:12px;
padding:16px;margin:16px 0}.grid{display:grid;
grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}
figure{margin:0;background:#0d1117;border-radius:8px;overflow:hidden}
img{width:100%;height:auto;display:block}figcaption{padding:10px;font-size:13px}
span{display:inline-block;padding:2px 7px;border-radius:999px;margin-right:5px}
.face{background:#6d2d75}.plate{background:#745d14}code{overflow-wrap:anywhere}
</style></head><body>"""
    document += (
        "<h1>Task305 TartanAir privacy candidate review</h1>"
        '<div class="meta"><strong>Human decision required.</strong> '
        "This page contains only frames flagged by the deterministic technical "
        "screen. Review every candidate for identifiable real people or license "
        "plates. A detector hit is not itself a PASS or FAIL.<br><br>"
        f"Population: <code>{html.escape(manifest['population_sha256'])}</code><br>"
        f"Candidates: {manifest['reviewed_candidate_count']} | "
        f"unique frames: {manifest['reviewed_candidate_frame_count']}<br>"
        f"Manifest SHA-256: <code>{html.escape(manifest_sha256)}</code></div>"
    )
    document += "".join(sections)
    document += "</body></html>\n"
    return document.encode("utf-8")


def materialize_review_candidate(
    index: int,
    binding: dict[str, Any],
    scene: SceneRecord,
    output_root: Path,
    work_root: Path,
    s3_client: Any = None,
) -> tuple[str, list[dict[str, Any]], int, int, int]:
    """Extract and verify one frozen window in its own temporary directory."""
    created = verified_existing = total_media_bytes = 0
    logical_id = binding["logical_id"]
    paths = sorted(
        set(binding["face_candidate_frame_paths"])
        | set(binding["plate_candidate_frame_paths"])
    )
    slug = (
        f"{index:05d}_"
        + hashlib.sha256(logical_id.encode("utf-8")).hexdigest()[:12]
    )
    media_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix="task305-privacy-selected-",
        dir=work_root,
    ) as temporary:
        temporary_path = Path(temporary)
        resolver = SceneArchiveResolver(
            temporary_path / "raw",
            temporary_path / "cache",
            s3_client=s3_client,
        )
        selected_root = resolver.resolve_tartanair_selected(scene)
        for source_frame_path in paths:
            relative = _safe_frame_path(source_frame_path, scene)
            source = selected_root / relative
            if (
                source.is_symlink()
                or not source.is_file()
                or selected_root.resolve() not in source.resolve().parents
            ):
                raise ValueError("resolved privacy review frame is unsafe")
            review_relative = Path("media") / slug / relative.name
            destination = output_root / review_relative
            payload = source.read_bytes()
            disposition = write_new_or_same(destination, payload)
            created += disposition == "created"
            verified_existing += disposition == "verified-existing"
            digest = sha256_bytes(payload)
            if destination.stat().st_size != len(payload):
                raise ValueError("privacy review media write verification failed")
            if sha256_file(destination) != digest:
                raise ValueError("privacy review media digest verification failed")
            media_rows.append(
                {
                    "source_frame_path": source_frame_path,
                    "face_candidate": source_frame_path
                    in binding["face_candidate_frame_paths"],
                    "plate_candidate": source_frame_path
                    in binding["plate_candidate_frame_paths"],
                    "bytes": len(payload),
                    "sha256": digest,
                    "review_media_path": review_relative.as_posix(),
                }
            )
            total_media_bytes += len(payload)
    return logical_id, media_rows, created, verified_existing, total_media_bytes


def materialize_review_media(
    review_bindings: list[dict[str, Any]],
    scenes: dict[str, SceneRecord],
    output_root: Path,
    work_root: Path,
    *,
    workers: int = 1,
    s3_client: Any = None,
) -> tuple[dict[str, list[dict[str, Any]]], int, int, int]:
    """Use bounded batches; retain canonical order regardless of completion order."""
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    media_by_logical_id: dict[str, list[dict[str, Any]]] = {}
    created = verified_existing = total_media_bytes = 0

    def materialize(item: tuple[int, dict[str, Any]]):
        index, binding = item
        return materialize_review_candidate(
            index, binding, scenes[binding["logical_id"]],
            output_root, work_root, s3_client,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for offset in range(0, len(review_bindings), workers):
            batch = enumerate(review_bindings[offset:offset + workers], start=offset)
            for logical_id, rows, new_count, same_count, byte_count in executor.map(
                materialize, batch,
            ):
                media_by_logical_id[logical_id] = rows
                created += new_count
                verified_existing += same_count
                total_media_bytes += byte_count
            print(json.dumps({
                "completed_candidates": len(media_by_logical_id),
                "total_candidates": len(review_bindings),
                "media_bytes": total_media_bytes,
            }, sort_keys=True), flush=True)
    return media_by_logical_id, created, verified_existing, total_media_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-census", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()

    population_path = require_external(
        args.population_census, label="population_census"
    )
    output_root = require_external(args.output_root, label="output_root")
    work_root = require_external(args.work_root, label="work_root")
    if (
        output_root == work_root
        or output_root in work_root.parents
        or work_root in output_root.parents
    ):
        raise ValueError("output_root and work_root must be separate")
    if population_path.is_symlink() or not population_path.is_file():
        raise ValueError("population_census must be a regular file")
    population = validate_sealed_population(
        json.loads(population_path.read_text(encoding="utf-8"))
    )
    review_bindings = privacy_human_review_set(population)
    if not review_bindings:
        raise ValueError("sealed population has no privacy candidate frames")
    candidates = {
        candidate["logical_id"]: candidate
        for candidate in population["candidates"]
    }
    archives = {
        archive["official_path"]: archive
        for archive in population["archives"]
    }
    scenes = {
        binding["logical_id"]: _load_scene(
            candidates[binding["logical_id"]],
            archives[candidates[binding["logical_id"]]["archive_official_path"]],
            ordinal=index,
        )
        for index, binding in enumerate(review_bindings)
    }

    output_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    # Create the client before starting threads; each resolver owns its reader/cache.
    import boto3

    s3_client = boto3.client("s3")
    media_by_logical_id, created, verified_existing, total_media_bytes = (
        materialize_review_media(
            review_bindings, scenes, output_root, work_root,
            workers=args.workers, s3_client=s3_client,
        )
    )

    manifest = build_bundle_manifest(population, media_by_logical_id)
    validate_bundle_manifest(
        population,
        manifest,
        bundle_root=output_root,
    )
    manifest_payload = json_bytes(manifest)
    manifest_sha256 = sha256_bytes(manifest_payload)
    manifest_path = output_root / "manifest.json"
    index_path = output_root / "index.html"
    for path, payload in (
        (manifest_path, manifest_payload),
        (index_path, _render_html(manifest, manifest_sha256)),
    ):
        disposition = write_new_or_same(path, payload)
        created += disposition == "created"
        verified_existing += disposition == "verified-existing"
    print(
        json.dumps(
            {
                "status": "READY_FOR_HUMAN_REVIEW",
                "population_sha256": population["population_sha256"],
                "reviewed_candidate_count": manifest[
                    "reviewed_candidate_count"
                ],
                "reviewed_candidate_frame_count": manifest[
                    "reviewed_candidate_frame_count"
                ],
                "media_bytes": total_media_bytes,
                "created_file_count": created,
                "verified_existing_file_count": verified_existing,
                "manifest": str(manifest_path),
                "manifest_sha256": manifest_sha256,
                "index": str(index_path),
                "temporary_selected_cache_removed": True,
                "external_service_mutations": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        KeyError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
