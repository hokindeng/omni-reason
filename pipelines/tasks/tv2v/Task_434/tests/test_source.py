from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    PROMPT,
    TASK_ID,
    TASK_NAME,
    VIL_PALETTE_BOUNDARIES,
    VIL_PALETTE_COLORS,
    VIL_TASK242_SOURCE_COMMIT,
    VIL_TASK242_SOURCE_PATH,
    VIL_TASK242_SOURCE_SHA256,
)
import src.pipeline.source as source_module  # noqa: E402
from src.pipeline.contracts import validate_model_visible_metadata  # noqa: E402
from src.pipeline.rendering import map_ir_values, map_vil_values  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    CatalogError,
    build_manifest,
    catalog_candidates,
    publication_marker_path,
    verify_manifest_publication,
)


FIELDS = [
    "id",
    "file_name",
    "file_index",
    "img_type",
    "time_utc",
    "minute_offsets",
    "size_x",
    "size_y",
    "height_m",
    "width_m",
    "pct_missing",
    "data_min",
    "data_max",
    "llcrnrlat",
    "llcrnrlon",
    "urcrnrlat",
    "urcrnrlon",
]


def source_row(
    event_id: str,
    modality: str,
    *,
    footprint: tuple[str, str, str, str] = ("30", "-100", "34", "-96"),
    pct_missing: str = "0",
    time_utc: str = "2018-06-01 12:00:00",
    minute_offsets: str | None = None,
    file_index: str = "7",
    file_name: str | None = None,
) -> dict[str, str]:
    size = "384" if modality == "vil" else "192"
    if minute_offsets is None:
        minute_offsets = ":".join(str(-120 + 5 * index) for index in range(49))
    if file_name is None:
        file_name = f"{modality}/2018/SEVIR_{modality.upper()}_TEST_2018.h5"
    return {
        "id": event_id,
        "file_name": file_name,
        "file_index": file_index,
        "img_type": modality,
        "time_utc": time_utc,
        "minute_offsets": minute_offsets,
        "size_x": size,
        "size_y": size,
        "height_m": "384000",
        "width_m": "384000",
        "pct_missing": pct_missing,
        "data_min": "0",
        "data_max": "255",
        "llcrnrlat": footprint[0],
        "llcrnrlon": footprint[1],
        "urcrnrlat": footprint[2],
        "urcrnrlon": footprint[3],
    }


def write_catalog(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def bind_publication_marker(manifest: Path, audit_path: Path) -> dict[str, object]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    render_digest = audit.get(
        "render_contract_sha256",
        source_module._canonical_digest(source_module.canonical_render_contract()),
    )
    marker = {
        "schema_version": "2.0",
        "protocol": source_module.PUBLICATION_PROTOCOL,
        "state": "COMMITTED",
        "render_contract_sha256": render_digest,
        "manifest": {
            "file": manifest.name,
            "bytes": len(manifest.read_bytes()),
            "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        },
        "audit": {
            "file": audit_path.name,
            "bytes": len(audit_path.read_bytes()),
            "sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        },
    }
    publication_marker_path(manifest, audit_path).write_bytes(
        canonical_json_bytes(marker)
    )
    return marker


class CatalogPairingTests(unittest.TestCase):
    def test_implementation_version_does_not_change_render_identity(self) -> None:
        before = source_module.canonical_render_contract()
        self.assertEqual(before["pipeline_version"], "0.3.5-gate-b-prompt")
        with patch.object(source_module.task_config, "PIPELINE_VERSION", "test-perf-revision"):
            self.assertEqual(before, source_module.canonical_render_contract())
        self.assertEqual(
            source_module._canonical_digest(before),
            source_module.FROZEN_RENDER_CONTRACT_SHA256,
        )

    def test_render_contract_version_change_still_invalidates_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog, manifest, audit = base / "CATALOG.csv", base / "manifest.jsonl", base / "audit.json"
            write_catalog(catalog, [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")])
            build_manifest(catalog, manifest, audit, expected_sha256=None)
            with patch.object(source_module.task_config, "RENDER_CONTRACT_VERSION", "changed-render-contract"):
                with self.assertRaisesRegex(CatalogError, "marker or payload binding is not exact"):
                    verify_manifest_publication(manifest, audit, require_frozen_catalog=False)

    @unittest.skipUnless(os.environ.get("TASK434_TEST_CATALOG"), "official catalog integration test is opt-in")
    def test_official_catalog_rebuild_retains_frozen_manifest_identity(self) -> None:
        # Do not replace any retained publication: exercise the production
        # builder/verifier in a new temporary directory using the real catalog.
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest, audit = base / "task434.jsonl", base / "task434.audit.json"
            build_manifest(Path(os.environ["TASK434_TEST_CATALOG"]), manifest, audit)
            publication = verify_manifest_publication(manifest, audit)
            self.assertEqual(len(publication.candidates), 10_437)
            self.assertEqual(hashlib.sha256(publication.manifest_bytes).hexdigest(), source_module.FROZEN_MANIFEST_SHA256)
            self.assertEqual(publication.render_contract_sha256, source_module.FROZEN_RENDER_CONTRACT_SHA256)

    def test_frozen_census_has_exclusive_rejection_accounting(self) -> None:
        census = json.loads(
            (ROOT / "source_manifests" / "2026-09-03_catalog_census.json").read_text(
                encoding="utf-8"
            )
        )
        rejected = census["exclusive_clean_rejections"]
        self.assertEqual(
            rejected,
            {
                "malformed_source_row": 3,
                "minute_offsets_mismatch": 792,
                "minute_offsets_not_strictly_increasing": 579,
                "pct_missing_nonzero": 1141,
                "utc_date_mismatch": 16,
            },
        )
        self.assertEqual(
            census["spatial_event_triples"]
            - sum(rejected.values()),
            census["accepted_candidates"],
        )
        self.assertEqual(census["accepted_candidates"], 10_437)
        self.assertEqual(census["canonical_catalog_manifest_bytes"], 22_391_373)
        self.assertEqual(
            census["canonical_catalog_manifest_sha256"],
            source_module.FROZEN_MANIFEST_SHA256,
        )
        self.assertEqual(
            census["publication_protocol"], source_module.PUBLICATION_PROTOCOL
        )
        self.assertEqual(
            census["render_contract_sha256"],
            source_module.FROZEN_RENDER_CONTRACT_SHA256,
        )
        self.assertEqual(
            source_module._canonical_digest(source_module.canonical_render_contract()),
            source_module.FROZEN_RENDER_CONTRACT_SHA256,
        )

    def test_repeated_event_id_is_kept_as_two_spatial_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            first = ("30", "-100", "34", "-96")
            second = ("31", "-99", "35", "-95")
            rows = [
                source_row("E1", modality, footprint=footprint)
                for footprint in (first, second)
                for modality in ("ir069", "ir107", "vil")
            ]
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)

        self.assertEqual(len(candidates), 2)
        self.assertNotEqual(candidates[0]["spatial_id"], candidates[1]["spatial_id"])
        self.assertEqual(audit["spatial_event_triples"], 2)
        self.assertEqual(audit["unique_event_ids_in_triples"], 1)
        self.assertEqual(audit["duplicate_id_additional_footprints"], 1)

    def test_bad_offsets_and_missing_pixels_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            rows = [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")]
            rows[0]["minute_offsets"] = "0:5"
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)
            self.assertEqual(candidates, [])
            self.assertEqual(audit["rejection_counts"], {"malformed_source_row": 1})
            json.dumps(audit, allow_nan=False)

            rows = [source_row("E2", modality) for modality in ("ir069", "ir107", "vil")]
            rows[-1]["pct_missing"] = "0.25"
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)
            self.assertEqual(candidates, [])
            self.assertEqual(audit["rejection_counts"], {"pct_missing_nonzero": 1})

    def test_offsets_must_match_and_be_strictly_increasing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            rows = [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")]
            offsets = [(-120 + 5 * index) for index in range(49)]
            offsets[-1] += 1
            rows[-1]["minute_offsets"] = ":".join(map(str, offsets))
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)
            self.assertEqual(candidates, [])
            self.assertEqual(audit["rejection_counts"], {"minute_offsets_mismatch": 1})

            rows = [source_row("E2", modality) for modality in ("ir069", "ir107", "vil")]
            offsets = [(-120 + 5 * index) for index in range(49)]
            offsets[25] = offsets[24]
            repeated = ":".join(map(str, offsets))
            for row in rows:
                row["minute_offsets"] = repeated
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)
            self.assertEqual(candidates, [])
            self.assertEqual(
                audit["rejection_counts"],
                {"minute_offsets_not_strictly_increasing": 1},
            )

    def test_timestamp_date_and_split_are_strict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            for invalid in (
                "2018-06-01T12:00:00Z",
                "2018-02-30 12:00:00",
                " 2018-06-01 12:00:00",
            ):
                rows = [
                    source_row("E1", modality, time_utc=invalid)
                    for modality in ("ir069", "ir107", "vil")
                ]
                write_catalog(catalog, rows)
                candidates, audit = catalog_candidates(catalog, expected_sha256=None)
                self.assertEqual(candidates, [])
                self.assertEqual(
                    audit["rejection_counts"], {"malformed_utc_timestamp": 1}
                )

            rows = [source_row("E2", modality) for modality in ("ir069", "ir107", "vil")]
            rows[0]["time_utc"] = "2018-05-31 23:59:00"
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)
            self.assertEqual(candidates, [])
            self.assertEqual(audit["rejection_counts"], {"utc_date_mismatch": 1})

            rows = [source_row("E3", modality) for modality in ("ir069", "ir107", "vil")]
            rows[0]["time_utc"] = "2018-06-01 11:59:00"
            rows[1]["time_utc"] = "2018-06-01 12:01:00"
            write_catalog(catalog, rows)
            candidates, _ = catalog_candidates(catalog, expected_sha256=None)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["split"], "train")

    def test_source_paths_indices_and_numerics_fail_closed(self) -> None:
        mutations = (
            ("file_name", "../ir069/2018/source.h5", "unsafe_or_unexpected_modality_path"),
            ("file_name", "ir107/2018/source.h5", "unsafe_or_unexpected_modality_path"),
            ("file_name", "ir069/2019/source.h5", "unsafe_or_unexpected_modality_path"),
            ("file_index", "-1", "malformed_source_row"),
            ("data_min", "nan", "malformed_source_row"),
            ("height_m", "inf", "malformed_source_row"),
        )
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            for field, value, reason in mutations:
                rows = [
                    source_row("E1", modality)
                    for modality in ("ir069", "ir107", "vil")
                ]
                rows[0][field] = value
                write_catalog(catalog, rows)
                candidates, audit = catalog_candidates(catalog, expected_sha256=None)
                self.assertEqual(candidates, [], msg=(field, value))
                self.assertEqual(audit["rejection_counts"], {reason: 1})

    def test_non_numeric_footprint_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            rows = [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")]
            rows[0]["llcrnrlat"] = "not-a-coordinate"
            write_catalog(catalog, rows)
            with self.assertRaises(CatalogError):
                catalog_candidates(catalog, expected_sha256=None)

    def test_prompt_defines_index_pairing_not_wall_clock_equality(self) -> None:
        self.assertIn("same source frame index", PROMPT)
        self.assertIn("not future forecasting", PROMPT)
        self.assertNotIn("same timestamp", PROMPT.lower())

    def test_candidate_identity_and_target_stats_are_separated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            rows = [
                source_row(event_id, modality)
                for event_id in ("E2", "E1")
                for modality in ("ir069", "ir107", "vil")
            ]
            rows[-1]["data_min"] = "17"
            rows[-1]["data_max"] = "219"
            write_catalog(catalog, rows)
            candidates, audit = catalog_candidates(catalog, expected_sha256=None)

        self.assertEqual(
            [row["sample_id"] for row in candidates],
            [
                f"{TASK_ID}_{TASK_NAME}_000000000",
                f"{TASK_ID}_{TASK_NAME}_000000001",
            ],
        )
        serialized = json.dumps(candidates, sort_keys=True)
        self.assertNotIn('"data_min"', serialized)
        self.assertNotIn('"data_max"', serialized)
        self.assertFalse(audit["offline_construction_qc"]["model_visible"])
        self.assertEqual(
            audit["offline_construction_qc"]["forbidden_metadata_fields"],
            ["data_min", "data_max"],
        )
        with self.assertRaises(ValueError):
            validate_model_visible_metadata({"optional": {"vil": {"data_max": 219}}})

    def test_manifest_commit_marker_is_create_only_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "manifest.audit.json"
            marker_path = publication_marker_path(manifest, audit_path)
            rows = [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")]
            write_catalog(catalog, rows)
            audit = build_manifest(
                catalog, manifest, audit_path, expected_sha256=None
            )
            original_manifest = manifest.read_bytes()
            original_audit = audit_path.read_bytes()
            self.assertEqual(
                hashlib.sha256(original_manifest).hexdigest(), audit["manifest_sha256"]
            )
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            snapshot = verify_manifest_publication(
                manifest, audit_path, require_frozen_catalog=False
            )
            self.assertEqual(snapshot.marker, marker)
            self.assertEqual(snapshot.manifest_bytes, original_manifest)
            self.assertEqual(len(snapshot.candidates), 1)
            self.assertEqual(marker["state"], "COMMITTED")
            self.assertEqual(marker["manifest"]["file"], manifest.name)
            self.assertEqual(marker["manifest"]["bytes"], len(original_manifest))
            self.assertEqual(marker["manifest"]["sha256"], audit["manifest_sha256"])
            self.assertEqual(
                marker["audit"]["sha256"],
                hashlib.sha256(original_audit).hexdigest(),
            )

            resumed = build_manifest(
                catalog, manifest, audit_path, expected_sha256=None
            )
            self.assertEqual(resumed, audit)
            self.assertEqual(manifest.read_bytes(), original_manifest)
            self.assertEqual(audit_path.read_bytes(), original_audit)

            other_manifest = base / "other.jsonl"
            with self.assertRaises(FileExistsError):
                build_manifest(catalog, other_manifest, audit_path, expected_sha256=None)
            self.assertFalse(other_manifest.exists())

    def test_keyboard_interrupt_half_publish_recovers_on_retry(self) -> None:
        for interrupted_link in (2, 3):
            with self.subTest(interrupted_link=interrupted_link):
                with tempfile.TemporaryDirectory() as directory:
                    base = Path(directory)
                    catalog = base / "CATALOG.csv"
                    manifest = base / "manifest.jsonl"
                    audit_path = base / "manifest.audit.json"
                    marker_path = publication_marker_path(manifest, audit_path)
                    rows = [
                        source_row("E1", modality)
                        for modality in ("ir069", "ir107", "vil")
                    ]
                    write_catalog(catalog, rows)

                    real_link = os.link
                    link_calls = 0

                    def interrupt_link(
                        source: str, destination: str, **kwargs: object
                    ) -> None:
                        nonlocal link_calls
                        link_calls += 1
                        if link_calls == interrupted_link:
                            raise KeyboardInterrupt(
                                "injected publication interruption"
                            )
                        real_link(source, destination, **kwargs)

                    with patch(
                        "src.pipeline.source.os.link", side_effect=interrupt_link
                    ):
                        with self.assertRaises(KeyboardInterrupt):
                            build_manifest(
                                catalog, manifest, audit_path, expected_sha256=None
                            )

                    self.assertTrue(manifest.is_file())
                    self.assertEqual(audit_path.exists(), interrupted_link == 3)
                    self.assertFalse(marker_path.exists())
                    with self.assertRaises(CatalogError):
                        verify_manifest_publication(manifest, audit_path)

                    audit = build_manifest(
                        catalog, manifest, audit_path, expected_sha256=None
                    )
                    self.assertTrue(audit_path.is_file())
                    self.assertTrue(marker_path.is_file())
                    verify_manifest_publication(
                        manifest, audit_path, require_frozen_catalog=False
                    )
                    self.assertEqual(
                        json.loads(marker_path.read_text(encoding="utf-8"))[
                            "manifest"
                        ]["sha256"],
                        audit["manifest_sha256"],
                    )

    def test_identical_concurrent_publishers_converge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "manifest.audit.json"
            marker_path = publication_marker_path(manifest, audit_path)
            rows = [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")]
            write_catalog(catalog, rows)

            def publish() -> dict[str, object]:
                return build_manifest(
                    catalog, manifest, audit_path, expected_sha256=None
                )

            # Force all workers past preflight before any can attempt the first
            # create-only link.  This exercises the EEXIST/verify race instead
            # of merely making several calls that could run serially.
            barrier = Barrier(4)
            original_create = source_module._create_or_verify_file

            def synchronized_create(
                publication: object, destination: Path, content: bytes
            ) -> None:
                if destination == manifest:
                    barrier.wait(timeout=5)
                original_create(publication, destination, content)

            with patch(
                "src.pipeline.source._create_or_verify_file",
                side_effect=synchronized_create,
            ):
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(lambda _: publish(), range(4)))

            self.assertTrue(all(result == results[0] for result in results))
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            self.assertEqual(marker["state"], "COMMITTED")
            self.assertEqual(
                marker["manifest"]["sha256"],
                hashlib.sha256(manifest.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                marker["audit"]["sha256"],
                hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            )

    def test_commit_marker_rejects_conflicting_payload_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "manifest.audit.json"
            rows = [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")]
            write_catalog(catalog, rows)
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            conflicting = b"conflicting immutable payload\n"
            manifest.write_bytes(conflicting)

            with self.assertRaises(FileExistsError):
                build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            self.assertEqual(manifest.read_bytes(), conflicting)

    def test_semantic_failure_precedes_every_publication_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "manifest.audit.json"
            marker_path = publication_marker_path(manifest, audit_path)
            write_catalog(
                catalog,
                [
                    source_row(" E1 ", modality)
                    for modality in ("ir069", "ir107", "vil")
                ],
            )

            with self.assertRaisesRegex(CatalogError, "invalid event_id"):
                build_manifest(catalog, manifest, audit_path, expected_sha256=None)

            self.assertFalse(os.path.lexists(manifest))
            self.assertFalse(os.path.lexists(audit_path))
            self.assertFalse(os.path.lexists(marker_path))
            self.assertEqual(
                sorted(path.name for path in base.iterdir()), ["CATALOG.csv"]
            )

    def test_commit_marker_requires_one_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            first = base / "first" / "manifest.jsonl"
            second = base / "second" / "manifest.audit.json"
            with self.assertRaises(CatalogError):
                publication_marker_path(first, second)
            self.assertFalse(first.parent.exists())
            self.assertFalse(second.parent.exists())

    def test_publication_paths_fail_before_scan_on_traversal_or_missing_parent(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            loop = base / "loop"
            loop.symlink_to(loop, target_is_directory=True)
            bad_pairs = (
                (base / "manifest.jsonl", base / "missing" / ".." / "audit.json"),
                (
                    base / "missing" / "manifest.jsonl",
                    base / "missing" / "audit.json",
                ),
                (loop / "manifest.jsonl", loop / "audit.json"),
            )
            for manifest, audit_path in bad_pairs:
                with self.subTest(audit_path=audit_path):
                    with patch(
                        "src.pipeline.source.catalog_candidates",
                        side_effect=AssertionError("catalog scan must not start"),
                    ):
                        with self.assertRaises(CatalogError):
                            build_manifest(
                                catalog,
                                manifest,
                                audit_path,
                                expected_sha256=None,
                            )
                    self.assertFalse(os.path.lexists(manifest))
                    self.assertFalse(os.path.lexists(audit_path))

    def test_existing_directory_alias_is_frozen_to_one_canonical_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real = base / "real"
            real.mkdir()
            alias = base / "alias"
            alias.symlink_to(real, target_is_directory=True)
            catalog = base / "CATALOG.csv"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            manifest = alias / "manifest.jsonl"
            audit_path = real / "audit.json"
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            snapshot = verify_manifest_publication(
                manifest, audit_path, require_frozen_catalog=False
            )
            self.assertEqual(snapshot.manifest_path, real.resolve() / manifest.name)
            self.assertEqual(snapshot.audit_path, real.resolve() / audit_path.name)
            self.assertEqual(snapshot.marker_path.parent, real.resolve())

    def test_parent_directory_replacement_after_preflight_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            publication = base / "publication"
            publication.mkdir()
            original = base / "original"
            redirected = base / "redirected"
            redirected.mkdir()
            catalog = base / "CATALOG.csv"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            manifest = publication / "manifest.jsonl"
            audit_path = publication / "audit.json"
            real_candidates = source_module.catalog_candidates

            def replace_parent(*args: object, **kwargs: object) -> object:
                result = real_candidates(*args, **kwargs)
                publication.rename(original)
                publication.symlink_to(redirected, target_is_directory=True)
                return result

            with patch(
                "src.pipeline.source.catalog_candidates", side_effect=replace_parent
            ):
                with self.assertRaisesRegex(CatalogError, "directory binding was replaced"):
                    build_manifest(
                        catalog, manifest, audit_path, expected_sha256=None
                    )
            self.assertEqual(list(original.iterdir()), [])
            self.assertEqual(list(redirected.iterdir()), [])

    def test_broken_symlink_destinations_are_never_followed(self) -> None:
        for label in ("manifest", "audit", "marker"):
            with (
                self.subTest(label=label),
                tempfile.TemporaryDirectory() as directory,
            ):
                base = Path(directory)
                catalog = base / "CATALOG.csv"
                manifest = base / "manifest.jsonl"
                audit_path = base / "audit.json"
                marker = publication_marker_path(manifest, audit_path)
                target = base / "must-not-exist"
                destinations = {
                    "manifest": manifest,
                    "audit": audit_path,
                    "marker": marker,
                }
                destinations[label].symlink_to(target)
                write_catalog(
                    catalog,
                    [
                        source_row("E1", modality)
                        for modality in ("ir069", "ir107", "vil")
                    ],
                )
                with self.assertRaises((CatalogError, FileExistsError)):
                    build_manifest(catalog, manifest, audit_path, expected_sha256=None)
                self.assertFalse(target.exists())
                for other_label, destination in destinations.items():
                    if other_label != label:
                        self.assertFalse(os.path.lexists(destination))

    def test_verifier_rejects_self_signed_empty_bundle_and_nonexact_marker(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            manifest.write_bytes(b"")
            audit_path.write_bytes(canonical_json_bytes({}))
            marker = bind_publication_marker(manifest, audit_path)
            with self.assertRaises(CatalogError):
                verify_manifest_publication(
                    manifest, audit_path, require_frozen_catalog=False
                )

            marker["unexpected"] = True
            publication_marker_path(manifest, audit_path).write_bytes(
                canonical_json_bytes(marker)
            )
            with self.assertRaises(CatalogError):
                verify_manifest_publication(
                    manifest, audit_path, require_frozen_catalog=False
                )

    def test_verifier_rechecks_every_candidate_and_audit_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            row = json.loads(manifest.read_text(encoding="utf-8"))
            row["spatial_id"] = "0" * 16
            manifest.write_bytes(
                (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode(
                    "utf-8"
                )
            )
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            audit_path.write_bytes(canonical_json_bytes(audit))
            bind_publication_marker(manifest, audit_path)
            with self.assertRaises(CatalogError):
                verify_manifest_publication(
                    manifest, audit_path, require_frozen_catalog=False
                )

            # Restore a legitimate row, then forge a fully re-signed audit
            # whose publication meaning has changed.  Hash consistency alone
            # must not make it acceptable.
            manifest.unlink()
            audit_path.unlink()
            publication_marker_path(manifest, audit_path).unlink()
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["publication"]["state_rule"] = "marker alone means published"
            audit_path.write_bytes(canonical_json_bytes(audit))
            bind_publication_marker(manifest, audit_path)
            with self.assertRaises(CatalogError):
                verify_manifest_publication(
                    manifest, audit_path, require_frozen_catalog=False
                )

    def test_verifier_rejects_marker_payload_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            audit_path.write_bytes(audit_path.read_bytes() + b" ")
            with self.assertRaises(CatalogError):
                verify_manifest_publication(
                    manifest, audit_path, require_frozen_catalog=False
                )

    def test_verifier_returns_snapshot_closed_against_path_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            original_manifest = manifest.read_bytes()
            real_read = source_module._read_regular_file
            replaced = False

            def replace_after_snapshot(
                publication: object, destination: Path
            ) -> bytes:
                nonlocal replaced
                content = real_read(publication, destination)
                if destination == manifest.resolve() and not replaced:
                    replacement = base / "replacement.jsonl"
                    replacement.write_bytes(b"concurrent replacement\n")
                    os.replace(replacement, manifest)
                    replaced = True
                return content

            with patch(
                "src.pipeline.source._read_regular_file",
                side_effect=replace_after_snapshot,
            ):
                snapshot = verify_manifest_publication(
                    manifest, audit_path, require_frozen_catalog=False
                )
            self.assertTrue(replaced)
            self.assertEqual(snapshot.manifest_bytes, original_manifest)
            self.assertNotEqual(manifest.read_bytes(), snapshot.manifest_bytes)
            self.assertEqual(snapshot.candidates[0]["event_id"], "E1")
            self.assertEqual(
                snapshot.render_contract_sha256,
                source_module.FROZEN_RENDER_CONTRACT_SHA256,
            )
            self.assertEqual(
                snapshot.render_contract["task"],
                {"id": TASK_ID, "name": TASK_NAME},
            )
            with self.assertRaises(TypeError):
                snapshot.audit["manifest_rows"] = 0
            with self.assertRaises(TypeError):
                snapshot.candidates[0]["event_id"] = "forged"

    def test_current_palette_mutation_invalidates_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            mutated = tuple((0, 0, 0) for _ in VIL_PALETTE_COLORS)
            with patch(
                "src.pipeline.source.task_config.VIL_PALETTE_COLORS", mutated
            ):
                with self.assertRaisesRegex(
                    CatalogError, "runtime VIL palette|marker or payload binding"
                ):
                    verify_manifest_publication(
                        manifest, audit_path, require_frozen_catalog=False
                    )

    def test_actual_renderer_source_and_runtime_tables_are_trusted(self) -> None:
        source_bytes = source_module._renderer_source_snapshot()
        self.assertEqual(
            hashlib.sha256(source_bytes).hexdigest(),
            source_module.FROZEN_RENDERING_SOURCE_SHA256,
        )
        with patch(
            "src.pipeline.source._renderer_source_snapshot",
            return_value=source_bytes + b"\n# source drift\n",
        ):
            with self.assertRaisesRegex(
                CatalogError, "renderer source disagrees with frozen code"
            ):
                source_module.canonical_render_contract()

        with tempfile.TemporaryDirectory() as directory:
            isolated = Path(directory)
            shutil.copytree(ROOT / "src", isolated / "src")
            copied_renderer = isolated / "src" / "pipeline" / "rendering.py"
            copied_renderer.write_bytes(
                copied_renderer.read_bytes() + b"\n# executable source drift\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "from src.pipeline.source import CatalogError, "
                        "canonical_render_contract\n"
                        "try:\n"
                        " canonical_render_contract()\n"
                        "except CatalogError as error:\n"
                        " print(error)\n"
                        " raise SystemExit(0)\n"
                        "raise SystemExit(7)\n"
                    ),
                ],
                cwd=isolated,
                env={**os.environ, "PYTHONPATH": str(isolated)},
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("renderer source disagrees with frozen code", result.stdout)

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            mutations = (
                (
                    "_VIL_COLORS",
                    np.zeros_like(source_module.task_rendering._VIL_COLORS),
                    "runtime VIL palette",
                ),
                (
                    "_IR_LUT",
                    np.zeros_like(source_module.task_rendering._IR_LUT),
                    "runtime IR LUT",
                ),
                (
                    "IR_DISPLAY_RANGES_ENCODED",
                    {"ir069": (-1, 1), "ir107": (-1, 1)},
                    "runtime renderer parameters",
                ),
            )
            for attribute, mutated, message in mutations:
                with self.subTest(attribute=attribute), patch.object(
                    source_module.task_rendering, attribute, mutated
                ):
                    with self.assertRaisesRegex(CatalogError, message):
                        verify_manifest_publication(
                            manifest, audit_path, require_frozen_catalog=False
                        )

    def test_coordinated_runtime_mutation_and_resign_cannot_cross_trust_root(
        self,
    ) -> None:
        for target in ("palette", "ir_lut", "ir_range", "prompt"):
            with (
                self.subTest(target=target),
                tempfile.TemporaryDirectory() as directory,
            ):
                base = Path(directory)
                catalog = base / "CATALOG.csv"
                manifest = base / "manifest.jsonl"
                audit_path = base / "audit.json"
                write_catalog(
                    catalog,
                    [
                        source_row("E1", modality)
                        for modality in ("ir069", "ir107", "vil")
                    ],
                )
                build_manifest(catalog, manifest, audit_path, expected_sha256=None)
                if target == "palette":
                    mutated = np.zeros_like(source_module.task_rendering._VIL_COLORS)
                    table_patch = patch.object(
                        source_module.task_rendering, "_VIL_COLORS", mutated
                    )
                    config_patch = patch.object(
                        source_module.task_config,
                        "VIL_PALETTE_COLORS",
                        tuple((0, 0, 0) for _ in VIL_PALETTE_COLORS),
                    )
                elif target == "ir_lut":
                    mutated = np.zeros_like(source_module.task_rendering._IR_LUT)
                    table_patch = patch.object(
                        source_module.task_rendering, "_IR_LUT", mutated
                    )
                    config_patch = patch.object(
                        source_module.task_config,
                        "IR_LUT_SHA256",
                        hashlib.sha256(mutated.tobytes()).hexdigest(),
                    )
                elif target == "ir_range":
                    mutated_ranges = {"ir069": (-1, 1), "ir107": (-1, 1)}
                    table_patch = patch.object(
                        source_module.task_rendering,
                        "IR_DISPLAY_RANGES_ENCODED",
                        mutated_ranges,
                    )
                    config_patch = patch.object(
                        source_module.task_config,
                        "IR_DISPLAY_RANGES_ENCODED",
                        mutated_ranges,
                    )
                else:
                    table_patch = nullcontext()
                    config_patch = patch.object(
                        source_module.task_config,
                        "PROMPT",
                        PROMPT + " Mutated prompt.",
                    )
                with table_patch, config_patch:
                    render_contract = source_module.canonical_render_contract()
                    render_digest = source_module._canonical_digest(render_contract)
                    self.assertNotEqual(
                        render_digest, source_module.FROZEN_RENDER_CONTRACT_SHA256
                    )
                    audit = json.loads(audit_path.read_text(encoding="utf-8"))
                    audit["render_contract"] = render_contract
                    audit["render_contract_sha256"] = render_digest
                    audit_path.write_bytes(canonical_json_bytes(audit))
                    marker = bind_publication_marker(manifest, audit_path)
                    self.assertEqual(marker["render_contract_sha256"], render_digest)
                    with self.assertRaisesRegex(
                        CatalogError,
                        "current code disagrees with the frozen render contract",
                    ):
                        verify_manifest_publication(manifest, audit_path)

    def test_production_verifier_requires_frozen_catalog_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / "CATALOG.csv"
            manifest = base / "manifest.jsonl"
            audit_path = base / "audit.json"
            write_catalog(
                catalog,
                [source_row("E1", modality) for modality in ("ir069", "ir107", "vil")],
            )
            build_manifest(catalog, manifest, audit_path, expected_sha256=None)
            with self.assertRaises(CatalogError):
                verify_manifest_publication(manifest, audit_path)
            verify_manifest_publication(
                manifest, audit_path, require_frozen_catalog=False
            )

    def test_dry_run_honors_num_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "CATALOG.csv"
            rows = [
                source_row(event_id, modality)
                for event_id in ("E1", "E2")
                for modality in ("ir069", "ir107", "vil")
            ]
            write_catalog(catalog, rows)
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts" / "generate.py"),
                    "--catalog",
                    str(catalog),
                    "--dry-run",
                    "--allow-unfrozen-catalog",
                    "--num-samples",
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn('"selected_count": 1', result.stdout)
        self.assertIn(
            '"selected_sample_ids": '
            '["Task_434_dual_ir_satellite_to_radar_video_translation_000000000"]',
            result.stdout,
        )


class RenderingContractTests(unittest.TestCase):
    def test_vil_task242_binding_and_boundary_golden_values(self) -> None:
        task242 = ROOT / "_release_vendor/provenance/task242-render.py"
        self.assertTrue(task242.is_file())
        self.assertEqual(
            hashlib.sha256(task242.read_bytes()).hexdigest(),
            VIL_TASK242_SOURCE_SHA256,
        )
        historical_source = task242.read_bytes()
        self.assertEqual(
            hashlib.sha256(historical_source).hexdigest(),
            VIL_TASK242_SOURCE_SHA256,
        )
        values = np.asarray(
            [
                0,
                15,
                16,
                30,
                31,
                58,
                59,
                73,
                74,
                99,
                100,
                132,
                133,
                159,
                160,
                180,
                181,
                218,
                219,
                254,
                255,
            ],
            dtype=np.uint8,
        )
        expected_indices = [
            0,
            0,
            1,
            1,
            2,
            2,
            3,
            3,
            4,
            4,
            5,
            5,
            6,
            6,
            7,
            7,
            8,
            8,
            9,
            9,
            10,
        ]
        expected = np.asarray(
            [VIL_PALETTE_COLORS[index] for index in expected_indices], dtype=np.uint8
        )
        np.testing.assert_array_equal(map_vil_values(values), expected)
        self.assertEqual(
            tuple(VIL_PALETTE_BOUNDARIES),
            (16, 31, 59, 74, 100, 133, 160, 181, 219, 255),
        )

    def test_ir_range_lut_and_clipping_are_golden(self) -> None:
        ir069 = map_ir_values(
            np.asarray([-9_000, -8_000, -4_500, -1_000, 0], dtype=np.int16),
            "ir069",
        )
        np.testing.assert_array_equal(
            ir069,
            np.asarray(
                [
                    (255, 255, 255),
                    (255, 255, 255),
                    (128, 128, 128),
                    (0, 0, 0),
                    (0, 0, 0),
                ],
                dtype=np.uint8,
            ),
        )
        ir107 = map_ir_values(
            np.asarray([-7_000, -2_500, 2_000], dtype=np.int16), "ir107"
        )
        np.testing.assert_array_equal(
            ir107,
            np.asarray(
                [(255, 255, 255), (128, 128, 128), (0, 0, 0)],
                dtype=np.uint8,
            ),
        )

    def test_renderers_reject_fill_and_invalid_encoded_vil(self) -> None:
        with self.assertRaises(ValueError):
            map_ir_values(np.asarray([0.0, np.nan]), "ir069")
        with self.assertRaises(ValueError):
            map_ir_values(np.ma.array([0, 1], mask=[False, True]), "ir107")
        for values in (
            np.asarray([-1]),
            np.asarray([256]),
            np.asarray([1.5]),
            np.asarray([np.inf]),
        ):
            with self.assertRaises(ValueError):
                map_vil_values(values)


if __name__ == "__main__":
    unittest.main()
