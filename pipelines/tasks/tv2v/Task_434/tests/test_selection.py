from __future__ import annotations

import copy
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.pipeline import generation
from src.pipeline.generation import GenerationError
from src.pipeline.selection import (
    CandidateEvidence,
    DuplicatePairEvidence,
    SelectionError,
    VilEvidence,
    MIN_REVIEWABLE_VISIBLE_FRAMES,
    MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME,
    MIN_REVIEWABLE_VISIBLE_VOXELS,
    build_and_publish_gate_b_selection,
    build_selection_payload,
    compute_vil_evidence,
    measure_duplicate_pairs,
    publish_selection,
    select_gate_b_cohort,
    selection_marker_path,
    selection_payload_sha256,
    verify_selection_publication,
)


ORIGINS = {
    "R": "random-selected (R-prefix)",
    "S": "storm-event-selected (S-prefix)",
}


def _candidate_evidence(
    ordinal: int,
    *,
    prefix: str,
    split: str,
    year: int,
    event_id: str | None = None,
    spatial_id: str | None = None,
    encoded_sum: int | None = None,
    visible: int = 5_000,
    offset: tuple[int, int] = (0, 0),
    event_footprints: int = 1,
) -> CandidateEvidence:
    event_id = event_id or f"{prefix}{ordinal:05d}"
    spatial_id = spatial_id or f"spatial-{ordinal}"
    encoded_sum = (
        encoded_sum
        if encoded_sum is not None
        else visible * 31 + ordinal * 1_000
    )
    vil_time = datetime(year, 7, 1, 12, 0, 0)
    source_times = {
        "ir069": (vil_time + timedelta(seconds=offset[0])).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "ir107": (vil_time + timedelta(seconds=offset[1])).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "vil": vil_time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return CandidateEvidence(
        ordinal=ordinal,
        sample_id=(
            "Task_434_dual_ir_satellite_to_radar_video_translation_"
            f"{ordinal:09d}"
        ),
        event_id=event_id,
        spatial_id=spatial_id,
        split=split,
        source_year=year,
        event_selection_kind=ORIGINS[prefix],
        source_times_utc=tuple(source_times.items()),
        ir069_minus_vil_seconds=offset[0],
        ir107_minus_vil_seconds=offset[1],
        max_abs_center_offset_seconds=max(abs(offset[0]), abs(offset[1])),
        accepted_event_footprint_count=event_footprints,
        vil=VilEvidence(
            voxel_count=10_000,
            encoded_sum=encoded_sum,
            encoded_max=min(255, 31 + ordinal),
            nonzero_voxels=visible,
            visible_echo_voxels=visible,
            reviewable_visible_frame_count=(
                MIN_REVIEWABLE_VISIBLE_FRAMES
                if visible >= MIN_REVIEWABLE_VISIBLE_VOXELS
                else 0
            ),
            peak_visible_echo_pixels_per_frame=(
                MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME
                if visible >= MIN_REVIEWABLE_VISIBLE_VOXELS
                else min(visible, MIN_REVIEWABLE_VISIBLE_PIXELS_PER_FRAME - 1)
            ),
            palette_class_counts=(10_000 - visible, 0, visible, 0, 0, 0, 0, 0, 0, 0, 0),
            tensor_sha256=f"{ordinal + 1:064x}",
        ),
        activity_rank=ordinal,
    )


def _population() -> tuple[CandidateEvidence, ...]:
    return (
        _candidate_evidence(
            0,
            prefix="R",
            split="train",
            year=2018,
            event_id="R-DUPLICATE",
            spatial_id="footprint-a",
            encoded_sum=31 * MIN_REVIEWABLE_VISIBLE_VOXELS,
            visible=MIN_REVIEWABLE_VISIBLE_VOXELS,
            event_footprints=2,
        ),
        _candidate_evidence(
            1,
            prefix="R",
            split="train",
            year=2018,
            event_id="R-DUPLICATE",
            spatial_id="footprint-b",
            event_footprints=2,
        ),
        _candidate_evidence(2, prefix="S", split="train", year=2018),
        _candidate_evidence(3, prefix="R", split="test", year=2019),
        _candidate_evidence(4, prefix="S", split="test", year=2019),
        _candidate_evidence(
            5, prefix="R", split="test", year=2019, offset=(-285, 120)
        ),
        _candidate_evidence(6, prefix="S", split="train", year=2018),
        _candidate_evidence(7, prefix="R", split="train", year=2018),
        _candidate_evidence(8, prefix="S", split="test", year=2019),
        _candidate_evidence(9, prefix="R", split="test", year=2019),
        _candidate_evidence(10, prefix="S", split="train", year=2018),
        _candidate_evidence(
            11,
            prefix="S",
            split="test",
            year=2019,
            encoded_sum=1_000_000,
            visible=9_000,
        ),
    )


def _pair() -> DuplicatePairEvidence:
    return DuplicatePairEvidence(
        event_id="R-DUPLICATE",
        ordinal_a=0,
        ordinal_b=1,
        spatial_id_a="footprint-a",
        spatial_id_b="footprint-b",
        palette_class_disagreement_voxels=700,
        raw_absolute_difference_sum=9_000,
        encoded_sum_difference=90,
    )


class VilEvidenceTests(unittest.TestCase):
    def test_histogram_uses_first_visibly_distinct_palette_value(self) -> None:
        values = np.asarray([0, 15, 16, 30, 31, 58, 133, 255], dtype=np.uint8)
        evidence = compute_vil_evidence(values.reshape(2, 2, 2), expected_shape=(2, 2, 2))
        self.assertEqual(evidence.voxel_count, 8)
        self.assertEqual(evidence.encoded_sum, sum(map(int, values)))
        self.assertEqual(evidence.encoded_max, 255)
        self.assertEqual(evidence.nonzero_voxels, 7)
        self.assertEqual(evidence.visible_echo_voxels, 4)
        self.assertEqual(evidence.reviewable_visible_frame_count, 0)
        self.assertEqual(evidence.peak_visible_echo_pixels_per_frame, 2)
        self.assertEqual(evidence.palette_class_counts, (2, 2, 2, 0, 0, 0, 1, 0, 0, 0, 1))
        self.assertEqual(sum(evidence.palette_class_counts), evidence.voxel_count)

    def test_wrong_dtype_and_shape_fail_closed(self) -> None:
        with self.assertRaisesRegex(SelectionError, "shape"):
            compute_vil_evidence(np.zeros((2, 2), dtype=np.uint8), expected_shape=(2, 2, 2))
        with self.assertRaisesRegex(SelectionError, "dtype"):
            compute_vil_evidence(np.zeros((2, 2, 2), dtype=np.int16), expected_shape=(2, 2, 2))


class CohortSelectionTests(unittest.TestCase):
    def test_exact_eight_are_deterministic_and_cover_every_required_risk(self) -> None:
        population = _population()
        first = select_gate_b_cohort(population, (_pair(),))
        repeated = select_gate_b_cohort(tuple(reversed(population)), (_pair(),))
        self.assertEqual(first.ordinals, repeated.ordinals)
        self.assertEqual(len(first.ordinals), 8)
        self.assertEqual(len(set(first.ordinals)), 8)
        self.assertTrue({0, 1, 5, 11}.issubset(first.ordinals))
        self.assertEqual(first.low_activity_ordinal, 0)
        self.assertEqual(first.high_activity_ordinal, 11)
        self.assertEqual(first.maximum_offset_ordinal, 5)
        chosen = [population[index] for index in first.ordinals]
        self.assertEqual(
            {item.origin_split_cell for item in chosen},
            {
                (ORIGINS["R"], "train"),
                (ORIGINS["R"], "test"),
                (ORIGINS["S"], "train"),
                (ORIGINS["S"], "test"),
            },
        )
        self.assertEqual({item.source_year for item in chosen}, {2018, 2019})

    def test_one_pixel_boundary_case_is_not_human_reviewable(self) -> None:
        population = list(_population())
        one_pixel = _candidate_evidence(
            12,
            prefix="R",
            split="train",
            year=2018,
            encoded_sum=31,
            visible=1,
        )
        population.append(one_pixel)
        selected = select_gate_b_cohort(tuple(population), (_pair(),))
        self.assertNotIn(one_pixel.ordinal, selected.ordinals)
        self.assertEqual(selected.low_activity_ordinal, 0)

    def test_missing_visible_duplicate_pair_and_offset_fail_closed(self) -> None:
        population = _population()
        invisible_pair = copy.copy(_pair())
        invisible_pair = DuplicatePairEvidence(
            **{
                **invisible_pair.__dict__,
                "palette_class_disagreement_voxels": 0,
            }
        )
        with self.assertRaisesRegex(SelectionError, "visibly distinct"):
            select_gate_b_cohort(population, (invisible_pair,))

        no_offset = tuple(
            CandidateEvidence(
                **{
                    **item.__dict__,
                    "ir069_minus_vil_seconds": 0,
                    "ir107_minus_vil_seconds": 0,
                    "max_abs_center_offset_seconds": 0,
                }
            )
            for item in population
        )
        with self.assertRaisesRegex(SelectionError, "nonzero"):
            select_gate_b_cohort(no_offset, (_pair(),))

    def test_duplicate_pair_compares_rendered_rgb_not_duplicate_gray_bins(self) -> None:
        candidates = (
            {
                "ordinal": 0,
                "event_id": "R-DUPLICATE",
                "spatial_id": "footprint-a",
            },
            {
                "ordinal": 1,
                "event_id": "R-DUPLICATE",
                "spatial_id": "footprint-b",
            },
        )
        arrays = (
            np.asarray([0, 31], dtype=np.uint8),
            np.asarray([16, 30], dtype=np.uint8),
        )
        with mock.patch(
            "src.pipeline.selection._read_vil", side_effect=arrays
        ):
            pairs = measure_duplicate_pairs(
                candidates,
                _population()[:2],
                SimpleNamespace(),
            )
        self.assertEqual(len(pairs), 1)
        # 0 and 16 render to the same gray; only green 31 versus gray 30 differs.
        self.assertEqual(pairs[0].palette_class_disagreement_voxels, 1)
        self.assertEqual(pairs[0].raw_absolute_difference_sum, 17)


class SelectionPublicationTests(unittest.TestCase):
    def _payload(self) -> dict[str, object]:
        population = _population()
        cohort = select_gate_b_cohort(population, (_pair(),))
        return build_selection_payload(
            population,
            cohort,
            pipeline_commit="a" * 40,
            source_manifest_sha256="b" * 64,
            render_contract_sha256="c" * 64,
            raw_acquisition_receipt_sha256="f" * 64,
            raw_inventory_sha256="d" * 64,
            preflight={
                "candidate_count": len(population),
                "source_object_count": 3,
                "verified_binding_count": len(population) * 3,
                "verified_tensor_count": len(population) * 3,
            },
        )

    def test_create_only_publication_is_committed_verified_and_idempotent(self) -> None:
        payload = self._payload()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "task434.gate-b-selection.json"
            first = publish_selection(output, payload)
            repeated = publish_selection(output, payload)
            self.assertEqual(first, repeated)
            self.assertTrue(output.is_file())
            self.assertTrue(selection_marker_path(output).is_file())
            observed = verify_selection_publication(
                output,
                expected_selection_sha256=first["selection_sha256"],
                expected_source_manifest_sha256="b" * 64,
                expected_raw_acquisition_receipt_sha256="f" * 64,
                expected_raw_inventory_sha256="d" * 64,
            )
            self.assertEqual(observed, payload)

            conflict = copy.deepcopy(payload)
            conflict["pipeline_commit"] = "e" * 40
            with self.assertRaisesRegex(SelectionError, "refusing to overwrite"):
                publish_selection(output, conflict)
            self.assertEqual(verify_selection_publication(output), payload)

    def test_payload_is_offline_and_uses_exact_event_selection_authority(self) -> None:
        payload = self._payload()
        self.assertFalse(payload["model_visible"])
        self.assertFalse(payload["target_statistics_in_sample_metadata"])
        rendered = str(payload).casefold()
        self.assertEqual(payload["policy"]["event_selection_authority"], ORIGINS)
        self.assertNotIn("data_min", rendered)
        self.assertNotIn("data_max", rendered)

        inconsistent = copy.deepcopy(payload)
        first = inconsistent["entries"][0]
        first["source_times_utc"]["vil"] = "2019-07-01 12:00:00"
        with self.assertRaisesRegex(SelectionError, "source year"):
            publish_selection(Path("unused.json"), inconsistent)

    def test_committed_marker_never_repairs_a_missing_payload(self) -> None:
        payload = self._payload()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selection.json"
            publish_selection(output, payload)
            output.unlink()
            with self.assertRaisesRegex(SelectionError, "missing its exact payload"):
                publish_selection(output, payload)
            self.assertFalse(output.exists())

    def test_verifier_rejects_file_mutation_and_wrong_runtime_bindings(self) -> None:
        payload = self._payload()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selection.json"
            publish_selection(output, payload)
            with self.assertRaisesRegex(SelectionError, "pipeline commit"):
                verify_selection_publication(
                    output, expected_pipeline_commit="9" * 40
                )
            with self.assertRaisesRegex(SelectionError, "render contract"):
                verify_selection_publication(
                    output, expected_render_contract_sha256="9" * 64
                )

            original_read = generation.os.read
            changed = False

            def mutate_after_first_read(descriptor: int, count: int) -> bytes:
                nonlocal changed
                block = original_read(descriptor, count)
                if block and not changed:
                    changed = True
                    output.write_bytes(output.read_bytes() + b" ")
                return block

            with mock.patch(
                "src.pipeline.selection.os.read",
                side_effect=mutate_after_first_read,
            ), self.assertRaisesRegex(SelectionError, "changed while read"):
                verify_selection_publication(output)

    def test_generation_resolves_exact_committed_entries_not_bare_ordinals(self) -> None:
        payload = self._payload()
        population = _population()
        candidates = tuple(
            {
                "ordinal": item.ordinal,
                "sample_id": item.sample_id,
                "event_id": item.event_id,
                "spatial_id": item.spatial_id,
                "split": item.split,
                "modalities": {
                    modality: {"time_utc": dict(item.source_times_utc)[modality]}
                    for modality in ("ir069", "ir107", "vil")
                },
            }
            for item in population
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selection.json"
            publication = publish_selection(output, payload)
            selected, bindings, digest = generation._resolve_gate_b_selection(
                output,
                candidates,
                expected_selection_sha256=publication["selection_sha256"],
                pipeline_commit="a" * 40,
                source_manifest_sha256="b" * 64,
                render_contract_sha256="c" * 64,
                raw_acquisition_receipt_sha256="f" * 64,
                raw_inventory_sha256="d" * 64,
            )
            self.assertEqual(
                [candidate["ordinal"] for candidate in selected],
                payload["selected_ordinals"],
            )
            self.assertEqual(digest, selection_payload_sha256(payload))
            self.assertEqual(set(bindings), set(payload["selected_ordinals"]))
            self.assertTrue(
                all(
                    set(binding)
                    == {"schema_version", "selection_sha256", "entry_sha256"}
                    for binding in bindings.values()
                )
            )

            changed = list(copy.deepcopy(candidates))
            changed[payload["selected_ordinals"][0]]["event_id"] = "R-WRONG"
            with self.assertRaisesRegex(
                GenerationError, "disagrees with manifest ordinal"
            ):
                generation._resolve_gate_b_selection(
                    output,
                    tuple(changed),
                    expected_selection_sha256=publication["selection_sha256"],
                    pipeline_commit="a" * 40,
                    source_manifest_sha256="b" * 64,
                    render_contract_sha256="c" * 64,
                    raw_acquisition_receipt_sha256="f" * 64,
                    raw_inventory_sha256="d" * 64,
                )


class SelectionOrchestrationTests(unittest.TestCase):
    def test_preflight_and_snapshot_rehash_finish_before_publication(self) -> None:
        population = _population()
        cohort = select_gate_b_cohort(population, (_pair(),))
        candidates = tuple({"ordinal": index} for index in range(len(population)))
        publication = SimpleNamespace(
            candidates=candidates,
            audit={"manifest_sha256": "b" * 64},
            render_contract_sha256="c" * 64,
        )
        state = {"preflight": False, "closed": False}
        snapshot = SimpleNamespace(
            acquisition_receipt_sha256="f" * 64,
            inventory_sha256="d" * 64,
        )

        @contextmanager
        def opened_snapshot(*_args, **kwargs):
            self.assertEqual(
                kwargs["expected_acquisition_receipt_sha256"], "f" * 64
            )
            self.assertEqual(kwargs["expected_inventory_sha256"], "d" * 64)
            try:
                yield snapshot
            finally:
                state["closed"] = True

        def preflight(*_args, **_kwargs):
            state["preflight"] = True
            return {
                "candidate_count": len(population),
                "source_object_count": 1,
                "verified_binding_count": len(population) * 3,
                "verified_tensor_count": len(population) * 3,
            }

        def collect(*_args, **_kwargs):
            self.assertTrue(state["preflight"])
            return population

        def publish(_path, _payload):
            self.assertTrue(state["closed"])
            return {"published": True}

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "src.pipeline.selection.verify_manifest_publication",
            return_value=publication,
        ), mock.patch(
            "src.pipeline.selection.open_verified_source_snapshot",
            side_effect=opened_snapshot,
        ), mock.patch(
            "src.pipeline.selection.scan_candidate_sources",
            side_effect=preflight,
        ), mock.patch(
            "src.pipeline.selection.collect_candidate_evidence",
            side_effect=collect,
        ), mock.patch(
            "src.pipeline.selection.measure_duplicate_pairs",
            return_value=(_pair(),),
        ), mock.patch(
            "src.pipeline.selection.select_gate_b_cohort",
            return_value=cohort,
        ), mock.patch(
            "src.pipeline.selection.publish_selection",
            side_effect=publish,
        ):
            result = build_and_publish_gate_b_selection(
                Path(directory) / "manifest.jsonl",
                Path(directory) / "audit.json",
                Path(directory) / "data",
                Path(directory) / "inventory.json",
                Path(directory) / "selection.json",
                pipeline_commit="a" * 40,
                expected_raw_acquisition_receipt_sha256="f" * 64,
                expected_raw_inventory_sha256="d" * 64,
                expected_candidate_count=len(population),
                expected_source_object_count=1,
                expected_binding_count=len(population) * 3,
            )
        self.assertEqual(result, {"published": True})
        self.assertTrue(state["preflight"])
        self.assertTrue(state["closed"])

    def test_snapshot_rehash_failure_cannot_publish_a_selection_marker(self) -> None:
        population = _population()
        candidates = tuple({"ordinal": index} for index in range(len(population)))
        publication = SimpleNamespace(
            candidates=candidates,
            audit={"manifest_sha256": "b" * 64},
            render_contract_sha256="c" * 64,
        )
        snapshot = SimpleNamespace(
            acquisition_receipt_sha256="f" * 64,
            inventory_sha256="d" * 64,
        )

        @contextmanager
        def changed_snapshot(*_args, **_kwargs):
            yield snapshot
            raise GenerationError("Raw HDF5 object changed during selection")

        preflight = {
            "candidate_count": len(population),
            "source_object_count": 1,
            "verified_binding_count": len(population) * 3,
            "verified_tensor_count": len(population) * 3,
        }
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "src.pipeline.selection.verify_manifest_publication",
            return_value=publication,
        ), mock.patch(
            "src.pipeline.selection.open_verified_source_snapshot",
            side_effect=changed_snapshot,
        ), mock.patch(
            "src.pipeline.selection.scan_candidate_sources",
            return_value=preflight,
        ), mock.patch(
            "src.pipeline.selection.collect_candidate_evidence",
            return_value=population,
        ), mock.patch(
            "src.pipeline.selection.measure_duplicate_pairs",
            return_value=(_pair(),),
        ), mock.patch(
            "src.pipeline.selection.publish_selection"
        ) as publish:
            with self.assertRaisesRegex(SelectionError, "changed during selection"):
                build_and_publish_gate_b_selection(
                    Path(directory) / "manifest.jsonl",
                    Path(directory) / "audit.json",
                    Path(directory) / "data",
                    Path(directory) / "inventory.json",
                    Path(directory) / "selection.json",
                    pipeline_commit="a" * 40,
                    expected_raw_acquisition_receipt_sha256="f" * 64,
                    expected_raw_inventory_sha256="d" * 64,
                    expected_candidate_count=len(population),
                    expected_source_object_count=1,
                    expected_binding_count=len(population) * 3,
                )
        publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
