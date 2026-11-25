from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample_directory  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DATASET_ORDER,
    DAVIS,
    PROMPT_TEXT,
    REFERENCE_PATH,
    RGB_STACKING,
    canonical_sample_id,
)
from src.pipeline.pipeline import generate, validate_sample, write_sample  # noqa: E402
from src.pipeline.render import render_query_frame, render_target_frames  # noqa: E402
from src.pipeline.selection import (  # noqa: E402
    build_gate_b_selection,
    selection_ordinals,
    source_census_sha256,
    validate_selection_manifest,
)
from src.pipeline.tapvid import (  # noqa: E402
    iter_candidates,
    iter_examples_from_payload,
    normalize_example,
    visible_pixel_centers,
)
from scripts.audit_validation import (  # noqa: E402
    SCHEMA as AUDIT_SCHEMA,
    audit_sha256,
    write_create_only,
)


COMMIT = "a" * 40


def _example_value(offset: int = 0) -> dict[str, np.ndarray]:
    frames = np.zeros((5, 16, 16, 3), dtype=np.uint8)
    for index in range(5):
        frames[index, :, :, :] = (offset + index * 12) % 256
    points = np.array(
        [
            [
                [0.10, 0.20],
                [0.20, 0.25],
                [0.35, 0.30],
                [0.50, 0.40],
                [0.65, 0.55],
            ],
            [
                [0.80, 0.80],
                [0.75, 0.75],
                [0.70, 0.70],
                [0.65, 0.65],
                [0.60, 0.60],
            ],
            [
                [0.50, 0.50],
                [0.50, 0.50],
                [0.50, 0.50],
                [0.50, 0.50],
                [0.50, 0.50],
            ],
        ],
        dtype=np.float32,
    )
    occluded = np.array(
        [
            [True, False, False, True, False],
            [False, False, True, True, True],
            [True, True, False, True, True],
        ],
        dtype=np.bool_,
    )
    return {"video": frames, "points": points, "occluded": occluded}


def _candidates():
    example = normalize_example(DAVIS, "fixture", 0, _example_value())
    return list(iter_candidates([example]))


def _fake_writer(frames: np.ndarray, path: str | Path, fps: float) -> None:
    digest = hashlib.sha256()
    digest.update(str(float(fps)).encode("ascii"))
    digest.update(str(tuple(frames.shape)).encode("ascii"))
    digest.update(frames.tobytes())
    Path(path).write_bytes(b"synthetic-mp4\0" + digest.digest())


def _selection_census() -> dict[str, object]:
    records = []
    ordinal = 0
    for spec in (DAVIS, RGB_STACKING):
        for index in range(12):
            output_frames = 6 + index
            query_frame = index
            occluded_frames = 0 if index % 2 == 0 else 2
            visible_intervals = 2 if index in {3, 9} else 1
            records.append(
                {
                    "ordinal": ordinal,
                    "sample_id": canonical_sample_id(ordinal),
                    "dataset": spec.key,
                    "source_video_id": f"{spec.key}-video-{index:02d}",
                    "source_video_order": index,
                    "source_track_index": index,
                    "source_query_frame": query_frame,
                    "source_num_frames": query_frame + output_frames,
                    "output_num_frames": output_frames,
                    "width": 32 if index < 6 else 64,
                    "height": 24 if index < 6 else 48,
                    "visible_frames": output_frames - occluded_frames,
                    "occluded_frames": occluded_frames,
                    "visible_intervals": visible_intervals,
                    "max_displacement_px": float(index * 10),
                    "minimum_border_distance_px": index,
                }
            )
            ordinal += 1
    value: dict[str, object] = {
        "schema": "task322-source-census/1",
        "task_id": "Task_322",
        "task_name": "reference_conditioned_physical_point_tracking",
        "candidate_order": [
            "dataset:davis,rgb_stacking",
            "video:unicode_name_or_publisher_index",
            "track:publisher_index",
        ],
        "archives": [
            {
                "dataset": spec.key,
                "uri": spec.archive_uri,
                "bytes": spec.archive_bytes,
                "sha256": spec.archive_sha256,
                "version_id": spec.archive_version_id,
            }
            for spec in DATASET_ORDER
        ],
        "candidate_count": len(records),
        "candidate_count_by_dataset": {"davis": 12, "rgb_stacking": 12},
        "first_ordinal": 0,
        "last_ordinal": len(records) - 1,
        "candidates": records,
    }
    value["census_sha256"] = source_census_sha256(value)
    return value


class Task322Rv2vTests(unittest.TestCase):
    def test_validation_evidence_digest_and_create_only_write(self) -> None:
        value = {"schema_version": AUDIT_SCHEMA, "payload": {"sample_count": 8}}
        value["audit_sha256"] = audit_sha256(value)
        self.assertEqual(value["audit_sha256"], audit_sha256(value))
        changed = json.loads(json.dumps(value))
        changed["payload"]["sample_count"] = 7
        self.assertNotEqual(value["audit_sha256"], audit_sha256(changed))
        with tempfile.TemporaryDirectory() as temporary_name:
            output = Path(temporary_name) / "audit.json"
            payload = (json.dumps(value, sort_keys=True) + "\n").encode("utf-8")
            self.assertEqual(write_create_only(output, payload), "written")
            self.assertEqual(write_create_only(output, payload), "verified-existing")
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                write_create_only(output, payload + b"different")

    def test_candidate_order_and_first_visible_rebase(self) -> None:
        candidates = _candidates()
        self.assertEqual(len(candidates), 2)
        self.assertEqual([candidate.ordinal for candidate in candidates], [0, 1])
        self.assertEqual([candidate.track_index for candidate in candidates], [0, 1])
        self.assertEqual(candidates[0].source_query_frame, 1)
        self.assertEqual(candidates[0].frames.shape[0], 4)
        self.assertEqual(candidates[1].source_query_frame, 0)
        self.assertEqual(canonical_sample_id(0), (
            "Task_322_reference_conditioned_physical_point_tracking_000000000"
        ))

    def test_davis_video_names_are_unicode_sorted_before_tracks(self) -> None:
        payload = {"z-video": _example_value(30), "a-video": _example_value(60)}
        examples = list(iter_examples_from_payload(payload, DAVIS))
        self.assertEqual(
            [example.source_video_id for example in examples],
            ["a-video", "z-video"],
        )
        candidates = list(iter_candidates(examples))
        self.assertEqual(candidates[0].example.source_video_id, "a-video")
        self.assertEqual(candidates[0].track_index, 0)
        self.assertEqual(candidates[2].example.source_video_id, "z-video")

    def test_target_draws_only_current_visible_point_without_history(self) -> None:
        candidate = _candidates()[0]
        centers = visible_pixel_centers(candidate)
        self.assertEqual(centers[2], None)
        target = render_target_frames(candidate.frames, centers)
        self.assertFalse(np.array_equal(target[0], candidate.frames[0]))
        self.assertFalse(np.array_equal(target[1], candidate.frames[1]))
        self.assertTrue(np.array_equal(target[2], candidate.frames[2]))
        self.assertFalse(np.array_equal(target[3], candidate.frames[3]))
        query = render_query_frame(candidate.frames[0], centers[0])
        self.assertTrue(np.array_equal(query, target[0]))
        self.assertTrue(np.array_equal(candidate.frames[2], target[2]))

    def test_write_validate_resume_and_reference_tamper_rejection(self) -> None:
        candidate = _candidates()[0]
        with tempfile.TemporaryDirectory() as temporary_name:
            output = Path(temporary_name) / "output"
            status, sample = write_sample(
                candidate,
                output,
                COMMIT,
                video_writer=_fake_writer,
                probe_media=False,
            )
            self.assertEqual(status, "written")
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {
                    "input_video.mp4",
                    "target_video.mp4",
                    "prompt.txt",
                    "metadata.json",
                    "reference",
                },
            )
            result = validate_sample_directory(sample, expected_commit=COMMIT)
            self.assertEqual(result["payload_object_count"], 5)
            metadata = json.loads((sample / "metadata.json").read_text("utf-8"))
            self.assertEqual(metadata["task"]["modality"], "rv2v")
            self.assertEqual(metadata["source"]["sample_id"], "davis/fixture/track_000000")
            self.assertEqual(metadata["optional"]["source_query_frame"], 1)
            self.assertEqual(metadata["optional"]["output_query_frame"], 0)
            self.assertEqual(
                metadata["optional"]["visibility_contract"][
                    "marker_on_occluded_frames"
                ],
                False,
            )
            self.assertEqual(
                metadata["optional"]["render_contract"]["history"],
                "none",
            )
            self.assertEqual(
                metadata["reference"]["assets"][0]["path"], REFERENCE_PATH
            )
            self.assertEqual(
                (sample / "prompt.txt").read_text("utf-8"),
                PROMPT_TEXT + "\n",
            )
            status, resumed = write_sample(
                candidate,
                output,
                COMMIT,
                video_writer=_fake_writer,
                probe_media=False,
            )
            self.assertEqual((status, resumed), ("skipped", sample))
            (sample / REFERENCE_PATH).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "reference byte count differs"):
                validate_sample(
                    sample,
                    expected_commit=COMMIT,
                    expected_candidate=candidate,
                    probe_media=False,
                )

    def test_first_n_resume_never_advances(self) -> None:
        candidates = _candidates()
        with tempfile.TemporaryDirectory() as temporary_name:
            output = Path(temporary_name) / "output"
            first = generate(
                candidates,
                output,
                COMMIT,
                num_samples=1,
                video_writer=_fake_writer,
                probe_media=False,
            )
            second = generate(
                candidates,
                output,
                COMMIT,
                num_samples=1,
                video_writer=_fake_writer,
                probe_media=False,
            )
            self.assertEqual((first["written"], first["skipped"]), (1, 0))
            self.assertEqual((second["written"], second["skipped"]), (0, 1))
            self.assertEqual([path.name for path in output.iterdir()], [
                "Task_322_reference_conditioned_physical_point_tracking_000000000"
            ])

    def test_unsorted_or_duplicate_ordinals_fail_closed(self) -> None:
        for ordinals in ([1, 0], [0, 0]):
            with self.subTest(ordinals=ordinals), self.assertRaisesRegex(
                ValueError, "sorted and unique"
            ):
                generate(
                    _candidates(),
                    Path("unused"),
                    COMMIT,
                    ordinals=list(ordinals),
                    video_writer=_fake_writer,
                    probe_media=False,
                )

    def test_invalid_visible_coordinate_fails_closed(self) -> None:
        value = _example_value()
        value["points"][0, 1, 0] = np.nan
        example = normalize_example(DAVIS, "bad", 0, value)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            list(iter_candidates([example]))

    def test_gate_b_selection_is_deterministic_balanced_and_coverage_backed(self) -> None:
        census = _selection_census()
        expected_digest = str(census["census_sha256"])
        first = build_gate_b_selection(
            census,
            source_file_sha256="f" * 64,
            expected_census_sha256=expected_digest,
            expected_candidate_count=24,
        )
        second = build_gate_b_selection(
            census,
            source_file_sha256="f" * 64,
            expected_census_sha256=expected_digest,
            expected_candidate_count=24,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["formal_validation_sample_count"], 8)
        self.assertEqual(
            first["dataset_sample_counts"], {"davis": 4, "rgb_stacking": 4}
        )
        self.assertEqual(len({row["source_video_id"] for row in first["samples"]}), 8)
        self.assertEqual(
            {item["stratum"] for item in first["coverage"]},
            set(first["selection_policy"]["required_strata"]),
        )
        self.assertEqual(
            selection_ordinals(first),
            [row["ordinal"] for row in first["samples"]],
        )
        validate_selection_manifest(first)

    def test_gate_b_selection_rejects_census_or_coverage_drift(self) -> None:
        census = _selection_census()
        expected_digest = str(census["census_sha256"])
        census["candidates"][0]["width"] = 33
        with self.assertRaisesRegex(ValueError, "embedded digest differs"):
            build_gate_b_selection(
                census,
                source_file_sha256="f" * 64,
                expected_census_sha256=expected_digest,
                expected_candidate_count=24,
            )

        census = _selection_census()
        selection = build_gate_b_selection(
            census,
            source_file_sha256="f" * 64,
            expected_census_sha256=str(census["census_sha256"]),
            expected_candidate_count=24,
        )
        selection["coverage"][0]["sample_ids"] = []
        with self.assertRaisesRegex(ValueError, "selection digest differs"):
            validate_selection_manifest(selection)


if __name__ == "__main__":
    unittest.main()
