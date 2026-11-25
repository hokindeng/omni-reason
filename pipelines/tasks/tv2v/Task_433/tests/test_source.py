from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_FRAMES_PER_SEQUENCE,
    EXPECTED_SEQUENCE_COUNTS,
    PROMPT,
    SOURCE_FPS,
    SPLITS,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
)
from src.pipeline.contracts import validate_candidate  # noqa: E402
from src.pipeline.render_contract import (  # noqa: E402
    AmbiguousDisplayIdentity,
    LabelLayoutError,
    RenderContractError,
    canonicalize_window,
    layout_frame,
    project_pitch_coordinate,
    render_contract_payload,
    render_contract_sha256,
    render_target_frame,
)
from src.pipeline.source import (  # noqa: E402
    SourceError,
    build_manifest,
    parse_sequence,
    publication_marker_path,
    scan_dataset,
    verify_manifest_publication,
)
from src.pipeline import source as source_module  # noqa: E402


def fixture_sequence_ids() -> dict[str, list[str]]:
    next_id = 1
    result: dict[str, list[str]] = {}
    for split in SPLITS:
        count = EXPECTED_SEQUENCE_COUNTS[split]
        result[split] = [
            f"SNGS-{number:03d}"
            for number in range(next_id, next_id + count)
        ]
        next_id += count
    return result


def empty_scan_result() -> tuple[list[dict], dict]:
    """Small-content but full-identity 164-sequence publication fixture."""

    sequence_ids = fixture_sequence_ids()
    empty_visible = hashlib.sha256(
        json.dumps([[]] * WINDOW_FRAMES, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    rows: list[dict] = []
    for split in SPLITS:
        for sequence in sequence_ids[split]:
            ordinal = len(rows)
            frame_members = [
                {
                    "path": f"{split}/{sequence}/{index:06d}.jpg",
                    "sha256": hashlib.sha256(
                        f"fixture:{split}:{sequence}:{index}".encode("utf-8")
                    ).hexdigest(),
                }
                for index in range(1, WINDOW_FRAMES + 1)
            ]
            rows.append(
                {
                    "sample_id": f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}",
                    "ordinal": ordinal,
                    "logical_source_id": (
                        f"{split}:{sequence}:frames-000000-000149"
                    ),
                    "split": split,
                    "sequence": sequence,
                    "sequence_number": int(sequence.removeprefix("SNGS-")),
                    "window_index": 0,
                    "start_frame_index": 0,
                    "end_frame_index_exclusive": WINDOW_FRAMES,
                    "frame_count": WINDOW_FRAMES,
                    "source_fps": SOURCE_FPS,
                    "first_frame": f"{split}/{sequence}/000001.jpg",
                    "last_frame": f"{split}/{sequence}/000150.jpg",
                    "frame_member_inventory_sha256": (
                        source_module._window_member_inventory_sha256(frame_members)
                    ),
                    "label_path": f"{split}/{sequence}/Labels-GameState.json",
                    "label_sha256": hashlib.sha256(
                        f"fixture:{split}:{sequence}".encode("utf-8")
                    ).hexdigest(),
                    "person_annotation_rows": 0,
                    "canonical_display_track_count": 0,
                    "canonical_visible_state_sha256": empty_visible,
                    "display_identity_authority": (
                        "observable-first-appearance-v1;raw-track-id-forbidden"
                    ),
                    "render_contract_sha256": render_contract_sha256(),
                    "target_authority": "official-v1.3-bbox_pitch-bottom-middle",
                }
            )
    source_windows = sum(EXPECTED_SEQUENCE_COUNTS.values()) * (
        EXPECTED_FRAMES_PER_SEQUENCE // WINDOW_FRAMES
    )
    sealed_sequences = [
        {
            "split": split,
            "sequence": sequence,
            "member_inventory_sha256": hashlib.sha256(
                f"sealed:{split}:{sequence}".encode("utf-8")
            ).hexdigest(),
            "member_count": EXPECTED_FRAMES_PER_SEQUENCE + 1,
            "jpeg_count": EXPECTED_FRAMES_PER_SEQUENCE,
            "label_count": 1,
        }
        for split in SPLITS
        for sequence in sequence_ids[split]
    ]
    audit = {
        "sequence_counts": dict(EXPECTED_SEQUENCE_COUNTS),
        "sequence_ids_by_split": sequence_ids,
        "sequence_count": sum(EXPECTED_SEQUENCE_COUNTS.values()),
        "candidate_windows": len(rows),
        "candidate_split_counts": dict(EXPECTED_SEQUENCE_COUNTS),
        "frames_per_sequence": EXPECTED_FRAMES_PER_SEQUENCE,
        "window_frames": WINDOW_FRAMES,
        "person_annotation_rows": 0,
        "frames_without_annotated_people": (
            sum(EXPECTED_SEQUENCE_COUNTS.values()) * EXPECTED_FRAMES_PER_SEQUENCE
        ),
        "member_inventory_mode": source_module.UNVERIFIED_MEMBER_INVENTORY_MODE,
        "sealed_sequence_inventories": sealed_sequences,
        "sealed_member_inventory": None,
        "sealed_member_inventory_sha256": (
            source_module._complete_inventory_sha256(sealed_sequences)
        ),
        "sealed_member_count": source_module.EXPECTED_MEMBER_COUNT,
        "sealed_jpeg_count": source_module.EXPECTED_JPEG_COUNT,
        "sealed_label_count": source_module.EXPECTED_LABEL_COUNT,
        "archive_identities": None,
        "source_policy": "official annotated people only; no interpolation or synthesis",
        "display_identity_policy": (
            "observable-first-appearance-v1; raw track ID is join-only"
        ),
        "excluded_windows": {
            "ambiguous_observable_display_identity": source_windows - len(rows)
        },
    }
    return rows, audit


def verify_test_publication(manifest: Path, audit_path: Path):
    """Exercise the public consumer with an independently injected test authority."""

    trusted = {
        split: tuple(sequence_ids)
        for split, sequence_ids in fixture_sequence_ids().items()
    }
    paths = source_module._publication_paths(manifest, audit_path)
    directory_fd, directory_metadata = source_module._open_stable_directory(
        paths.directory,
        paths.directory_identity,
    )
    try:
        result = source_module._verify_manifest_publication(
            paths,
            directory_fd,
            trusted_sequence_ids_by_split=trusted,
        )
        source_module._assert_directory_identity(paths.directory, directory_metadata)
        return result
    finally:
        os.close(directory_fd)


def canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def resign_publication(manifest: Path, audit_path: Path) -> None:
    manifest_bytes = manifest.read_bytes()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    audit_bytes = canonical_json_bytes(audit)
    audit_path.write_bytes(audit_bytes)
    marker_path = publication_marker_path(manifest, audit_path)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest"]["bytes"] = len(manifest_bytes)
    marker["manifest"]["sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    marker["audit"]["bytes"] = len(audit_bytes)
    marker["audit"]["sha256"] = hashlib.sha256(audit_bytes).hexdigest()
    marker_path.write_bytes(canonical_json_bytes(marker))


def write_sequence(
    dataset_root: Path,
    split: str,
    sequence: str,
    *,
    frames: int,
    image_ids_as_strings: bool = False,
    include_bad_person: bool = False,
    player_track_id: str = "athlete-7",
    player_xy: tuple[float, float] = (4.5, -12.25),
    extra_annotations: list[dict] | None = None,
) -> Path:
    sequence_dir = dataset_root / split / sequence
    sequence_dir.mkdir(parents=True)
    images = [
        {
            "image_id": str(index) if image_ids_as_strings else index,
            "file_name": f"{index + 1:06d}.jpg",
            "width": 1920,
            "height": 1080,
        }
        for index in range(frames)
    ]
    annotations = [
        {
            "supercategory": "object",
            "image_id": "0" if image_ids_as_strings else 0,
            "track_id": player_track_id,
            "attributes": {"role": "player", "team": "left", "jersey": "9"},
            "bbox_pitch": {
                "x_bottom_middle": player_xy[0],
                "y_bottom_middle": player_xy[1],
            },
        },
        {
            "supercategory": "object",
            "image_id": "1" if image_ids_as_strings else 1,
            "track_id": "ball-1",
            "attributes": {"role": "ball", "team": None, "jersey": None},
            "bbox_pitch": {"x_bottom_middle": 4.7, "y_bottom_middle": -12.0},
        },
    ]
    if include_bad_person:
        annotations.append(
            {
                "supercategory": "object",
                "image_id": "2" if image_ids_as_strings else 2,
                "track_id": "athlete-bad",
                "attributes": {"role": "referee", "team": None, "jersey": None},
                "bbox_pitch": None,
            }
        )
    annotations.extend(extra_annotations or [])
    payload = {
        "info": {"version": "1.3", "frame_rate": 25, "seq_length": frames},
        "images": images,
        "annotations": annotations,
    }
    label = sequence_dir / "Labels-GameState.json"
    label.write_text(json.dumps(payload), encoding="utf-8")
    return label


class SourceContractTests(unittest.TestCase):
    def test_string_image_ids_and_annotation_only_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            label = write_sequence(
                dataset_root,
                "train",
                "SNGS-170",
                frames=4,
                image_ids_as_strings=True,
            )
            windows, audit = parse_sequence(
                dataset_root,
                "train",
                label,
                expected_frames=4,
                window_frames=2,
                check_images=False,
            )

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["person_annotation_rows"], 1)
        self.assertEqual(windows[1]["person_annotation_rows"], 0)
        self.assertEqual(windows[0]["canonical_display_track_count"], 1)
        self.assertNotIn("clip_local_track_ids", windows[0])
        self.assertEqual(audit["excluded_non_person_object_rows"], 1)
        self.assertEqual(audit["frames_without_annotated_people"], 3)

    def test_missing_bbox_pitch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            label = write_sequence(
                dataset_root,
                "valid",
                "SNGS-021",
                frames=4,
                include_bad_person=True,
            )
            windows, audit = parse_sequence(
                dataset_root, "valid", label, expected_frames=4,
                window_frames=2, check_images=False,
            )
            self.assertEqual([w["start_frame_index"] for w in windows], [0])
            self.assertEqual(audit["excluded_windows"], {"unusable_person_geometry": 1})
            self.assertEqual(audit["person_annotation_rows"], 2)
            self.assertEqual(audit["frames_without_annotated_people"], 2)

    def test_frame_filename_is_a_canonical_sequence_member(self) -> None:
        unsafe_names = (
            "../../000001.jpg",
            "/tmp/000001.jpg",
            "other/000001.jpg",
            "img1/../000001.jpg",
            "./000001.jpg",
            "img1\\000001.jpg",
        )
        for unsafe_name in unsafe_names:
            with self.subTest(unsafe_name=unsafe_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                label = write_sequence(root, "train", "SNGS-001", frames=2)
                payload = json.loads(label.read_text(encoding="utf-8"))
                payload["images"][0]["file_name"] = unsafe_name
                label.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(
                    SourceError,
                    "unsafe or unexpected frame filename|unsafe frame filename",
                ):
                    parse_sequence(
                        root,
                        "train",
                        label,
                        expected_frames=2,
                        window_frames=2,
                        check_images=False,
                    )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = write_sequence(root, "train", "SNGS-001", frames=2)
            payload = json.loads(label.read_text(encoding="utf-8"))
            for image in payload["images"]:
                image["file_name"] = f"img1/{image['file_name']}"
            label.write_text(json.dumps(payload), encoding="utf-8")
            windows, _ = parse_sequence(
                root,
                "train",
                label,
                expected_frames=2,
                window_frames=2,
                check_images=False,
            )
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["first_frame"], "train/SNGS-001/img1/000001.jpg")

    def test_frame_symlink_cannot_escape_sequence_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = write_sequence(root, "train", "SNGS-001", frames=2)
            sequence = label.parent
            outside = root / "outside.jpg"
            outside.write_bytes(b"outside")
            (sequence / "000001.jpg").symlink_to(outside)
            (sequence / "000002.jpg").write_bytes(b"inside")
            with self.assertRaisesRegex(SourceError, "escapes its exact sequence directory"):
                parse_sequence(
                    root,
                    "train",
                    label,
                    expected_frames=2,
                    window_frames=2,
                    check_images=True,
                )

    def test_frame_symlink_cannot_escape_canonical_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "dataset"
            label = write_sequence(root, "train", "SNGS-001", frames=2)
            sequence = label.parent
            outside = base / "outside.jpg"
            outside.write_bytes(b"outside")
            (sequence / "000001.jpg").symlink_to(outside)
            (sequence / "000002.jpg").write_bytes(b"inside")
            with self.assertRaisesRegex(SourceError, "escapes its exact sequence directory"):
                parse_sequence(
                    root,
                    "train",
                    label,
                    expected_frames=2,
                    window_frames=2,
                    check_images=True,
                )

    def test_checked_frames_require_full_jpeg_decode_and_real_official_shape(self) -> None:
        fixtures = ("not-jpeg", "wrong-shape")
        for fixture in fixtures:
            with self.subTest(fixture=fixture), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                label = write_sequence(root, "train", "SNGS-001", frames=2)
                for index in (1, 2):
                    frame = label.parent / f"{index:06d}.jpg"
                    if fixture == "not-jpeg":
                        frame.write_bytes(b"not-a-jpeg")
                    else:
                        Image.new("RGB", (32, 24), "black").save(frame, format="JPEG")
                with self.assertRaisesRegex(
                    SourceError,
                    "cannot fully decode source JPEG|not the official 1920x1080 geometry",
                ):
                    parse_sequence(
                        root,
                        "train",
                        label,
                        expected_frames=2,
                        window_frames=2,
                        check_images=True,
                    )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = write_sequence(root, "train", "SNGS-001", frames=2)
            for index in (1, 2):
                Image.new("RGB", (1920, 1080), "black").save(
                    label.parent / f"{index:06d}.jpg",
                    format="JPEG",
                )
            windows, _audit = parse_sequence(
                root,
                "train",
                label,
                expected_frames=2,
                window_frames=2,
                check_images=True,
            )
            self.assertEqual(len(windows), 1)

    def test_label_parse_and_hash_share_one_immutable_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = write_sequence(root, "train", "SNGS-001", frames=2)
            replacement_payload = json.loads(label.read_text(encoding="utf-8"))
            replacement_payload["annotations"][0]["bbox_pitch"]["x_bottom_middle"] = 20.0
            real_read = source_module._read_fd_bytes

            def swap_after_read(descriptor: int) -> bytes:
                content = real_read(descriptor)
                replacement = label.with_suffix(".replacement")
                replacement.write_text(json.dumps(replacement_payload), encoding="utf-8")
                os.replace(replacement, label)
                return content

            with (
                patch("src.pipeline.source._read_fd_bytes", side_effect=swap_after_read),
                self.assertRaisesRegex(SourceError, "source member changed|label identity changed"),
            ):
                parse_sequence(
                    root,
                    "train",
                    label,
                    expected_frames=2,
                    window_frames=2,
                    check_images=False,
                )

    def test_scan_rejects_split_symlink_outside_canonical_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "dataset"
            root.mkdir()
            outside = base / "outside"
            write_sequence(outside, "train", "SNGS-001", frames=2)
            (root / "train").symlink_to(outside / "train", target_is_directory=True)
            (root / "valid").mkdir()
            (root / "test").mkdir()
            with self.assertRaisesRegex(
                SourceError,
                "split directory escapes canonical dataset root",
            ):
                scan_dataset(
                    root,
                    check_images=False,
                    enforce_official_counts=False,
                    expected_frames=2,
                    window_frames=2,
                )

    def test_scan_rejects_whole_sequence_symlink_outside_canonical_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "dataset"
            (root / "train").mkdir(parents=True)
            (root / "valid").mkdir()
            (root / "test").mkdir()
            outside = base / "outside"
            label = write_sequence(outside, "train", "SNGS-001", frames=2)
            (root / "train" / "SNGS-001").symlink_to(
                label.parent,
                target_is_directory=True,
            )
            with self.assertRaisesRegex(
                SourceError,
                "sequence directory escapes canonical dataset root",
            ):
                scan_dataset(
                    root,
                    check_images=False,
                    enforce_official_counts=False,
                    expected_frames=2,
                    window_frames=2,
                )

    def test_scan_rejects_label_symlink_outside_canonical_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "dataset"
            sequence = root / "train" / "SNGS-001"
            sequence.mkdir(parents=True)
            (root / "valid").mkdir()
            (root / "test").mkdir()
            outside = base / "outside"
            external_label = write_sequence(outside, "train", "SNGS-001", frames=2)
            (sequence / "Labels-GameState.json").symlink_to(external_label)
            with self.assertRaisesRegex(SourceError, "label must be an ordinary file"):
                scan_dataset(
                    root,
                    check_images=False,
                    enforce_official_counts=False,
                    expected_frames=2,
                    window_frames=2,
                )

    def test_dataset_order_is_split_sequence_then_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            for split in ("train", "valid", "test"):
                write_sequence(dataset_root, split, "SNGS-010", frames=300)
                write_sequence(dataset_root, split, "SNGS-002", frames=300)
            rows, audit = scan_dataset(
                dataset_root,
                check_images=False,
                enforce_official_counts=False,
                expected_frames=300,
                window_frames=150,
            )

        self.assertEqual(len(rows), 12)
        prefix = "Task_433_identity_aware_soccer_game_state_minimap_reconstruction_"
        self.assertEqual(rows[0]["sample_id"], prefix + "000000000")
        self.assertEqual(rows[3]["sample_id"], prefix + "000000003")
        self.assertEqual(rows[4]["sample_id"], prefix + "000000004")
        self.assertEqual(rows[-1]["sample_id"], prefix + "000000011")
        self.assertEqual(rows[0]["logical_source_id"], "train:SNGS-002:frames-000000-000149")
        self.assertEqual(audit["candidate_split_counts"], {"test": 4, "train": 4, "valid": 4})
        invalid = {**rows[0], "sample_id": "train-SNGS-002-f000000-000149"}
        with self.assertRaisesRegex(ValueError, "not canonical"):
            validate_candidate(invalid)
        stale_contract = {**rows[0], "render_contract_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_candidate(stale_contract)

    def test_old_label_version_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            label = write_sequence(dataset_root, "test", "SNGS-001", frames=4)
            payload = json.loads(label.read_text(encoding="utf-8"))
            payload["info"]["version"] = "1.2"
            label.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(SourceError):
                parse_sequence(
                    dataset_root,
                    "test",
                    label,
                    expected_frames=4,
                    window_frames=2,
                    check_images=False,
                )

    def test_prompt_follows_input_timing_and_fixed_view(self) -> None:
        self.assertIn("match the input's timing and player movement", PROMPT)
        self.assertIn("Keep this view fixed as the broadcast camera moves", PROMPT)
        self.assertNotIn("25 fps", PROMPT)
        self.assertNotIn("150 frames", PROMPT)
        self.assertIn(f"> {PROMPT}", (ROOT / "README.md").read_text(encoding="utf-8"))

    def test_raw_track_id_permutation_cannot_change_visible_target(self) -> None:
        original = {
            0: [
                {
                    "track_id": "upstream-7",
                    "role": "player",
                    "team": "left",
                    "jersey": "9",
                    "pixel_x": 800,
                    "pixel_y": 500,
                },
                {
                    "track_id": "upstream-42",
                    "role": "goalkeeper",
                    "team": "right",
                    "jersey": "1",
                    "pixel_x": 1100,
                    "pixel_y": 520,
                },
            ],
            1: [
                {
                    "track_id": "upstream-42",
                    "role": "goalkeeper",
                    "team": "right",
                    "jersey": "1",
                    "pixel_x": 1098,
                    "pixel_y": 520,
                },
                {
                    "track_id": "upstream-7",
                    "role": "player",
                    "team": "left",
                    "jersey": "9",
                    "pixel_x": 804,
                    "pixel_y": 501,
                },
            ],
        }
        renamed = {
            frame: [
                {**row, "track_id": {"upstream-7": "999", "upstream-42": "2"}[row["track_id"]]}
                for row in rows
            ]
            for frame, rows in original.items()
        }
        first = canonicalize_window(original, 0, 2)
        second = canonicalize_window(renamed, 0, 2)
        self.assertEqual(first.public_frames, second.public_frames)
        self.assertEqual(first.visible_state_sha256, second.visible_state_sha256)
        self.assertNotEqual(first.display_by_source_track, second.display_by_source_track)

    def test_complete_observable_birth_key_tie_is_explicitly_excluded(self) -> None:
        tied = {
            0: [
                {"track_id": value, "role": "player", "team": "left", "jersey": "9", "pixel_x": 800, "pixel_y": 500}
                for value in ("hidden-a", "hidden-b")
            ]
        }
        with self.assertRaises(AmbiguousDisplayIdentity):
            canonicalize_window(tied, 0, 1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = {
                "supercategory": "object",
                "image_id": 0,
                "track_id": "different-hidden-id",
                "attributes": {"role": "player", "team": "left", "jersey": "9"},
                "bbox_pitch": {"x_bottom_middle": 4.5, "y_bottom_middle": -12.25},
            }
            label = write_sequence(root, "train", "SNGS-001", frames=2, extra_annotations=[duplicate])
            windows, audit = parse_sequence(
                root, "train", label, expected_frames=2, window_frames=2, check_images=False
            )
        self.assertEqual(windows, [])
        self.assertEqual(audit["excluded_windows"], {"ambiguous_observable_display_identity": 1})

    def test_out_of_canvas_pitch_coordinate_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = write_sequence(
                root,
                "test",
                "SNGS-001",
                frames=2,
                player_xy=(1000.0, 0.0),
            )
            windows, audit = parse_sequence(
                root, "test", label, expected_frames=2, window_frames=2, check_images=False
            )
            self.assertEqual(windows, [])
            self.assertEqual(audit["excluded_windows"], {"unusable_person_geometry": 1})

    def test_projection_corners_rounding_and_marker_safe_boundaries_are_frozen(self) -> None:
        self.assertEqual(project_pitch_coordinate(-52.5, -34.0), (225, 64))
        self.assertEqual(project_pitch_coordinate(52.5, -34.0), (1695, 64))
        self.assertEqual(project_pitch_coordinate(-52.5, 34.0), (225, 1016))
        self.assertEqual(project_pitch_coordinate(52.5, 34.0), (1695, 1016))

        def x_from_projected(value: float) -> float:
            return (value - 225) / 14 - 52.5

        def y_from_projected(value: float) -> float:
            return (value - 64) / 14 - 34.0

        self.assertEqual(project_pitch_coordinate(x_from_projected(225.49), -34.0), (225, 64))
        self.assertEqual(project_pitch_coordinate(x_from_projected(225.50), -34.0), (226, 64))

        self.assertEqual(project_pitch_coordinate(x_from_projected(12.25), 0.0)[0], 12)
        self.assertEqual(project_pitch_coordinate(x_from_projected(1907.25), 0.0)[0], 1907)
        self.assertEqual(project_pitch_coordinate(0.0, y_from_projected(12.25))[1], 12)
        self.assertEqual(project_pitch_coordinate(0.0, y_from_projected(1067.25))[1], 1067)
        for x in (x_from_projected(11.25), x_from_projected(1908.25)):
            with self.assertRaises(RenderContractError):
                project_pitch_coordinate(x, 0.0)
        for y in (y_from_projected(11.25), y_from_projected(1068.25)):
            with self.assertRaises(RenderContractError):
                project_pitch_coordinate(0.0, y)

        projection = render_contract_payload()["projection"]
        self.assertEqual(projection["metric_origin_xy"], [-52.5, -34.0])
        self.assertEqual(projection["pixel_origin_xy"], [225, 64])
        self.assertFalse(projection["coordinate_clamping"])
        self.assertEqual(
            projection["marker_safe_canvas_centres"],
            {
                "predicate": "radius <= centre < canvas_extent - radius",
                "x_min_inclusive": 12,
                "x_max_inclusive": 1907,
                "y_min_inclusive": 12,
                "y_max_inclusive": 1067,
                "failure": "reject-source-row",
            },
        )

    def test_render_contract_and_reference_frame_are_golden(self) -> None:
        rows = [
            {"display_id": 1, "pixel_x": 800, "pixel_y": 500, "role": "player", "team": "left", "jersey": "9"},
            {"display_id": 2, "pixel_x": 1100, "pixel_y": 520, "role": "goalkeeper", "team": "right", "jersey": "1"},
            {"display_id": 3, "pixel_x": 960, "pixel_y": 540, "role": "referee", "team": None, "jersey": None},
            {"display_id": 4, "pixel_x": 900, "pixel_y": 700, "role": "other", "team": None, "jersey": None},
        ]
        visible = layout_frame(rows)
        self.assertEqual([row["role_shape"] for row in visible], ["circle", "circle", "circle", "circle"])
        self.assertTrue(all(row["jersey"] is None and row["jersey_box_xyxy"] is None for row in visible))
        self.assertEqual(
            render_contract_sha256(),
            "79c937f27d0a1b9d5e9a9d756f92f442105ba016f9af826dd152f1225b9779e8",
        )
        pixels = render_target_frame(rows).tobytes()
        self.assertEqual(
            hashlib.sha256(pixels).hexdigest(),
            "842ee88db516126e8617f65504d195bc8e5ee2db36223b3e8443507cbb108161",
        )

    def test_jersey_tag_collisions_no_longer_exclude_identity_windows(self) -> None:
        close = [
            {"display_id": 1, "pixel_x": 800, "pixel_y": 500, "role": "player", "team": "left", "jersey": "9"},
            {"display_id": 2, "pixel_x": 810, "pixel_y": 500, "role": "player", "team": "left", "jersey": "10"},
        ]
        laid_out = layout_frame(close)
        self.assertTrue(all(row["jersey_box_xyxy"] is None for row in laid_out))

        blocked = [
            {"display_id": 1, "pixel_x": 500, "pixel_y": 500, "role": "player", "team": "left", "jersey": "9"}
        ]
        blocker_centres = (
            (500, 478),
            (525, 500),
            (500, 522),
            (475, 500),
            (525, 478),
            (525, 522),
            (475, 522),
            (475, 478),
        )
        blocked.extend(
            {
                "display_id": display_id,
                "pixel_x": x,
                "pixel_y": y,
                "role": "other",
                "team": None,
                "jersey": None,
            }
            for display_id, (x, y) in enumerate(blocker_centres, start=2)
        )
        self.assertEqual(len(layout_frame(blocked)), len(blocked))

    def test_manifest_commit_marker_is_create_only_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker = publication_marker_path(manifest, audit_path)
            fixture = empty_scan_result()
            with patch("src.pipeline.source.scan_dataset", return_value=fixture):
                audit = build_manifest(root / "source", manifest, audit_path)
                resumed = build_manifest(root / "source", manifest, audit_path)
            self.assertEqual(resumed, audit)
            snapshot = verify_test_publication(manifest, audit_path)
            self.assertEqual(len(snapshot.candidates), 164)
            self.assertEqual(snapshot.marker["state"], "COMMITTED")
            self.assertEqual(snapshot.marker["schema_version"], "2.0")
            self.assertEqual(
                snapshot.marker["protocol"],
                "task433-create-only-dirfd-commit-marker-v2",
            )
            self.assertEqual(snapshot.marker_path, marker)
            self.assertEqual(snapshot.audit["manifest_rows"], 164)
            self.assertEqual(
                sorted(path.name for path in root.iterdir() if not path.name.startswith(".")),
                ["audit.json", "manifest.jsonl", "manifest.jsonl.commit.json"],
            )
            staging = sorted(root.glob(".*.tmp"))
            self.assertEqual(len(staging), 3)
            self.assertEqual(
                {path.stat().st_ino for path in staging},
                {manifest.stat().st_ino, audit_path.stat().st_ino, marker.stat().st_ino},
            )

    def test_publication_parent_swap_cannot_redirect_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publication = root / "publication"
            outside = root / "outside"
            publication.mkdir()
            outside.mkdir()
            manifest = publication / "manifest.jsonl"
            audit_path = publication / "audit.json"

            def swap_parent(*_args: object, **_kwargs: object) -> tuple[list[dict], dict]:
                publication.rename(root / "original-publication")
                publication.symlink_to(outside, target_is_directory=True)
                return empty_scan_result()

            with (
                patch("src.pipeline.source.scan_dataset", side_effect=swap_parent),
                self.assertRaisesRegex(SourceError, "directory identity changed"),
            ):
                build_manifest(root / "source", manifest, audit_path)
            self.assertEqual(list(outside.iterdir()), [])
            self.assertEqual(list((root / "original-publication").iterdir()), [])

    def test_publication_parent_replacement_before_binding_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publication = root / "publication"
            publication.mkdir()
            manifest = publication / "manifest.jsonl"
            audit_path = publication / "audit.json"
            real_open = source_module._open_stable_directory
            replaced = False

            def replace_before_open(
                path: Path,
                expected_identity: tuple[int, int, int] | None = None,
            ) -> tuple[int, os.stat_result]:
                nonlocal replaced
                if path == publication and expected_identity is not None and not replaced:
                    replaced = True
                    publication.rename(root / "original-publication")
                    publication.mkdir()
                return real_open(path, expected_identity)

            with (
                patch(
                    "src.pipeline.source._open_stable_directory",
                    side_effect=replace_before_open,
                ),
                patch(
                    "src.pipeline.source.scan_dataset",
                    side_effect=AssertionError("source scan must not start"),
                ),
                self.assertRaisesRegex(SourceError, "directory identity changed"),
            ):
                build_manifest(root / "source", manifest, audit_path)
            self.assertTrue(replaced)
            self.assertEqual(list(publication.iterdir()), [])
            self.assertEqual(list((root / "original-publication").iterdir()), [])

    def test_consumer_detects_parent_swap_while_using_bound_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publication = root / "publication"
            outside = root / "outside"
            publication.mkdir()
            outside.mkdir()
            manifest = publication / "manifest.jsonl"
            audit_path = publication / "audit.json"
            with patch(
                "src.pipeline.source.scan_dataset",
                return_value=empty_scan_result(),
            ):
                build_manifest(root / "source", manifest, audit_path)
            real_parse = source_module._parse_manifest_snapshot

            def swap_before_semantic_parse(content: bytes) -> list[dict]:
                publication.rename(root / "original-publication")
                publication.symlink_to(outside, target_is_directory=True)
                return real_parse(content)

            with (
                patch(
                    "src.pipeline.source._parse_manifest_snapshot",
                    side_effect=swap_before_semantic_parse,
                ),
                self.assertRaisesRegex(SourceError, "directory identity changed"),
            ):
                verify_test_publication(manifest, audit_path)
            self.assertEqual(list(outside.iterdir()), [])

    def test_consumer_rejects_resigned_raw_id_and_semantic_forgery(self) -> None:
        mutations = {
            "raw-id": lambda row: row.__setitem__("track_id", "RAW-ID-LEAK"),
            "negative-start": lambda row: row.__setitem__("start_frame_index", -10),
            "bool-window": lambda row: row.__setitem__("window_index", True),
            "sequence-mismatch": lambda row: row.__setitem__("sequence", "SNGS-999"),
            "escaping-path": lambda row: row.__setitem__("label_path", "../../secret.json"),
            "forged-logical-id": lambda row: row.__setitem__("logical_source_id", "forged"),
            "past-source-tail": lambda row: row.update(
                {
                    "window_index": 5,
                    "start_frame_index": 750,
                    "end_frame_index_exclusive": 900,
                    "logical_source_id": (
                        f"{row['split']}:{row['sequence']}:frames-000750-000899"
                    ),
                    "first_frame": f"{row['split']}/{row['sequence']}/000751.jpg",
                    "last_frame": f"{row['split']}/{row['sequence']}/000900.jpg",
                }
            ),
        }
        for label_name, mutate in mutations.items():
            with self.subTest(mutation=label_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                rows, aggregate = empty_scan_result()
                manifest = root / "manifest.jsonl"
                audit_path = root / "audit.json"
                with patch(
                    "src.pipeline.source.scan_dataset",
                    return_value=(rows, aggregate),
                ):
                    build_manifest(root / "source", manifest, audit_path)
                lines = manifest.read_text(encoding="utf-8").splitlines()
                forged = json.loads(lines[0])
                mutate(forged)
                lines[0] = json.dumps(forged, sort_keys=True, separators=(",", ":"))
                manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
                resign_publication(manifest, audit_path)
                with self.assertRaises((SourceError, ValueError)):
                    verify_test_publication(manifest, audit_path)

    def test_consumer_rejects_coherent_fake_or_excess_sequence_census(self) -> None:
        for attack in ("coherent-fake", "58-train-sequences"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                rows, audit = empty_scan_result()
                row_index = 56 if attack == "coherent-fake" else 57
                forged = rows[row_index]
                original_split = forged["split"]
                forged_split = "train"
                forged_sequence = "SNGS-999"
                forged.update(
                    {
                        "split": forged_split,
                        "sequence": forged_sequence,
                        "sequence_number": 999,
                        "logical_source_id": (
                            f"{forged_split}:{forged_sequence}:frames-000000-000149"
                        ),
                        "first_frame": f"{forged_split}/{forged_sequence}/000001.jpg",
                        "last_frame": f"{forged_split}/{forged_sequence}/000150.jpg",
                        "label_path": (
                            f"{forged_split}/{forged_sequence}/Labels-GameState.json"
                        ),
                    }
                )
                if original_split != forged_split:
                    audit["candidate_split_counts"][original_split] -= 1
                    audit["candidate_split_counts"][forged_split] += 1
                manifest = root / "manifest.jsonl"
                audit_path = root / "audit.json"
                manifest.write_text(
                    "".join(
                        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                        for row in rows
                    ),
                    encoding="utf-8",
                )
                audit.update(
                    {
                        "manifest_rows": len(rows),
                        "manifest_sha256": hashlib.sha256(
                            manifest.read_bytes()
                        ).hexdigest(),
                        "write_policy": (
                            "create-only-atomic-commit-marker-"
                            "untrusted-staging-residue"
                        ),
                        "publication": {
                            "protocol": "task433-create-only-dirfd-commit-marker-v2",
                            "manifest_file": "manifest.jsonl",
                            "audit_file": "audit.json",
                            "commit_marker_file": "manifest.jsonl.commit.json",
                            "state_rule": (
                                "published only when the commit marker and both "
                                "hash-bound payloads exist and verify"
                            ),
                        },
                    }
                )
                audit_path.write_bytes(canonical_json_bytes(audit))
                marker = {
                    "schema_version": "2.0",
                    "protocol": "task433-create-only-dirfd-commit-marker-v2",
                    "state": "COMMITTED",
                    "manifest": {
                        "file": "manifest.jsonl",
                        "bytes": len(manifest.read_bytes()),
                        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    },
                    "audit": {
                        "file": "audit.json",
                        "bytes": len(audit_path.read_bytes()),
                        "sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                    },
                }
                publication_marker_path(manifest, audit_path).write_bytes(
                    canonical_json_bytes(marker)
                )
                with self.assertRaisesRegex(
                    SourceError,
                    "exactly cover|reviewed authority",
                ):
                    verify_test_publication(manifest, audit_path)

    def test_production_consumer_accepts_frozen_authority_before_marker_check(self) -> None:
        # Exercise the real committed authority, including its immutable mapping.
        # A missing marker must fail at publication verification, not at a
        # dict-versus-MappingProxyType mismatch before the marker is examined.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(SourceError, "without a commit marker"):
                verify_manifest_publication(root / "manifest.jsonl", root / "audit.json")

    def test_production_consumer_blocks_without_reviewed_sequence_authority(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocked_path = root / "blocked-source.json"
            blocked = json.loads((ROOT / "source_manifests/source_identity_contract.json").read_text())
            blocked["source_status"] = "BLOCKED"
            for key in blocked:
                if key.startswith("trusted_"):
                    blocked[key] = None
            blocked_path.write_text(json.dumps(blocked))
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            with patch(
                "src.pipeline.source.scan_dataset",
                return_value=empty_scan_result(),
            ):
                build_manifest(root / "source", manifest, audit_path)
            with patch("src.pipeline.source.SOURCE_IDENTITY_CONTRACT_PATH", blocked_path), self.assertRaisesRegex(SourceError, "BLOCKED_SOURCE_PREFLIGHT"):
                verify_manifest_publication(manifest, audit_path)

    def test_committed_sequence_authority_requires_exact_reviewed_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            contract_path = Path(directory) / "source-identity-contract.json"
            sequence_ids = fixture_sequence_ids()
            normalized = {
                split: tuple(values)
                for split, values in sequence_ids.items()
            }
            archives = [
                {
                    "split": split,
                    "file": f"{split}.zip",
                    "bytes": index + 1,
                    "sha256": hashlib.sha256(split.encode("utf-8")).hexdigest(),
                }
                for index, split in enumerate(SPLITS)
            ]
            member_inventory = {
                "schema_version": source_module.SEALED_MEMBER_INVENTORY_SCHEMA,
                "sha256": "d" * 64,
                "member_count": source_module.EXPECTED_MEMBER_COUNT,
                "jpeg_count": source_module.EXPECTED_JPEG_COUNT,
                "label_count": source_module.EXPECTED_LABEL_COUNT,
            }
            normalized_archives = source_module._validated_archive_identities(archives)
            contract = {
                "basis": "test-only reviewed authority fixture",
                "schema_version": "task433-source-identity-contract/2",
                "source_status": "PASS",
                "trusted_archive_identities": archives,
                "trusted_member_inventory": member_inventory,
                "trusted_sequence_identity_sha256": (
                    source_module._sequence_authority_sha256(normalized)
                ),
                "trusted_sequence_ids_by_split": sequence_ids,
                "trusted_source_identity_sha256": (
                    source_module._trusted_source_identity_sha256(
                        sequence_ids_by_split=normalized,
                        archive_identities=normalized_archives,
                        member_inventory=member_inventory,
                    )
                ),
            }
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            with patch.object(
                source_module,
                "SOURCE_IDENTITY_CONTRACT_PATH",
                contract_path,
            ):
                self.assertEqual(
                    source_module._committed_sequence_authority(),
                    normalized,
                )
                contract["trusted_sequence_identity_sha256"] = "0" * 64
                contract_path.write_text(json.dumps(contract), encoding="utf-8")
                with self.assertRaisesRegex(SourceError, "digest is invalid"):
                    source_module._committed_sequence_authority()
                contract["trusted_sequence_identity_sha256"] = (
                    source_module._sequence_authority_sha256(normalized)
                )
                contract["trusted_source_identity_sha256"] = "0" * 64
                contract_path.write_text(json.dumps(contract), encoding="utf-8")
                with self.assertRaisesRegex(SourceError, "combined trusted source"):
                    source_module._committed_sequence_authority()

    def test_archive_capture_binds_bytes_members_and_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "train.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("release/SNGS-001/Labels-GameState.json", b"{}")
                archive.writestr("release/SNGS-001/000001.jpg", b"jpeg-bytes")
            identity, leaves = source_module._capture_one_archive("train", archive_path)
            self.assertEqual(identity["bytes"], archive_path.stat().st_size)
            self.assertEqual(
                identity["sha256"],
                hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                [leaf["path"] for _order, leaf in leaves],
                [
                    "train/SNGS-001/Labels-GameState.json",
                    "train/SNGS-001/000001.jpg",
                ],
            )

            unsafe = root / "unsafe.zip"
            with zipfile.ZipFile(unsafe, "w") as archive:
                archive.writestr("../SNGS-001/000001.jpg", b"bad")
            with self.assertRaisesRegex(SourceError, "unsafe"):
                source_module._capture_one_archive("train", unsafe)

    def test_candidate_member_digests_are_recomputed_from_sealed_leaves(self) -> None:
        candidate = empty_scan_result()[0][0]
        prefix = f"{candidate['split']}/{candidate['sequence']}/"
        label_digest = hashlib.sha256(b"label").hexdigest()
        members = [
            {
                "path": prefix + "Labels-GameState.json",
                "kind": "label",
                "bytes": 5,
                "sha256": label_digest,
            }
        ]
        members.extend(
            {
                "path": prefix + f"{frame_number:06d}.jpg",
                "kind": "jpeg",
                "bytes": frame_number,
                "sha256": hashlib.sha256(
                    f"frame:{frame_number}".encode("utf-8")
                ).hexdigest(),
            }
            for frame_number in range(1, EXPECTED_FRAMES_PER_SEQUENCE + 1)
        )
        candidate["label_sha256"] = label_digest
        candidate["frame_member_inventory_sha256"] = (
            source_module._window_member_inventory_sha256(
                [
                    {"path": member["path"], "sha256": member["sha256"]}
                    for member in members[1 : WINDOW_FRAMES + 1]
                ]
            )
        )
        sealed = {(candidate["split"], candidate["sequence"]): members}
        source_module._validate_candidate_member_bindings([candidate], sealed)
        candidate["label_sha256"] = "f" * 64
        with self.assertRaisesRegex(SourceError, "label digest"):
            source_module._validate_candidate_member_bindings([candidate], sealed)
        candidate["label_sha256"] = label_digest
        candidate["frame_member_inventory_sha256"] = "e" * 64
        with self.assertRaisesRegex(SourceError, "150 sealed JPEG"):
            source_module._validate_candidate_member_bindings([candidate], sealed)

    def test_create_only_rejects_broken_symlink_without_following_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit = root / "audit.json"
            redirected = root / "redirected.jsonl"
            manifest.symlink_to(redirected)
            with patch(
                "src.pipeline.source.scan_dataset",
                side_effect=AssertionError("broken destination must fail before source scan"),
            ):
                with self.assertRaises(FileExistsError):
                    build_manifest(root / "source", manifest, audit)
            self.assertTrue(manifest.is_symlink())
            self.assertFalse(redirected.exists())
            self.assertFalse(audit.exists())
            self.assertFalse(publication_marker_path(manifest, audit).exists())

    def test_conflicting_orphan_is_never_overwritten_or_completed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker = publication_marker_path(manifest, audit_path)
            manifest.write_text("foreign replacement\n", encoding="utf-8")
            with patch(
                "src.pipeline.source.scan_dataset", return_value=empty_scan_result()
            ):
                with self.assertRaises(FileExistsError):
                    build_manifest(root / "source", manifest, audit_path)
            self.assertEqual(manifest.read_text(encoding="utf-8"), "foreign replacement\n")
            self.assertFalse(audit_path.exists())
            self.assertFalse(marker.exists())
            self.assertEqual([path.name for path in root.iterdir()], ["manifest.jsonl"])

    def test_current_staging_foreign_substitution_is_never_unlinked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker = publication_marker_path(manifest, audit_path)
            foreign = root / "foreign.bin"
            foreign_payload = b"foreign staging inode must survive\n"
            foreign.write_bytes(foreign_payload)
            substituted: Path | None = None

            def substitute_then_interrupt(
                source: str,
                _destination: str,
                **_kwargs: object,
            ) -> None:
                nonlocal substituted
                substituted = root / source
                os.replace(foreign, substituted)
                raise KeyboardInterrupt("injected after foreign staging substitution")

            with (
                patch(
                    "src.pipeline.source.scan_dataset",
                    return_value=empty_scan_result(),
                ),
                patch(
                    "src.pipeline.source.os.link",
                    side_effect=substitute_then_interrupt,
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                build_manifest(root / "source", manifest, audit_path)

            self.assertIsNotNone(substituted)
            self.assertEqual(substituted.read_bytes(), foreign_payload)
            self.assertFalse(manifest.exists())
            self.assertFalse(audit_path.exists())
            self.assertFalse(marker.exists())

    def test_linked_foreign_staging_is_rejected_before_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker = publication_marker_path(manifest, audit_path)
            foreign = root / "foreign.bin"
            foreign_payload = b"foreign linked staging must remain untrusted\n"
            foreign.write_bytes(foreign_payload)
            real_link = os.link
            substituted: Path | None = None

            def substitute_then_link(
                source: str,
                destination: str,
                **kwargs: object,
            ) -> None:
                nonlocal substituted
                substituted = root / source
                os.replace(foreign, substituted)
                real_link(source, destination, **kwargs)

            with (
                patch(
                    "src.pipeline.source.scan_dataset",
                    return_value=empty_scan_result(),
                ),
                patch(
                    "src.pipeline.source.os.link",
                    side_effect=substitute_then_link,
                ),
                self.assertRaisesRegex(FileExistsError, "conflicting create-only"),
            ):
                build_manifest(root / "source", manifest, audit_path)

            self.assertIsNotNone(substituted)
            self.assertEqual(substituted.read_bytes(), foreign_payload)
            self.assertEqual(manifest.read_bytes(), foreign_payload)
            self.assertFalse(audit_path.exists())
            self.assertFalse(marker.exists())

    def test_dead_looking_staging_never_enters_pathname_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker = publication_marker_path(manifest, audit_path)
            rows, _audit = empty_scan_result()
            manifest_bytes = "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in rows
            ).encode("utf-8")
            digest = hashlib.sha256(manifest_bytes).hexdigest()
            dead_stage = root / f".manifest.jsonl.{digest}.999999.deadbeef.tmp"
            dead_stage.write_bytes(manifest_bytes)
            foreign = root / "foreign.bin"
            foreign_payload = b"foreign replacement must never be deleted\n"
            foreign.write_bytes(foreign_payload)
            unlink_attempted = False
            real_unlink = os.unlink

            def substitute_before_unlink(
                path: str,
                *,
                dir_fd: int | None = None,
            ) -> None:
                nonlocal unlink_attempted
                if path == dead_stage.name:
                    unlink_attempted = True
                    os.replace(foreign, dead_stage)
                real_unlink(path, dir_fd=dir_fd)

            with (
                patch(
                    "src.pipeline.source.scan_dataset",
                    return_value=empty_scan_result(),
                ),
                patch(
                    "src.pipeline.source.os.unlink",
                    side_effect=substitute_before_unlink,
                ),
                patch(
                    "src.pipeline.source.os.link",
                    side_effect=KeyboardInterrupt("stop before formal publication"),
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                build_manifest(root / "source", manifest, audit_path)

            self.assertFalse(unlink_attempted)
            self.assertEqual(dead_stage.read_bytes(), manifest_bytes)
            self.assertEqual(foreign.read_bytes(), foreign_payload)
            self.assertFalse(marker.exists())

    def test_keyboard_interrupt_half_publish_recovers_on_identical_retry(self) -> None:
        for interrupted_link in (2, 3):
            with self.subTest(interrupted_link=interrupted_link):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    manifest = root / "manifest.jsonl"
                    audit_path = root / "audit.json"
                    marker = publication_marker_path(manifest, audit_path)
                    real_link = os.link
                    link_calls = 0

                    def interrupt_link(
                        source: Path,
                        destination: Path,
                        **kwargs: object,
                    ) -> None:
                        nonlocal link_calls
                        link_calls += 1
                        if link_calls == interrupted_link:
                            raise KeyboardInterrupt("injected publication interruption")
                        real_link(source, destination, **kwargs)

                    with (
                        patch(
                            "src.pipeline.source.scan_dataset",
                            return_value=empty_scan_result(),
                        ),
                        patch(
                            "src.pipeline.source.os.link",
                            side_effect=interrupt_link,
                        ),
                        self.assertRaises(KeyboardInterrupt),
                    ):
                        build_manifest(root / "source", manifest, audit_path)

                    self.assertTrue(manifest.is_file())
                    self.assertEqual(audit_path.exists(), interrupted_link == 3)
                    self.assertFalse(marker.exists())
                    with self.assertRaisesRegex(SourceError, "without a commit marker"):
                        verify_test_publication(manifest, audit_path)

                    with patch(
                        "src.pipeline.source.scan_dataset",
                        return_value=empty_scan_result(),
                    ):
                        build_manifest(root / "source", manifest, audit_path)
                    verify_test_publication(manifest, audit_path)
                    staging_after_recovery = sorted(root.glob(".*.tmp"))
                    self.assertGreaterEqual(len(staging_after_recovery), 3)
                    with patch(
                        "src.pipeline.source.scan_dataset",
                        return_value=empty_scan_result(),
                    ):
                        build_manifest(root / "source", manifest, audit_path)
                    self.assertEqual(
                        sorted(root.glob(".*.tmp")),
                        staging_after_recovery,
                    )

    @unittest.skipUnless(hasattr(os, "fork"), "SIGKILL recovery test requires fork")
    def test_sigkill_marker_boundary_and_retry_keeps_untrusted_residue(self) -> None:
        for killed_after_link in (1, 3):
            with self.subTest(killed_after_link=killed_after_link):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    manifest = root / "manifest.jsonl"
                    audit_path = root / "audit.json"
                    marker = publication_marker_path(manifest, audit_path)
                    child = os.fork()
                    if child == 0:
                        real_link = os.link
                        link_calls = 0

                        def kill_after_selected_link(
                            source: Path,
                            destination: Path,
                            **kwargs: object,
                        ) -> None:
                            nonlocal link_calls
                            real_link(source, destination, **kwargs)
                            link_calls += 1
                            if link_calls == killed_after_link:
                                os.kill(os.getpid(), signal.SIGKILL)

                        with (
                            patch(
                                "src.pipeline.source.scan_dataset",
                                return_value=empty_scan_result(),
                            ),
                            patch(
                                "src.pipeline.source.os.link",
                                side_effect=kill_after_selected_link,
                            ),
                        ):
                            build_manifest(root / "source", manifest, audit_path)
                        os._exit(99)

                    _waited, status = os.waitpid(child, 0)
                    self.assertTrue(os.WIFSIGNALED(status))
                    self.assertEqual(os.WTERMSIG(status), signal.SIGKILL)
                    self.assertTrue(manifest.is_file())
                    self.assertNotEqual(list(root.glob(".*.tmp")), [])
                    if killed_after_link == 1:
                        self.assertFalse(audit_path.exists())
                        self.assertFalse(marker.exists())
                        with self.assertRaisesRegex(
                            SourceError, "without a commit marker"
                        ):
                            verify_test_publication(manifest, audit_path)
                    else:
                        self.assertTrue(audit_path.is_file())
                        self.assertTrue(marker.is_file())
                        verify_test_publication(manifest, audit_path)

                    with patch(
                        "src.pipeline.source.scan_dataset",
                        return_value=empty_scan_result(),
                    ):
                        build_manifest(root / "source", manifest, audit_path)
                    verify_test_publication(manifest, audit_path)
                    staging_after_recovery = sorted(root.glob(".*.tmp"))
                    self.assertGreaterEqual(len(staging_after_recovery), 3)
                    with patch(
                        "src.pipeline.source.scan_dataset",
                        return_value=empty_scan_result(),
                    ):
                        build_manifest(root / "source", manifest, audit_path)
                    self.assertEqual(
                        sorted(root.glob(".*.tmp")),
                        staging_after_recovery,
                    )

    def test_identical_concurrent_publishers_converge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            barrier = Barrier(4)

            def synchronized_scan(*_args: object, **_kwargs: object) -> tuple[list[dict], dict]:
                barrier.wait(timeout=5)
                return empty_scan_result()

            with (
                patch(
                    "src.pipeline.source.scan_dataset",
                    side_effect=synchronized_scan,
                ),
            ):
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(
                        executor.map(
                            lambda _: build_manifest(
                                root / "source", manifest, audit_path
                            ),
                            range(4),
                        )
                    )
            self.assertTrue(all(result == results[0] for result in results))
            verify_test_publication(manifest, audit_path)
            self.assertEqual(len(list(root.glob(".*.tmp"))), 3)

    def test_consumer_rejects_payloads_without_marker_and_marker_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker = publication_marker_path(manifest, audit_path)
            with patch(
                "src.pipeline.source.scan_dataset", return_value=empty_scan_result()
            ):
                build_manifest(root / "source", manifest, audit_path)
            marker_bytes = marker.read_bytes()
            marker.unlink()
            with self.assertRaisesRegex(SourceError, "without a commit marker"):
                verify_test_publication(manifest, audit_path)
            marker.write_bytes(marker_bytes)
            audit_path.write_bytes(audit_path.read_bytes() + b" ")
            with self.assertRaisesRegex(SourceError, "binding is not exact"):
                verify_test_publication(manifest, audit_path)

    def test_consumer_rejects_resigned_nonfrozen_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            marker_path = publication_marker_path(manifest, audit_path)
            with patch(
                "src.pipeline.source.scan_dataset", return_value=empty_scan_result()
            ):
                build_manifest(root / "source", manifest, audit_path)

            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["frames_per_sequence"] = 749
            audit_bytes = (
                json.dumps(audit, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            audit_path.write_bytes(audit_bytes)
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            marker["audit"]["bytes"] = len(audit_bytes)
            marker["audit"]["sha256"] = hashlib.sha256(audit_bytes).hexdigest()
            marker_path.write_text(
                json.dumps(marker, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SourceError, "non-frozen temporal census"):
                verify_test_publication(manifest, audit_path)

    def test_publication_requires_one_existing_canonical_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            with self.assertRaisesRegex(SourceError, "share one canonical directory"):
                publication_marker_path(
                    first / "manifest.jsonl", second / "audit.json"
                )
            with self.assertRaisesRegex(SourceError, "not traversable"):
                publication_marker_path(
                    root / "missing" / "manifest.jsonl",
                    root / "missing" / "audit.json",
                )

    def test_build_manifest_binds_audit_and_resumes_exact_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            with patch(
                "src.pipeline.source.scan_dataset",
                return_value=empty_scan_result(),
            ):
                result = build_manifest(root / "source", manifest, audit_path)
            self.assertEqual(result["manifest_rows"], 164)
            self.assertEqual(
                result["manifest_sha256"],
                hashlib.sha256(manifest.read_bytes()).hexdigest(),
            )
            self.assertEqual(json.loads(audit_path.read_text(encoding="utf-8")), result)
            self.assertEqual(
                result["publication"]["commit_marker_file"],
                "manifest.jsonl.commit.json",
            )
            with patch(
                "src.pipeline.source.scan_dataset",
                return_value=empty_scan_result(),
            ):
                self.assertEqual(
                    build_manifest(root / "source", manifest, audit_path), result
                )


if __name__ == "__main__":
    unittest.main()
