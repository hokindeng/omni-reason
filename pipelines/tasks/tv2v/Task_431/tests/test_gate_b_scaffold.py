from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import src.pipeline.generation as generation_module
from src.pipeline import config
from src.pipeline.generation import (
    FrameGaze,
    FORMAL_CRITICAL_FILES,
    GazeObservation,
    GenerationError,
    VideoProbe,
    _atomic_rename_noreplace,
    aggregate_gaze_window,
    build_metadata,
    decode_rgb_video,
    decode_source_video_window,
    encode_h264_video,
    parse_begaze_text,
    probe_video,
    resolve_formal_generation_context,
    render_gaze_target,
    validate_decoded_frames,
    validate_generation_candidate,
    validate_sample_directory,
    write_sample,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _candidate(*, ordinal: int = 0, valid: int = 65) -> dict[str, object]:
    start = ordinal * config.WINDOW_FRAMES
    end = start + config.WINDOW_FRAMES
    return {
        "ordinal": ordinal,
        "sample_id": f"{config.TASK_SLUG}_{ordinal:09d}",
        "source_id": f"Session-A:{start}:{end}",
        "session_id": "Session-A",
        "window_start_frame": start,
        "window_end_frame_exclusive": end,
        "valid_gaze_frames": valid,
        "begaze_format": "BeGaze-3.1",
        "source_provenance": {
            "source_identity_sha256": "1" * 64,
            "gaze_archive_sha256": "2" * 64,
            "video_links_content_sha256": "3" * 64,
            "video_links_uri_inventory_sha256": "4" * 64,
            "video_inventory_document_sha256": "5" * 64,
            "video_inventory_rows_sha256": "6" * 64,
            "source_video_sha256": "7" * 64,
            "source_url_sha256": "8" * 64,
        },
    }


def _labels(*, valid: int = 65) -> tuple[FrameGaze, ...]:
    values = []
    for index in range(config.WINDOW_FRAMES):
        if index < valid:
            values.append(
                FrameGaze(
                    relative_frame_index=index,
                    source_frame_index=index,
                    x=80 + index * 3,
                    y=120 + index,
                    state=("fixation" if index % 2 == 0 else "saccade"),
                )
            )
        else:
            values.append(FrameGaze(index, index, None, None, None))
    return tuple(values)


def _input_frames() -> np.ndarray:
    frames = np.zeros(
        (
            config.WINDOW_FRAMES,
            config.SOURCE_VIDEO_HEIGHT,
            config.SOURCE_VIDEO_WIDTH,
            3,
        ),
        dtype=np.uint8,
    )
    x_gradient = np.arange(config.SOURCE_VIDEO_WIDTH, dtype=np.uint16)
    for index, frame in enumerate(frames):
        frame[..., 0] = ((x_gradient + index) % 256).astype(np.uint8)[None, :]
        frame[..., 1] = (index * 3) % 256
        frame[..., 2] = 64
    return frames


class GazeAggregationAndRenderTests(unittest.TestCase):
    def test_compressed_long_saccade_trails_preserve_black_background(self) -> None:
        labels = tuple(FrameGaze(i, i, 20+(i*137)%599, 20+(i*83)%439,
                                "saccade") for i in range(81))
        expected = render_gaze_target(labels)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"long-saccades.mp4"
            encode_h264_video(expected, path)
            metrics = validate_decoded_frames(decode_rgb_video(path), expected,
                                               role="target", labels=labels)
            self.assertLessEqual(metrics["maximum_background_error"],
                                 config.MAX_TARGET_BACKGROUND_ERROR)

    def test_wrong_raw_template_cannot_self_authorize_a_shifted_answer(self) -> None:
        labels = _labels()
        correct = render_gaze_target(labels)
        wrong = np.zeros_like(correct)
        wrong[:, :, 1:, :] = correct[:, :, :-1, :]
        with self.assertRaisesRegex(GenerationError, "raw target current point"):
            validate_decoded_frames(wrong, wrong, role="target", labels=labels)

    def test_compressed_near_stationary_and_border_gaze_keeps_true_center(self) -> None:
        labels=tuple(FrameGaze(i,i,200+i%3,200+i%5,"fixation") for i in range(81))
        expected=render_gaze_target(labels)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"jitter.mp4"
            encode_h264_video(expected,path)
            decoded=decode_rgb_video(path)
            validate_decoded_frames(decoded,expected,role="target",labels=labels)
        border=tuple(FrameGaze(i,i,i%3,200+i%5,"saccade") for i in range(81))
        expected=render_gaze_target(border)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"border.mp4"
            encode_h264_video(expected,path)
            validate_decoded_frames(decode_rgb_video(path),expected,role="target",labels=border)

    def test_zero_tracking_loss_does_not_bias_coordinates_or_state(self) -> None:
        labels = aggregate_gaze_window([
            GazeObservation(0, 200, 400, "Fixation"),
            GazeObservation(0, 0, 0, "-"),
            GazeObservation(1, 0, 0, "Blink"),
            GazeObservation(2, 0, 0, "-"),
            GazeObservation(3, 0, 0, "Fixation"),
            GazeObservation(4, 0, 80, "-"),
        ], window_start_frame=0, num_frames=5)
        self.assertEqual((labels[0].x, labels[0].y, labels[0].state), (100, 200, "fixation"))
        self.assertFalse(labels[1].valid)
        self.assertFalse(labels[2].valid)
        self.assertEqual((labels[3].x, labels[3].y, labels[3].state), (0, 0, "fixation"))
        self.assertEqual((labels[4].x, labels[4].y, labels[4].state), (0, 40, "unknown"))

    def test_begaze_bytes_feed_the_same_aggregation_contract(self) -> None:
        content = (
            "## [BeGaze]\nTime\tColumns\n"
            "0 SMP 1 100 200 8 Fixation\n"
            "0 SMP 1 300 400 8 Saccade\n"
            "0 SMP 1 -1 400 9 Blink\n"
        ).encode("utf-8")
        observations = parse_begaze_text(content, expected_format="BeGaze-3.1")
        labels = aggregate_gaze_window(
            observations,
            window_start_frame=8,
            num_frames=2,
        )
        self.assertEqual((labels[0].x, labels[0].y, labels[0].state), (100, 150, "saccade"))
        self.assertFalse(labels[1].valid)
        with self.assertRaisesRegex(GenerationError, "format mismatch"):
            parse_begaze_text(content, expected_format="BeGaze-3.4")

    def test_average_then_floor_scale_and_last_valid_state(self) -> None:
        labels = aggregate_gaze_window(
            [
                GazeObservation(100, 100.0, 200.0, "Fixation"),
                GazeObservation(100, 300.0, 400.0, "Saccade"),
                GazeObservation(100, -1.0, 900.0, "Blink"),
                GazeObservation(101, 1279.9, 959.9, "Blink"),
                GazeObservation(500, 10.0, 10.0, "Fixation"),
            ],
            window_start_frame=100,
            num_frames=3,
        )
        self.assertEqual((labels[0].x, labels[0].y, labels[0].state), (100, 150, "saccade"))
        self.assertEqual((labels[1].x, labels[1].y, labels[1].state), (639, 479, "unknown"))
        self.assertFalse(labels[2].valid)

    def test_renderer_colors_history_and_does_not_bridge_invalid_gap(self) -> None:
        labels = (
            FrameGaze(0, 10, 20, 30, "fixation"),
            FrameGaze(1, 11, 40, 30, "saccade"),
            FrameGaze(2, 12, None, None, None),
            FrameGaze(3, 13, 100, 30, "unknown"),
        )
        frames = render_gaze_target(labels)
        self.assertEqual(frames.shape, (4, 480, 640, 3))
        self.assertEqual(frames.dtype, np.uint8)
        self.assertEqual(tuple(frames[0, 30, 20]), config.GAZE_COLOR_RGB)
        self.assertEqual(tuple(frames[1, 30, 40]), config.GAZE_COLOR_RGB)
        self.assertGreater(int(np.max(frames[2, 30, 40])), 0)
        self.assertEqual(tuple(frames[3, 30, 100]), config.GAZE_COLOR_RGB)
        self.assertEqual(tuple(frames[3, 30, 70]), (0, 0, 0))

    def test_history_is_bounded_to_twelve_frames(self) -> None:
        labels = tuple(
            FrameGaze(index, index, 10 + index * 20, 200, "fixation")
            for index in range(14)
        )
        frame = render_gaze_target(labels)[13]
        self.assertEqual(tuple(frame[200, 10]), (0, 0, 0))
        self.assertGreater(int(np.max(frame[200, 30])), 0)

    def test_decoded_validator_rejects_wrong_answer(self) -> None:
        expected = np.zeros((81, 480, 640, 3), dtype=np.uint8)
        wrong = np.full_like(expected, 255)
        with self.assertRaisesRegex(GenerationError, "frame MAE tolerance"):
            validate_decoded_frames(wrong, expected, role="target", labels=_labels())

    def test_decoded_validator_rejects_erased_target_frames(self) -> None:
        expected = render_gaze_target(_labels())
        for start, end in ((10, 11), (10, 15)):
            wrong = expected.copy()
            wrong[start:end] = 0
            with self.subTest(span=(start, end)), self.assertRaisesRegex(
                GenerationError,
                "marker/trail frame|current marker/trajectory",
            ):
                validate_decoded_frames(wrong, expected, role="target", labels=_labels())

    def test_decoded_validator_rejects_erased_trajectory(self) -> None:
        expected = render_gaze_target(_labels())
        current = np.all(expected == config.GAZE_COLOR_RGB, axis=3)
        wrong = expected.copy()
        support = np.any(expected != 0, axis=3)
        wrong[10][support[10] & ~current[10]] = 0
        with self.assertRaisesRegex(GenerationError, "marker/trail frame"):
            validate_decoded_frames(wrong, expected, role="target", labels=_labels())

    def test_decoded_validator_rejects_adjacent_input_swap(self) -> None:
        expected = _input_frames()
        wrong = expected.copy()
        wrong[[10, 11]] = wrong[[11, 10]]
        with self.assertRaisesRegex(GenerationError, "frame-to-source alignment"):
            validate_decoded_frames(wrong, expected, role="input")

    def test_decoded_validator_rejects_answer_overlay_in_input(self) -> None:
        expected = _input_frames()
        answer = render_gaze_target(_labels())
        wrong = expected.copy()
        support = np.any(answer != 0, axis=3)
        wrong[support] = answer[support]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answer-overlay.mp4"
            encode_h264_video(wrong, path)
            decoded = decode_rgb_video(path)
            with self.assertRaisesRegex(
                GenerationError,
                "localized alteration|forbidden gaze-palette",
            ):
                validate_decoded_frames(decoded, expected, role="input")

    def test_target_validator_rejects_one_pixel_shift_and_slow_swap(self) -> None:
        labels = tuple(
            FrameGaze(index, index, 200 + index, 200, "fixation")
            for index in range(config.WINDOW_FRAMES)
        )
        expected = render_gaze_target(labels)
        shifted = np.zeros_like(expected)
        shifted[:, :, 1:, :] = expected[:, :, :-1, :]
        with self.assertRaisesRegex(GenerationError, "current point center"):
            validate_decoded_frames(
                shifted,
                expected,
                role="target",
                labels=labels,
            )
        swapped = expected.copy()
        swapped[[10, 11]] = swapped[[11, 10]]
        with self.assertRaisesRegex(GenerationError, "current point center"):
            validate_decoded_frames(
                swapped,
                expected,
                role="target",
                labels=labels,
            )


class MetadataAndPublicationTests(unittest.TestCase):
    def test_formal_context_rejects_assume_unchanged_critical_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in FORMAL_CRITICAL_FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"committed\n")
            subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "-c",
                    "user.name=Task431 Test",
                    "-c",
                    "user.email=task431@example.invalid",
                    "commit",
                    "-qm",
                    "fixture",
                ],
                check=True,
            )
            contract = root / "manifests/source_contract_v2.json"
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "update-index",
                    "--assume-unchanged",
                    str(contract.relative_to(root)),
                ],
                check=True,
            )
            contract.write_bytes(b"different worktree bytes\n")
            self.assertEqual(
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(root),
                        "status",
                        "--porcelain=v1",
                        "--untracked-files=all",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout,
                "",
            )
            with self.assertRaisesRegex(
                GenerationError,
                "ordinary tracked|differs from HEAD",
            ):
                resolve_formal_generation_context(root)

    def test_annotation_only_candidate_cannot_reach_writer(self) -> None:
        candidate = _candidate()
        candidate["source_provenance"]["source_video_sha256"] = None
        with self.assertRaisesRegex(GenerationError, "source_video_sha256"):
            validate_generation_candidate(candidate)

    def test_metadata_fingerprint_excludes_pipeline_commit(self) -> None:
        probe = VideoProbe(640, 480, config.SOURCE_VIDEO_FPS, 81, "h264", "yuv420p")
        first = build_metadata(
            _candidate(),
            input_probe=probe,
            target_probe=probe,
            commit=COMMIT_A,
            annotation_sha256="c" * 64,
        )
        second = build_metadata(
            _candidate(),
            input_probe=probe,
            target_probe=probe,
            commit=COMMIT_B,
            annotation_sha256="c" * 64,
        )
        self.assertEqual(
            first["identity"]["sample_fingerprint"],
            second["identity"]["sample_fingerprint"],
        )
        self.assertNotIn("/home/", json.dumps(first))

    def test_metadata_fingerprint_excludes_corpus_and_ordering_facts(self) -> None:
        probe = VideoProbe(640, 480, config.SOURCE_VIDEO_FPS, 81, "h264", "yuv420p")
        first_candidate = _candidate()
        second_candidate = _candidate()
        for key in (
            "source_identity_sha256",
            "gaze_archive_sha256",
            "video_links_content_sha256",
            "video_links_uri_inventory_sha256",
            "video_inventory_document_sha256",
            "video_inventory_rows_sha256",
        ):
            second_candidate["source_provenance"][key] = "d" * 64
        first = build_metadata(
            first_candidate,
            input_probe=probe,
            target_probe=probe,
            commit=COMMIT_A,
            annotation_sha256="c" * 64,
        )
        second = build_metadata(
            second_candidate,
            input_probe=probe,
            target_probe=probe,
            commit=COMMIT_A,
            annotation_sha256="c" * 64,
        )
        reordered_candidate = _candidate()
        reordered_candidate["ordinal"] = 99
        reordered_candidate["sample_id"] = f"{config.TASK_SLUG}_{99:09d}"
        reordered = build_metadata(
            reordered_candidate,
            input_probe=probe,
            target_probe=probe,
            commit=COMMIT_A,
            annotation_sha256="c" * 64,
        )
        self.assertEqual(
            first["identity"]["sample_fingerprint"],
            second["identity"]["sample_fingerprint"],
        )
        self.assertEqual(
            first["identity"]["sample_fingerprint"],
            reordered["identity"]["sample_fingerprint"],
        )
        self.assertNotIn("candidate_ordinal", first["optional"])
        self.assertEqual(
            set(first["optional"]["source_provenance"]),
            {"source_video_sha256", "source_url_sha256"},
        )
        changed_video_candidate = _candidate()
        changed_video_candidate["source_provenance"]["source_video_sha256"] = (
            "e" * 64
        )
        changed_video = build_metadata(
            changed_video_candidate,
            input_probe=probe,
            target_probe=probe,
            commit=COMMIT_A,
            annotation_sha256="c" * 64,
        )
        self.assertNotEqual(
            first["identity"]["sample_fingerprint"],
            changed_video["identity"]["sample_fingerprint"],
        )

    def test_renameat2_noreplace_primitive_preserves_existing_entry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            destination = root / "destination"
            source.mkdir()
            destination.mkdir()
            (source / "source-marker").write_text("source", encoding="utf-8")
            (destination / "destination-marker").write_text("destination", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _atomic_rename_noreplace(source, destination)
            self.assertTrue((source / "source-marker").is_file())
            self.assertEqual(
                (destination / "destination-marker").read_text(encoding="utf-8"),
                "destination",
            )

    def test_resume_rejects_child_replacement_after_decode(self) -> None:
        candidate = _candidate()
        labels = _labels()
        frames = _input_frames()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _state, destination = write_sample(
                candidate,
                frames,
                labels,
                root,
                commit=COMMIT_A,
            )
            replacement = root / "replacement.mp4"
            encode_h264_video(np.full_like(frames, 220), replacement)
            real_decode = generation_module.decode_rgb_video
            replaced = False

            def decode_then_replace(path, **kwargs):
                nonlocal replaced
                value = real_decode(path, **kwargs)
                if not replaced:
                    os.replace(replacement, destination / "input_video.mp4")
                    replaced = True
                return value

            with mock.patch.object(
                generation_module,
                "decode_rgb_video",
                side_effect=decode_then_replace,
            ), self.assertRaisesRegex(GenerationError, "sample file changed"):
                write_sample(
                    candidate,
                    frames,
                    labels,
                    root,
                    commit=COMMIT_A,
                )
            self.assertTrue(replaced)

    def test_publication_never_uses_directory_rename_window(self) -> None:
        candidate = _candidate()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_rename = generation_module._atomic_rename_noreplace
            real_validate_uncommitted = generation_module._validate_uncommitted_media
            real_write = generation_module._write_create_only
            directory_rename_called = False
            media_validated = False

            def reject_directory_rename(source, destination, **_kwargs):
                nonlocal directory_rename_called
                if _kwargs.get("source_dir_fd") is None:
                    return real_rename(source, destination, **_kwargs)
                directory_rename_called = True
                raise AssertionError("verified directory must not be pathname-renamed")

            def validate_before_commit(directory_fd, **kwargs):
                nonlocal media_validated
                self.assertNotIn("metadata.json", os.listdir(directory_fd))
                result = real_validate_uncommitted(directory_fd, **kwargs)
                media_validated = True
                return result

            def metadata_last(path, content):
                if path.name == "metadata.json":
                    self.assertTrue(media_validated)
                return real_write(path, content)

            with (
                mock.patch.object(
                    generation_module,
                    "_atomic_rename_noreplace",
                    side_effect=reject_directory_rename,
                ),
                mock.patch.object(
                    generation_module,
                    "_validate_uncommitted_media",
                    side_effect=validate_before_commit,
                ),
                mock.patch.object(
                    generation_module,
                    "_write_create_only",
                    side_effect=metadata_last,
                ),
            ):
                state, destination = write_sample(
                    candidate, _input_frames(), _labels(), root, commit=COMMIT_A
                )
            self.assertEqual(state, "written")
            self.assertFalse(directory_rename_called)
            self.assertTrue(media_validated)
            self.assertTrue((destination / "metadata.json").is_file())

    def test_incomplete_formal_directory_is_not_a_resumable_commit(self) -> None:
        candidate = _candidate()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / candidate["sample_id"]
            destination.mkdir()
            (destination / "prompt.txt").write_bytes(b"incomplete\n")
            with self.assertRaisesRegex(GenerationError, "four-file contract"):
                write_sample(
                    candidate,
                    _input_frames(),
                    _labels(),
                    root,
                    commit=COMMIT_A,
                )
            self.assertEqual(
                (destination / "prompt.txt").read_bytes(),
                b"incomplete\n",
            )

    def test_four_file_write_decode_validate_resume_and_invalid_collision(self) -> None:
        candidate = _candidate()
        labels = _labels()
        input_frames = _input_frames()
        expected_target = render_gaze_target(labels, input_frames)
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            state, destination = write_sample(
                candidate,
                input_frames,
                labels,
                output_root,
                commit=COMMIT_A,
            )
            self.assertEqual(state, "written")
            self.assertEqual(
                {entry.name for entry in destination.iterdir()},
                {
                    "input_video.mp4",
                    "target_video.mp4",
                    "prompt.txt",
                    "metadata.json",
                },
            )
            result = validate_sample_directory(
                destination,
                candidate=candidate,
                labels=labels,
                expected_commit=COMMIT_A,
                expected_input_frames=input_frames,
                expected_target_frames=expected_target,
            )
            self.assertEqual(result["metadata"]["schema_version"], "1.2")
            self.assertEqual(
                result["metadata"]["optional"]["source_window"]["valid_gaze_frames"],
                65,
            )
            for role in ("input", "target"):
                probe = probe_video(destination / f"{role}_video.mp4")
                self.assertEqual(probe.codec_name, "h264")
                self.assertEqual(probe.pixel_format, "yuv420p")
                self.assertEqual(probe.num_frames, 81)
                self.assertEqual(decode_rgb_video(destination / f"{role}_video.mp4").shape[0], 81)
            source_window = decode_source_video_window(
                destination / "input_video.mp4",
                start_frame=0,
            )
            self.assertEqual(source_window.shape, input_frames.shape)

            resumed, resumed_path = write_sample(
                candidate,
                input_frames,
                labels,
                output_root,
                commit=COMMIT_A,
            )
            self.assertEqual((resumed, resumed_path), ("skipped", destination))

            extra_directory = destination / "extra"
            extra_directory.mkdir()
            with self.assertRaisesRegex(GenerationError, "four-file contract"):
                validate_sample_directory(
                    destination,
                    candidate=candidate,
                    labels=labels,
                    expected_commit=COMMIT_A,
                )
            extra_directory.rmdir()

            (destination / "prompt.txt").write_bytes(b"foreign collision\n")
            before = (destination / "prompt.txt").read_bytes()
            with self.assertRaisesRegex(GenerationError, "frozen prompt"):
                write_sample(
                    candidate,
                    input_frames,
                    labels,
                    output_root,
                    commit=COMMIT_A,
                )
            self.assertEqual((destination / "prompt.txt").read_bytes(), before)

            foreign_prompt = output_root / "foreign-prompt.txt"
            foreign_prompt.write_bytes(config.PROMPT.encode("utf-8"))
            (destination / "prompt.txt").unlink()
            os.symlink(foreign_prompt, destination / "prompt.txt")
            with self.assertRaisesRegex(GenerationError, "symlink"):
                validate_sample_directory(
                    destination,
                    candidate=candidate,
                    labels=labels,
                    expected_commit=COMMIT_A,
                )

    def test_output_root_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = root / "real"
            link = root / "link"
            real.mkdir()
            os.symlink(real, link)
            with self.assertRaisesRegex(GenerationError, "real directory"):
                write_sample(
                    _candidate(),
                    _input_frames(),
                    _labels(),
                    link,
                    commit=COMMIT_A,
                )

    def test_output_root_replacement_cannot_redirect_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            output_root = parent / "output"
            original_root = parent / "original-output"
            output_root.mkdir()
            real_encode = generation_module.encode_h264_video
            swapped = False

            def replace_root(frames, path, *, pass_fds=()):
                nonlocal swapped
                if not swapped:
                    output_root.rename(original_root)
                    output_root.mkdir()
                    swapped = True
                return real_encode(frames, path, pass_fds=pass_fds)

            with mock.patch.object(
                generation_module,
                "encode_h264_video",
                side_effect=replace_root,
            ), self.assertRaisesRegex(GenerationError, "output root changed"):
                write_sample(
                    _candidate(),
                    _input_frames(),
                    _labels(),
                    output_root,
                    commit=COMMIT_A,
                )
            destination_name = _candidate()["sample_id"]
            self.assertFalse((output_root / destination_name).exists())
            self.assertTrue(any(original_root.iterdir()))

    def test_failure_never_removes_foreign_uncommitted_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            saved = output_root / "saved-original-uncommitted"
            marker_content = "foreign\n"
            destination = output_root / _candidate()["sample_id"]

            def replace_uncommitted(_frames, _path, *, pass_fds=()):
                del pass_fds
                destination.rename(saved)
                destination.mkdir()
                (destination / "foreign-marker").write_text(
                    marker_content,
                    encoding="utf-8",
                )
                raise GenerationError("injected encoder failure")

            with mock.patch.object(
                generation_module,
                "encode_h264_video",
                side_effect=replace_uncommitted,
            ), self.assertRaisesRegex(GenerationError, "injected encoder failure"):
                write_sample(
                    _candidate(),
                    _input_frames(),
                    _labels(),
                    output_root,
                    commit=COMMIT_A,
                )
            self.assertEqual(
                (destination / "foreign-marker").read_text(encoding="utf-8"),
                marker_content,
            )
            self.assertTrue(saved.is_dir())


if __name__ == "__main__":
    unittest.main()
