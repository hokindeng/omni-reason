from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
from scripts import generate as generate_script

from core.base import validate_metadata
from src.pipeline.config import (
    PROMPT,
    MARKER_TEXT_RGB,
    PITCH_FILL_RGB,
    PLAYBACK_FPS,
    TASK,
    VIDEO_SIZE,
    WINDOW_FRAMES,
)
from src.pipeline.generation import (
    GenerationError,
    _display_glyph_box,
    _write_create_only_at,
    build_metadata,
    compare_decoded_input_frame,
    compare_decoded_target_frame,
    decode_rgb_frames,
    encode_h264_video,
    generate_from_manifest_publication,
    probe_video,
    validate_decoded_target,
    validate_sample_directory,
    write_sample,
)
from src.pipeline.render_contract import (
    canonicalize_window,
    layout_frame,
    render_contract_sha256,
    render_target_frame,
)
from src.pipeline.source import (
    LoadedCandidateWindow,
    SourceError,
    _window_member_inventory_sha256,
    load_candidate_window,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _window() -> LoadedCandidateWindow:
    source_rows = {
        0: [
            {
                "track_id": "private-source-key",
                "role": "player",
                "team": "left",
                "jersey": None,
                "pixel_x": 960,
                "pixel_y": 540,
            }
        ]
    }
    canonical = canonicalize_window(source_rows, 0, WINDOW_FRAMES)
    paths = tuple(
        f"train/SNGS-001/{frame + 1:06d}.jpg" for frame in range(WINDOW_FRAMES)
    )
    contents = tuple(f"synthetic-jpeg-{frame}".encode() for frame in range(WINDOW_FRAMES))
    frame_sha256 = tuple(hashlib.sha256(content).hexdigest() for content in contents)
    candidate = {
        "sample_id": "Task_433_identity_aware_soccer_game_state_minimap_reconstruction_000000000",
        "ordinal": 0,
        "logical_source_id": "train:SNGS-001:frames-000000-000149",
        "split": "train",
        "sequence": "SNGS-001",
        "sequence_number": 1,
        "window_index": 0,
        "start_frame_index": 0,
        "end_frame_index_exclusive": WINDOW_FRAMES,
        "frame_count": WINDOW_FRAMES,
        "source_fps": PLAYBACK_FPS,
        "first_frame": "train/SNGS-001/000001.jpg",
        "last_frame": "train/SNGS-001/000150.jpg",
        "frame_member_inventory_sha256": _window_member_inventory_sha256(
            [
                {"path": path, "sha256": digest}
                for path, digest in zip(paths, frame_sha256, strict=True)
            ]
        ),
        "label_path": "train/SNGS-001/Labels-GameState.json",
        "label_sha256": "c" * 64,
        "person_annotation_rows": 1,
        "canonical_display_track_count": 1,
        "canonical_visible_state_sha256": canonical.visible_state_sha256,
        "display_identity_authority": "observable-first-appearance-v1;raw-track-id-forbidden",
        "render_contract_sha256": render_contract_sha256(),
        "target_authority": "official-v1.3-bbox_pitch-bottom-middle",
    }
    return LoadedCandidateWindow(
        candidate=candidate,
        frame_relative_paths=paths,
        frame_bytes=contents,
        frame_sha256=frame_sha256,
        public_frames=tuple(
            tuple(dict(row) for row in frame) for frame in canonical.public_frames
        ),
    )


def _probe(path: Path) -> dict[str, object]:
    return {
        "file": path.name,
        "width": VIDEO_SIZE[0],
        "height": VIDEO_SIZE[1],
        "fps": float(PLAYBACK_FPS),
        "num_frames": WINDOW_FRAMES,
        "codec": "h264",
        "pixel_format": "yuv420p",
    }


def _encoder(_frames, output_path: Path, **_contract) -> None:
    output_path.write_bytes(b"synthetic h264 fixture")


def _oracle(_path: Path, _window: LoadedCandidateWindow) -> dict[str, object]:
    return {"valid": True}


class GateBGenerationTests(unittest.TestCase):
    def setUp(self):
        record = {"players": {"left": "white shirts", "right": "blue shirts"},
                  "goalkeepers": {}, "required_goalkeeper_teams": []}
        patcher = patch("src.pipeline.team_prompt.binding_for", return_value=record)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_vendored_metadata_core_is_exact_reference_copy(self) -> None:
        pipeline_root = Path(__file__).resolve().parents[1]
        repository_root = Path(__file__).resolve().parents[4]
        for relative in (Path("core/base.py"), Path("core/__init__.py")):
            self.assertEqual(
                (pipeline_root / relative).read_bytes(),
                (repository_root / "reference" / "metadata_contract" / relative).read_bytes(),
            )

    def test_candidate_loader_recaptures_exact_label_jpegs_and_public_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence = root / "train" / "SNGS-001"
            sequence.mkdir(parents=True)
            payload = {
                "info": {"version": "1.3", "frame_rate": 25, "seq_length": 750},
                "images": [
                    {
                        "image_id": str(index + 1),
                        "file_name": f"{index + 1:06d}.jpg",
                        "width": VIDEO_SIZE[0],
                        "height": VIDEO_SIZE[1],
                    }
                    for index in range(750)
                ],
                "annotations": [
                    {
                        "supercategory": "object",
                        "image_id": "1",
                        "track_id": "private-source-key",
                        "attributes": {
                            "role": "player",
                            "team": "left",
                            "jersey": None,
                        },
                        "bbox_pitch": {
                            "x_bottom_middle": 0.0,
                            "y_bottom_middle": 0.0,
                        },
                    }
                ],
            }
            label_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            (sequence / "Labels-GameState.json").write_bytes(label_bytes)
            buffer = io.BytesIO()
            Image.new("RGB", VIDEO_SIZE, (10, 20, 30)).save(buffer, format="JPEG")
            first_frame = sequence / "000001.jpg"
            first_frame.write_bytes(buffer.getvalue())
            for frame_number in range(2, WINDOW_FRAMES + 1):
                os.link(first_frame, sequence / f"{frame_number:06d}.jpg")

            candidate = dict(_window().candidate)
            candidate["label_sha256"] = hashlib.sha256(label_bytes).hexdigest()
            jpeg_digest = hashlib.sha256(buffer.getvalue()).hexdigest()
            candidate["frame_member_inventory_sha256"] = (
                _window_member_inventory_sha256(
                    [
                        {
                            "path": f"train/SNGS-001/{index:06d}.jpg",
                            "sha256": jpeg_digest,
                        }
                        for index in range(1, WINDOW_FRAMES + 1)
                    ]
                )
            )
            loaded = load_candidate_window(root, candidate)
            self.assertEqual(len(loaded.frame_bytes), WINDOW_FRAMES)
            self.assertEqual(len(loaded.frame_sha256), WINDOW_FRAMES)
            self.assertEqual(len(set(loaded.frame_sha256)), 1)
            self.assertEqual(loaded.public_frames[0][0]["display_id"], 1)
            self.assertNotIn("track_id", loaded.public_frames[0][0])

    def test_metadata_1_2_is_stable_and_contains_no_private_ids_or_local_paths(self) -> None:
        window = _window()
        metadata_a = build_metadata(
            window,
            input_probe=_probe(Path("input_video.mp4")),
            target_probe=_probe(Path("target_video.mp4")),
            commit=COMMIT_A,
        )
        metadata_b = build_metadata(
            window,
            input_probe=_probe(Path("input_video.mp4")),
            target_probe=_probe(Path("target_video.mp4")),
            commit=COMMIT_B,
        )
        validate_metadata(metadata_a, expected_commit=COMMIT_A, require_1_2=True)
        self.assertEqual(metadata_a["task"], TASK)
        self.assertEqual(
            metadata_a["identity"]["sample_fingerprint"],
            metadata_b["identity"]["sample_fingerprint"],
        )
        encoded = json.dumps(metadata_a, sort_keys=True)
        self.assertNotIn("private-source-key", encoded)
        self.assertNotIn("track_id", encoded)
        self.assertNotIn("/home/", encoded)
        self.assertEqual(len(metadata_a["optional"]["frame_bindings"]), WINDOW_FRAMES)
        self.assertEqual(
            metadata_a["optional"]["render_contract_sha256"],
            render_contract_sha256(),
        )
        self.assertNotIn("candidate_ordinal", metadata_a["optional"])

    def test_resume_rejects_wrong_pipeline_name_or_version(self) -> None:
        window = _window()
        dependencies = {
            "encoder": _encoder,
            "probe": _probe,
            "input_decoder_oracle": _oracle,
            "target_decoder_oracle": _oracle,
        }
        with tempfile.TemporaryDirectory() as directory:
            _status, destination = write_sample(
                window,
                Path(directory),
                commit=COMMIT_A,
                **dependencies,
            )
            metadata_path = destination / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            fingerprint = metadata["identity"]["sample_fingerprint"]
            metadata["pipeline"]["name"] = "wrong-producer"
            metadata["pipeline"]["version"] = "999"
            self.assertEqual(metadata["identity"]["sample_fingerprint"], fingerprint)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(GenerationError, "recaptured source identity"):
                validate_sample_directory(
                    destination,
                    window,
                    expected_commit=COMMIT_A,
                    **{key: value for key, value in dependencies.items() if key != "encoder"},
                )

    def test_four_file_atomic_write_resume_and_invalid_existing_no_overwrite(self) -> None:
        window = _window()
        oracle_calls: list[Path] = []

        def recording_oracle(path: Path, _window: LoadedCandidateWindow) -> dict[str, object]:
            oracle_calls.append(path)
            return {"valid": True}

        dependencies = {
            "encoder": _encoder,
            "probe": _probe,
            "input_decoder_oracle": recording_oracle,
            "target_decoder_oracle": recording_oracle,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status, destination = write_sample(
                window,
                root,
                commit=COMMIT_A,
                **dependencies,
            )
            self.assertEqual(status, "written")
            self.assertEqual(len(oracle_calls), 4)
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            validate_sample_directory(
                destination,
                window,
                expected_commit=COMMIT_A,
                probe=_probe,
                input_decoder_oracle=_oracle,
                target_decoder_oracle=_oracle,
            )
            resumed, same_destination = write_sample(
                window,
                root,
                commit=COMMIT_A,
                **dependencies,
            )
            self.assertEqual(resumed, "skipped")
            self.assertEqual(same_destination, destination)
            self.assertEqual(len(oracle_calls), 6)
            self.assertTrue(
                all(
                    path.as_posix().startswith("/proc/self/fd/")
                    for path in oracle_calls[-2:]
                )
            )
            self.assertFalse(any(path.name.startswith(".") for path in root.iterdir()))

            bad_prompt = "tampered\n"
            (destination / "prompt.txt").write_text(bad_prompt, encoding="utf-8")
            with self.assertRaisesRegex(GenerationError, "frozen exact Prompt"):
                write_sample(window, root, commit=COMMIT_A, **dependencies)
            self.assertEqual(
                (destination / "prompt.txt").read_text(encoding="utf-8"),
                bad_prompt,
            )

    def test_direct_commit_never_replaces_an_existing_directory(self) -> None:
        window = _window()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / str(window.candidate["sample_id"])
            destination.mkdir()
            (destination / "kept").write_text("kept", encoding="utf-8")
            with self.assertRaisesRegex(GenerationError, "unexpected entries"):
                write_sample(
                    window,
                    root,
                    commit=COMMIT_A,
                    encoder=_encoder,
                    probe=_probe,
                    input_decoder_oracle=_oracle,
                    target_decoder_oracle=_oracle,
                )
            self.assertEqual((destination / "kept").read_text(encoding="utf-8"), "kept")
            self.assertFalse((destination / "metadata.json").exists())

    def test_exact_uncommitted_directory_resumes_with_metadata_last(self) -> None:
        window = _window()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / str(window.candidate["sample_id"])
            destination.mkdir()
            (destination / "input_video.mp4").write_bytes(b"synthetic h264 fixture")
            (destination / "target_video.mp4").write_bytes(b"synthetic h264 fixture")
            (destination / "prompt.txt").write_text(
                __import__("src.pipeline.context", fromlist=["prompt_for"]).prompt_for(window).rstrip() + "\n",
                encoding="utf-8",
            )
            self.assertFalse((destination / "metadata.json").exists())
            with self.assertRaisesRegex(GenerationError, "uncommitted"):
                validate_sample_directory(
                    destination,
                    window,
                    expected_commit=COMMIT_A,
                    probe=_probe,
                    input_decoder_oracle=_oracle,
                    target_decoder_oracle=_oracle,
                )

            status, observed = write_sample(
                window,
                root,
                commit=COMMIT_A,
                encoder=_encoder,
                probe=_probe,
                input_decoder_oracle=_oracle,
                target_decoder_oracle=_oracle,
            )
            self.assertEqual(status, "written")
            self.assertEqual(observed, destination)
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / str(window.candidate["sample_id"])
            destination.mkdir()
            (destination / "prompt.txt").write_text("foreign\n", encoding="utf-8")
            with self.assertRaisesRegex(GenerationError, "frozen exact Prompt"):
                write_sample(
                    window,
                    root,
                    commit=COMMIT_A,
                    encoder=_encoder,
                    probe=_probe,
                    input_decoder_oracle=_oracle,
                    target_decoder_oracle=_oracle,
                )
            self.assertEqual(
                (destination / "prompt.txt").read_text(encoding="utf-8"),
                "foreign\n",
            )
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"prompt.txt"},
            )
            self.assertFalse((destination / "metadata.json").exists())

    def test_commit_window_replacement_never_publishes_the_foreign_directory(self) -> None:
        window = _window()
        real_write = _write_create_only_at

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / str(window.candidate["sample_id"])
            validated = destination.with_name(destination.name + ".validated")

            def replace_at_commit(
                directory_fd: int,
                name: str,
                content: bytes,
            ) -> None:
                if name == "metadata.json":
                    self.assertEqual(
                        {path.name for path in destination.iterdir()},
                        {"input_video.mp4", "target_video.mp4", "prompt.txt"},
                    )
                    destination.rename(validated)
                    destination.mkdir()
                    (destination / "foreign").write_text("foreign", encoding="utf-8")
                real_write(directory_fd, name, content)

            with patch(
                "src.pipeline.generation._write_create_only_at",
                side_effect=replace_at_commit,
            ), self.assertRaisesRegex(GenerationError, "changed during commit"):
                write_sample(
                    window,
                    root,
                    commit=COMMIT_A,
                    encoder=_encoder,
                    probe=_probe,
                    input_decoder_oracle=_oracle,
                    target_decoder_oracle=_oracle,
                )
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"foreign"},
            )
            self.assertFalse((destination / "metadata.json").exists())
            self.assertEqual(
                {path.name for path in validated.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )

    def test_validator_rejects_extra_directories_and_symlinked_payloads(self) -> None:
        window = _window()
        dependencies = {
            "encoder": _encoder,
            "probe": _probe,
            "input_decoder_oracle": _oracle,
            "target_decoder_oracle": _oracle,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _status, destination = write_sample(
                window,
                root,
                commit=COMMIT_A,
                **dependencies,
            )
            extra = destination / "unexpected"
            extra.mkdir()
            with self.assertRaisesRegex(GenerationError, "four-file contract"):
                validate_sample_directory(
                    destination,
                    window,
                    expected_commit=COMMIT_A,
                    probe=_probe,
                    input_decoder_oracle=_oracle,
                    target_decoder_oracle=_oracle,
                )
            extra.rmdir()
            input_video = destination / "input_video.mp4"
            input_video.unlink()
            input_video.symlink_to(destination / "target_video.mp4")
            with self.assertRaisesRegex(GenerationError, "regular data"):
                validate_sample_directory(
                    destination,
                    window,
                    expected_commit=COMMIT_A,
                    probe=_probe,
                    input_decoder_oracle=_oracle,
                    target_decoder_oracle=_oracle,
                )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_real_ffmpeg_roundtrip_is_h264_yuv420p_and_fully_decodable(self) -> None:
        frames = []
        for index in range(8):
            x = np.arange(64, dtype=np.uint8)[None, :]
            y = np.arange(48, dtype=np.uint8)[:, None]
            rgb = np.empty((48, 64, 3), dtype=np.uint8)
            rgb[:, :, 0] = (x + index * 7) % 255
            rgb[:, :, 1] = (y + index * 11) % 255
            rgb[:, :, 2] = 80 + index
            frames.append(Image.fromarray(rgb, mode="RGB"))
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "roundtrip.mp4"
                repeated = Path(directory) / "roundtrip-repeat.mp4"
                encode_h264_video(
                    frames,
                    output,
                    width=64,
                    height=48,
                    fps=8,
                    expected_frames=8,
                )
                directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    encode_h264_video(
                        frames,
                        Path(f"/proc/self/fd/{directory_fd}") / repeated.name,
                        width=64,
                        height=48,
                        fps=8,
                        expected_frames=8,
                    )
                finally:
                    os.close(directory_fd)
                self.assertEqual(output.read_bytes(), repeated.read_bytes())
                media_fd = os.open(repeated, os.O_RDONLY)
                try:
                    media_path = Path(f"/proc/self/fd/{media_fd}")
                    observed = probe_video(media_path)
                    self.assertEqual(observed["codec"], "h264")
                    self.assertEqual(observed["pixel_format"], "yuv420p")
                    self.assertEqual(observed["num_frames"], 8)
                    decoded = list(decode_rgb_frames(media_path, width=64, height=48))
                finally:
                    os.close(media_fd)
                self.assertEqual(len(decoded), 8)
                for actual, expected in zip(decoded, frames, strict=True):
                    difference = np.abs(
                        np.asarray(actual, dtype=np.int16)
                        - np.asarray(expected, dtype=np.int16)
                    )
                    self.assertLess(float(difference.mean()), 5.0)
                    actual.close()
        finally:
            for frame in frames:
                frame.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_full_size_target_roundtrip_passes_every_decoded_frame_oracle(self) -> None:
        window = _window()

        def target_frames():
            for rows in window.public_frames:
                frame = render_target_frame(rows)
                try:
                    yield frame
                finally:
                    frame.close()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "target_video.mp4"
            encode_h264_video(
                target_frames(),
                output,
                width=VIDEO_SIZE[0],
                height=VIDEO_SIZE[1],
                fps=PLAYBACK_FPS,
                expected_frames=WINDOW_FRAMES,
            )
            observed = probe_video(output)
            self.assertEqual(observed["num_frames"], WINDOW_FRAMES)
            audit = validate_decoded_target(output, window)
            self.assertEqual(audit["frames"], WINDOW_FRAMES)

    def test_target_oracle_rejects_missing_and_invented_markers(self) -> None:
        public_rows = _window().public_frames[0]
        expected = render_target_frame(public_rows)
        try:
            exact = expected.copy()
            try:
                compare_decoded_target_frame(
                    exact,
                    expected,
                    public_rows,
                    frame_index=0,
                )
            finally:
                exact.close()
            missing = expected.copy()
            marker = public_rows[0]
            draw = ImageDraw.Draw(missing)
            x, y = int(marker["pixel_x"]), int(marker["pixel_y"])
            draw.rectangle((x - 16, y - 16, x + 16, y + 16), fill=PITCH_FILL_RGB)
            with self.assertRaisesRegex(GenerationError, "marker|local artifact"):
                compare_decoded_target_frame(
                    missing,
                    expected,
                    public_rows,
                    frame_index=0,
                )

            empty_expected = render_target_frame(())
            invented = empty_expected.copy()
            ImageDraw.Draw(invented).ellipse(
                (300, 300, 340, 340),
                fill=(37, 99, 235),
            )
            with self.assertRaisesRegex(GenerationError, "local artifact"):
                compare_decoded_target_frame(
                    invented,
                    empty_expected,
                    (),
                    frame_index=1,
                )
            missing.close()
            empty_expected.close()
            invented.close()
        finally:
            expected.close()

    def test_target_oracle_rejects_numeric_overlay(self) -> None:
        from src.pipeline.render_contract import _draw_bitmap_text
        row = _window().public_frames[0][0]
        expected = render_target_frame([row])
        for label in ("1", "8", "23"):
            actual = expected.copy()
            _draw_bitmap_text(actual, (int(row['pixel_x'])-3, int(row['pixel_y'])-5), label, MARKER_TEXT_RGB)
            with self.assertRaises(GenerationError):
                compare_decoded_target_frame(actual, expected, [row], frame_index=0)
            actual.close()
        expected.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_target_oracle_rejects_text_after_h264_roundtrip(self) -> None:
        from src.pipeline.render_contract import _draw_bitmap_text
        window = _window()
        row = window.public_frames[0][0]
        frames = []
        for rows in window.public_frames:
            image = render_target_frame(rows)
            if rows:
                _draw_bitmap_text(image, (int(row['pixel_x'])-3, int(row['pixel_y'])-5), "8", MARKER_TEXT_RGB)
            frames.append(image)
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/"forbidden-text.mp4"
                encode_h264_video(frames, output, width=VIDEO_SIZE[0], height=VIDEO_SIZE[1], fps=PLAYBACK_FPS, expected_frames=WINDOW_FRAMES)
                with self.assertRaises(GenerationError):validate_decoded_target(output, window)
        finally:
            for image in frames:image.close()

    def test_input_oracle_rejects_small_persistent_local_substitution(self) -> None:
        for size in (8, 10, 32):
            with self.subTest(size=size):
                expected = Image.new("RGB", VIDEO_SIZE, (128, 128, 128))
                actual = expected.copy()
                ImageDraw.Draw(actual).rectangle(
                    (400, 300, 399 + size, 299 + size),
                    fill=(0, 0, 0),
                )
                try:
                    with self.assertRaisesRegex(GenerationError, "does not match its JPEG"):
                        compare_decoded_input_frame(actual, expected, frame_index=0)
                finally:
                    actual.close()
                    expected.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_input_oracle_accepts_legitimate_full_size_h264_roundtrip(self) -> None:
        source = Image.new("RGB", VIDEO_SIZE, (42, 110, 55))
        ImageDraw.Draw(source).rectangle((300, 200, 1200, 800), fill=(30, 90, 180))
        jpeg = io.BytesIO()
        source.save(jpeg, format="JPEG", quality=90)
        with Image.open(io.BytesIO(jpeg.getvalue())) as decoded_jpeg:
            expected = decoded_jpeg.convert("RGB")
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "input.mp4"
                encode_h264_video(
                    [expected],
                    output,
                    width=VIDEO_SIZE[0],
                    height=VIDEO_SIZE[1],
                    fps=PLAYBACK_FPS,
                    expected_frames=1,
                )
                decoded = decode_rgb_frames(
                    output,
                    width=VIDEO_SIZE[0],
                    height=VIDEO_SIZE[1],
                )
                actual = next(decoded)
                decoded.close()
                try:
                    compare_decoded_input_frame(actual, expected, frame_index=0)
                finally:
                    actual.close()
        finally:
            expected.close()
            source.close()

    def test_cli_rejects_explicitly_empty_ordinals(self) -> None:
        with patch(
            "sys.argv",
            ["generate.py", "--dataset-root", "/unused", "--ordinals", ""],
        ), self.assertRaisesRegex(SystemExit, "at least one integer"):
            generate_script.main()

    def test_formal_generation_remains_blocked_without_reviewed_source_authority(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocked_path = root / "blocked-source.json"
            blocked = json.loads((ROOT / "source_manifests/source_identity_contract.json").read_text())
            blocked["source_status"] = "BLOCKED"
            for key in blocked:
                if key.startswith("trusted_"):
                    blocked[key] = None
            blocked_path.write_text(json.dumps(blocked))
            with patch("src.pipeline.source.SOURCE_IDENTITY_CONTRACT_PATH", blocked_path), self.assertRaisesRegex(SourceError, "BLOCKED_SOURCE_PREFLIGHT"):
                generate_from_manifest_publication(
                    root / "manifest.jsonl",
                    root / "manifest.audit.json",
                    root / "source",
                    root / "output",
                    commit=COMMIT_A,
                    num_samples=1,
                )


if __name__ == "__main__":
    unittest.main()
