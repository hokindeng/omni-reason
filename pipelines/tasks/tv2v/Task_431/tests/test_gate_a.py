from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from scripts import source_census as source_census_module
from scripts.source_census import _write_create_only
from src.pipeline import config
from src.pipeline import source as source_module
from src.pipeline import stable_fs as stable_fs_module
from src.pipeline import task_contract as task_contract_module
from src.pipeline.generation import (
    GenerationError,
    generate_from_trusted_sources_synthetic,
)
from src.pipeline.source import build_source_census, load_video_inventory
from src.pipeline.task_contract import plan_generation


ROOT = Path(__file__).resolve().parents[1]


def _header() -> str:
    return "## [BeGaze]\nTime\tColumns\n"


def _old_rows(valid: int = 65) -> str:
    rows = []
    for frame in range(81):
        x = "100" if frame < valid else "-1"
        state = "Fixation" if frame % 2 == 0 else "Saccade"
        rows.append(f"0 SMP 1 {x} 200 {frame} {state}")
    return _header() + "\n".join(rows) + "\n"


def _new_rows(valid: int = 65) -> str:
    rows = []
    for frame in range(81):
        values = ["0"] * 24
        values[5] = "300" if frame < valid else "1300"
        values[6] = "400"
        seconds, within = divmod(frame, 24)
        values.extend([f"00:00:{seconds:02d}:{within:02d}", "Blink"])
        rows.append(" ".join(values))
    return _header() + "\n".join(rows) + "\n"


class Task431GateATest(unittest.TestCase):
    def test_source_and_renderer_agree_on_zero_tracking_loss(self) -> None:
        import io
        from src.pipeline.generation import aggregate_gaze_window, parse_begaze_text

        text = (_header() + "\n".join([
            "0 SMP 1 200 400 0 Fixation",
            "0 SMP 1 0 0 0 -",
            "0 SMP 1 0 0 1 Blink",
            "0 SMP 1 0 0 2 -",
            "0 SMP 1 0 0 3 Fixation",
            "0 SMP 1 0 80 4 -",
        ]) + "\n").encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("gaze_data/Sentinel.txt", text)
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
            stats = source_module._inspect_gaze_member(archive, "gaze_data/Sentinel.txt")
        labels = aggregate_gaze_window(parse_begaze_text(text), window_start_frame=0, num_frames=5)
        self.assertEqual(stats.valid_frame_indices, (0, 3, 4))
        self.assertEqual(stats.invalid_point_rows, 3)
        self.assertEqual(stats.frames_with_valid_point, sum(label.valid for label in labels))

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archive = self.root / "gaze.zip"
        self._write_archive()
        self.links = self.root / "video_links.txt"
        self.links.write_text(
            "https://example.invalid/A.mp4\nhttps://example.invalid/B.mp4\n",
            encoding="utf-8",
        )
        self.media_ready = False

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_archive(self, *, old_x: str = "100", old_valid: int = 65) -> None:
        old_rows = _old_rows(valid=old_valid).replace("100", old_x)
        with zipfile.ZipFile(self.archive, "w", zipfile.ZIP_STORED) as handle:
            handle.writestr("gaze_data/gaze_data/A.txt", old_rows)
            handle.writestr("gaze_data/gaze_data/B.txt", _new_rows())

    def _inventory_data(
        self,
        *,
        sha_a: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int | float = 24,
        a_source_url: str = "https://example.invalid/A.mp4",
        a_local_path: Path | None = None,
    ) -> dict[str, object]:
        self._ensure_media()
        a_path = a_local_path or self.root / "A.mp4"
        b_path = self.root / "B.mp4"
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        return {
            "schema_version": "task431-video-inventory/2",
            "videos": [
                {
                    "session_id": "A",
                    "source_url": a_source_url,
                    "local_path": str(a_path),
                    "bytes": a_path.stat().st_size,
                    "sha256": sha_a if sha_a is not None else digest(a_path),
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "num_frames": 81,
                },
                {
                    "session_id": "B",
                    "source_url": "https://example.invalid/B.mp4",
                    "local_path": str(b_path),
                    "bytes": b_path.stat().st_size,
                    "sha256": digest(b_path),
                    "width": 640,
                    "height": 480,
                    "fps": 24,
                    "num_frames": 80,
                },
            ],
        }

    def _ensure_media(self) -> None:
        if self.media_ready:
            return
        for name, frames, color in (("A.mp4", 81, "red"), ("B.mp4", 80, "green")):
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c={color}:s=640x480:r=24",
                    "-frames:v",
                    str(frames),
                    "-c:v",
                    "mpeg4",
                    "-q:v",
                    "2",
                    "-y",
                    str(self.root / name),
                ],
                check=True,
            )
        self.media_ready = True

    def _write_inventory(
        self, data: dict[str, object] | None = None, *, name: str = "inventory.json"
    ) -> Path:
        path = self.root / name
        path.write_text(
            json.dumps(data if data is not None else self._inventory_data()),
            encoding="utf-8",
        )
        return path

    def _write_trusted_source_contract(self, digest: str, *, name: str) -> Path:
        contract = json.loads(
            (ROOT / "manifests" / "source_contract_v2.json").read_text(
                encoding="utf-8"
            )
        )
        contract["source_status"] = "PASS"
        contract["trusted_census_sha256"] = digest
        path = self.root / name
        path.write_text(json.dumps(contract), encoding="utf-8")
        return path

    @staticmethod
    def _canonical(value: object) -> str:
        return hashlib.sha256(
            json.dumps(
                value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

    @classmethod
    def _resign(cls, census: dict[str, object]) -> None:
        census["aggregate"]["candidate_identity_sha256"] = cls._canonical(
            census["candidates"]
        )
        census.pop("census_sha256", None)
        census["census_sha256"] = cls._canonical(census)

    @classmethod
    def _resign_all_source_identities(cls, census: dict[str, object]) -> None:
        identity = census["source"]["identity"]
        inventory = identity["video_inventory"]
        rows = inventory["rows"]
        inventory["rows_sha256"] = cls._canonical(rows)
        canonical_inventory = {
            "schema_version": inventory["schema_version"],
            "videos": rows,
        }
        encoded = (
            json.dumps(
                canonical_inventory,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
        inventory["bytes"] = len(encoded)
        inventory["document_sha256"] = hashlib.sha256(encoded).hexdigest()
        census["source"]["identity_sha256"] = cls._canonical(identity)
        for candidate in census["candidates"]:
            provenance = candidate["source_provenance"]
            provenance["source_identity_sha256"] = census["source"]["identity_sha256"]
            provenance["video_inventory_document_sha256"] = inventory[
                "document_sha256"
            ]
            provenance["video_inventory_rows_sha256"] = inventory["rows_sha256"]
            matching = next(
                row for row in rows if row["session_id"] == candidate["session_id"]
            )
            provenance["source_video_sha256"] = matching["sha256"]
        cls._resign(census)

    def test_annotation_only_census_is_explicitly_blocked(self) -> None:
        census = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        self.assertEqual(census["gate_a_design_status"], "PASS")
        self.assertEqual(census["status"], "BLOCKED_VIDEO_INVENTORY")
        self.assertFalse(census["gate_b_source_inventory_ready"])
        self.assertEqual(census["aggregate"]["eligible_candidates"], 2)
        self.assertEqual(
            [row["sample_id"] for row in census["candidates"]],
            [
                "Task_431_egocentric_gaze_scanpath_state_reconstruction_000000000",
                "Task_431_egocentric_gaze_scanpath_state_reconstruction_000000001",
            ],
        )
        self.assertEqual(census["aggregate"]["invalid_point_rows"], 32)
        self.assertEqual(
            census["candidates"][0]["source_provenance"][
                "source_identity_sha256"
            ],
            census["source"]["identity_sha256"],
        )
        path = self.root / "blocked-census.json"
        path.write_text(json.dumps(census), encoding="utf-8")
        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            plan = plan_generation(path, 1)
        self.assertEqual(plan["status"], "BLOCKED_SOURCE_PREFLIGHT")
        self.assertEqual(plan["source_census_status"], "BLOCKED_VIDEO_INVENTORY")

    def test_video_bound_census_passes_and_clamps(self) -> None:
        # Generation now requires a complete tracked window; B still tests
        # source-video clamping and cannot become a complete candidate.
        self._write_archive(old_valid=81)
        inventory = load_video_inventory(self._write_inventory())
        census = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=inventory,
            expected_sessions=2,
        )
        self.assertEqual(census["status"], "PASS")
        self.assertTrue(census["gate_b_source_inventory_ready"])
        self.assertEqual(census["aggregate"]["complete_windows"], 1)
        self.assertEqual(census["aggregate"]["eligible_candidates"], 1)
        embedded_rows = census["source"]["identity"]["video_inventory"]["rows"]
        self.assertTrue(all("local_path" not in row for row in embedded_rows))
        self.assertNotIn(str(self.root), json.dumps(census))
        path = self.root / "census.json"
        path.write_text(json.dumps(census), encoding="utf-8")
        trusted_contract = self._write_trusted_source_contract(
            census["census_sha256"],
            name="trusted-source-contract.json",
        )
        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            untrusted = plan_generation(path, 1)
            untrusted_explicit = plan_generation(path, None, ordinals=(0,))
            self.assertEqual(untrusted_explicit["status"], "BLOCKED_SOURCE_PREFLIGHT")
            self.assertEqual(untrusted_explicit["selected_sample_ids"], [])
            blocked_output = self.root / "must-not-be-created"
            with self.assertRaisesRegex(GenerationError, "source preflight"):
                generate_from_trusted_sources_synthetic(
                    path,
                    self.root / "does-not-exist.zip",
                    self.root / "does-not-exist-videos",
                    blocked_output,
                    commit="a" * 40,
                    num_samples=1,
                )
            self.assertFalse(blocked_output.exists())
            with mock.patch.object(
                task_contract_module,
                "SOURCE_CONTRACT_PATH",
                trusted_contract,
            ):
                plan = plan_generation(path, 1)
        self.assertEqual(untrusted["status"], "BLOCKED_SOURCE_PREFLIGHT")
        self.assertEqual(untrusted["selected_sample_ids"], [])
        self.assertFalse(untrusted["census_trust"]["matches"])
        self.assertEqual(plan["requested_samples"], 1)
        self.assertEqual(len(plan["selected_sample_ids"]), 1)
        self.assertEqual(plan["status"], "READY_GATE_B_GENERATION")
        self.assertEqual(
            plan["selected_samples"][0]["source_provenance"][
                "source_video_sha256"
            ],
            hashlib.sha256((self.root / "A.mp4").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            plan["source_provenance"]["source_identity_sha256"],
            census["source"]["identity_sha256"],
        )
        synthetic_output = self.root / "synthetic-validation"
        with (
            mock.patch.object(config, "EXPECTED_SESSIONS", 2),
            mock.patch.object(
                task_contract_module,
                "SOURCE_CONTRACT_PATH",
                trusted_contract,
            ),
        ):
            first_generation = generate_from_trusted_sources_synthetic(
                path,
                self.archive,
                self.root,
                synthetic_output,
                commit="a" * 40,
                ordinals=(0,),
            )
            resumed_generation = generate_from_trusted_sources_synthetic(
                path,
                self.archive,
                self.root,
                synthetic_output,
                commit="a" * 40,
                num_samples=1,
            )
        self.assertEqual(first_generation["written"], 1)
        self.assertEqual(first_generation["skipped"], 0)
        self.assertEqual(resumed_generation["written"], 0)
        self.assertEqual(resumed_generation["skipped"], 1)

    def test_same_shape_gaze_change_changes_census_and_sample_provenance(self) -> None:
        before = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        original_bytes = self.archive.stat().st_size
        self._write_archive(old_x="101")
        self.assertEqual(self.archive.stat().st_size, original_bytes)
        after = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        self.assertEqual(before["aggregate"]["source_rows"], after["aggregate"]["source_rows"])
        self.assertEqual(
            before["candidates"][0]["valid_gaze_frames"],
            after["candidates"][0]["valid_gaze_frames"],
        )
        self.assertNotEqual(
            before["source"]["identity"]["gaze_archive"]["sha256"],
            after["source"]["identity"]["gaze_archive"]["sha256"],
        )
        self.assertNotEqual(
            before["source"]["identity_sha256"],
            after["source"]["identity_sha256"],
        )
        self.assertNotEqual(
            before["candidates"][0]["source_provenance"],
            after["candidates"][0]["source_provenance"],
        )

    def test_link_content_and_uri_change_changes_sample_provenance(self) -> None:
        before = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        self.links.write_text(
            "https://changed.invalid/A.mp4\nhttps://changed.invalid/B.mp4\n",
            encoding="utf-8",
        )
        after = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        before_links = before["source"]["identity"]["video_links"]
        after_links = after["source"]["identity"]["video_links"]
        self.assertNotEqual(before_links["content_sha256"], after_links["content_sha256"])
        self.assertNotEqual(
            before_links["uri_inventory_sha256"], after_links["uri_inventory_sha256"]
        )
        self.assertNotEqual(
            before["candidates"][0]["source_provenance"],
            after["candidates"][0]["source_provenance"],
        )

    def test_authority_snapshots_reject_parse_path_swaps(self) -> None:
        original_archive = self.archive.read_bytes()
        self._write_archive(old_x="-10")
        alternate_archive = self.root / "alternate-gaze.zip"
        self.archive.replace(alternate_archive)
        self.archive.write_bytes(original_archive)
        real_gaze_parser = source_module._inspect_gaze_bytes

        def swap_gaze_during_parse(content: bytes):
            alternate_archive.replace(self.archive)
            return real_gaze_parser(content)

        with mock.patch.object(
            source_module,
            "_inspect_gaze_bytes",
            side_effect=swap_gaze_during_parse,
        ):
            with self.assertRaisesRegex(
                ValueError, "gaze archive changed while it was parsed"
            ):
                build_source_census(
                    gaze_archive=self.archive,
                    video_links=self.links,
                    expected_sessions=2,
                )

        self.archive.write_bytes(original_archive)
        original_links = self.links.read_bytes()
        alternate_links = self.root / "alternate-links.txt"
        alternate_links.write_text(
            "https://changed.invalid/A.mp4\nhttps://changed.invalid/B.mp4\n",
            encoding="utf-8",
        )
        real_link_parser = source_module._load_video_link_bytes

        def swap_links_during_parse(content: bytes):
            alternate_links.replace(self.links)
            return real_link_parser(content)

        with mock.patch.object(
            source_module,
            "_load_video_link_bytes",
            side_effect=swap_links_during_parse,
        ):
            with self.assertRaisesRegex(
                ValueError, "video link list changed while it was parsed"
            ):
                build_source_census(
                    gaze_archive=self.archive,
                    video_links=self.links,
                    expected_sessions=2,
                )
        self.assertNotEqual(self.links.read_bytes(), original_links)

    def test_authority_snapshots_reject_parent_rename_symlink_swaps(self) -> None:
        for name, source_name in (
            ("gaze", "gaze.zip"),
            ("links", "video_links.txt"),
        ):
            with self.subTest(authority=name):
                base = self.root / f"authority-{name}"
                parent = base / "current"
                held = base / "held"
                attacker = base / "attacker"
                parent.mkdir(parents=True)
                attacker.mkdir()
                original = self.archive if name == "gaze" else self.links
                shutil.copyfile(original, parent / source_name)
                shutil.copyfile(original, attacker / source_name)
                real_open = os.open
                swapped = False

                def swap_before_parent_open(path, flags, mode=0o777, *, dir_fd=None):
                    nonlocal swapped
                    if not swapped and dir_fd is None and Path(path) == parent:
                        swapped = True
                        parent.rename(held)
                        parent.symlink_to(attacker, target_is_directory=True)
                    return real_open(path, flags, mode, dir_fd=dir_fd)

                with mock.patch.object(
                    stable_fs_module.os,
                    "open",
                    side_effect=swap_before_parent_open,
                ):
                    with self.assertRaisesRegex(ValueError, "parent changed"):
                        if name == "gaze":
                            source_module.inspect_gaze_archive(parent / source_name)
                        else:
                            source_module.load_video_links(parent / source_name)

    def test_video_row_sha_changes_census_and_sample_provenance(self) -> None:
        self._ensure_media()
        alternate = self.root / "alternate.mp4"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "color=c=blue:s=640x480:r=24", "-frames:v", "81",
                "-c:v", "mpeg4", "-q:v", "2", "-y", str(alternate),
            ],
            check=True,
        )
        first_inventory = load_video_inventory(
            self._write_inventory(name="inventory-a.json")
        )
        second_inventory = load_video_inventory(
            self._write_inventory(
                self._inventory_data(a_local_path=alternate), name="inventory-c.json"
            )
        )
        before = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=first_inventory,
            expected_sessions=2,
        )
        after = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=second_inventory,
            expected_sessions=2,
        )
        self.assertNotEqual(
            before["source"]["identity"]["video_inventory"]["rows_sha256"],
            after["source"]["identity"]["video_inventory"]["rows_sha256"],
        )
        self.assertEqual(
            after["candidates"][0]["source_provenance"]["source_video_sha256"],
            hashlib.sha256(alternate.read_bytes()).hexdigest(),
        )
        self.assertNotEqual(
            before["candidates"][0]["source_provenance"],
            after["candidates"][0]["source_provenance"],
        )

    def test_local_path_does_not_change_persistent_inventory_identity(self) -> None:
        self._ensure_media()
        relocated = self.root / "relocated.mp4"
        shutil.copyfile(self.root / "A.mp4", relocated)
        first = load_video_inventory(self._write_inventory(name="inventory-a.json"))
        second = load_video_inventory(
            self._write_inventory(
                self._inventory_data(a_local_path=relocated), name="inventory-relocated.json"
            )
        )
        self.assertEqual(first, second)

    def test_inventory_rejects_missing_or_self_reported_media(self) -> None:
        data = self._inventory_data()
        data["videos"][0]["local_path"] = str(self.root / "missing.mp4")
        with self.assertRaisesRegex(ValueError, "local MP4 does not exist"):
            load_video_inventory(self._write_inventory(data, name="missing.json"))

        data = self._inventory_data(sha_a="c" * 64)
        with self.assertRaisesRegex(ValueError, "does not match verified local MP4"):
            load_video_inventory(self._write_inventory(data, name="forged.json"))

    def test_inventory_rejects_middle_corruption_on_full_decode(self) -> None:
        self._ensure_media()
        corrupt = self.root / "corrupt.mp4"
        payload = bytearray((self.root / "A.mp4").read_bytes())
        start = len(payload) // 2
        payload[start : start + min(4096, len(payload) - start)] = b"\xff" * min(
            4096, len(payload) - start
        )
        corrupt.write_bytes(payload)
        data = self._inventory_data(a_local_path=corrupt)
        with self.assertRaisesRegex(ValueError, "ffprobe|full-frame decode"):
            load_video_inventory(self._write_inventory(data, name="corrupt.json"))

    def test_inventory_rejects_atomic_replacement_after_first_hash(self) -> None:
        self._ensure_media()
        replacement = self.root / "replacement.mp4"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "color=c=blue:s=640x480:r=24", "-frames:v", "81",
                "-c:v", "mpeg4", "-q:v", "2", "-y", str(replacement),
            ],
            check=True,
        )
        inventory_path = self._write_inventory(name="atomic.json")
        original_hash = source_module._fd_sha256
        replaced = False

        def hash_then_replace(descriptor: int) -> str:
            nonlocal replaced
            result = original_hash(descriptor)
            if not replaced:
                os.replace(replacement, self.root / "A.mp4")
                replaced = True
            return result

        with mock.patch.object(source_module, "_fd_sha256", hash_then_replace):
            with self.assertRaisesRegex(ValueError, "changed during verification"):
                load_video_inventory(inventory_path)

    def test_inventory_parent_symlink_swap_cannot_change_probed_inode(self) -> None:
        self._ensure_media()
        bad = self.root / "bad"
        good = self.root / "good"
        bad.mkdir()
        good.mkdir()
        (bad / "A.mp4").write_bytes(b"not an mp4\n")
        shutil.copyfile(self.root / "A.mp4", good / "A.mp4")
        current = self.root / "current"
        current.symlink_to(bad, target_is_directory=True)

        def repoint(destination: Path) -> None:
            replacement = self.root / "next-current"
            replacement.symlink_to(destination, target_is_directory=True)
            os.replace(replacement, current)

        def while_pointing_at_good(operation):
            def wrapped(
                path: Path,
                session_id: str,
                *,
                pass_fds: tuple[int, ...] = (),
            ):
                repoint(good)
                try:
                    return operation(path, session_id, pass_fds=pass_fds)
                finally:
                    repoint(bad)

            return wrapped

        original_probe = source_module._probe_video
        original_decode = source_module._decode_video
        inventory = self._write_inventory(
            self._inventory_data(a_local_path=current / "A.mp4"),
            name="parent-swap.json",
        )
        with mock.patch.object(
            source_module,
            "_probe_video",
            while_pointing_at_good(original_probe),
        ), mock.patch.object(
            source_module,
            "_decode_video",
            while_pointing_at_good(original_decode),
        ):
            with self.assertRaisesRegex(ValueError, "ffprobe|full-frame decode"):
                load_video_inventory(inventory)

    def test_inventory_rejects_parent_rename_before_media_open(self) -> None:
        self._ensure_media()
        base = self.root / "media-parent-rename"
        parent = base / "current"
        held = base / "held"
        attacker = base / "attacker"
        parent.mkdir(parents=True)
        attacker.mkdir()
        shutil.copyfile(self.root / "A.mp4", parent / "A.mp4")
        (attacker / "A.mp4").write_bytes(b"attacker replacement\n")
        inventory = self._write_inventory(
            self._inventory_data(a_local_path=parent / "A.mp4"),
            name="parent-rename-before-open.json",
        )
        real_open = os.open
        swapped = False

        def swap_before_parent_open(path, flags, mode=0o777, *, dir_fd=None):
            nonlocal swapped
            if not swapped and dir_fd is None and Path(path) == parent:
                swapped = True
                parent.rename(held)
                parent.symlink_to(attacker, target_is_directory=True)
            return real_open(path, flags, mode, dir_fd=dir_fd)

        with mock.patch.object(
            stable_fs_module.os,
            "open",
            side_effect=swap_before_parent_open,
        ):
            with self.assertRaisesRegex(ValueError, "parent changed"):
                load_video_inventory(inventory)

    def test_inventory_source_url_must_equal_official_link(self) -> None:
        inventory = load_video_inventory(
            self._write_inventory(
                self._inventory_data(
                    a_source_url="https://example.invalid/A.mp4?mirror=1"
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_source_census(
                gaze_archive=self.archive,
                video_links=self.links,
                video_inventory=inventory,
                expected_sessions=2,
            )

    def test_inventory_rejects_noncanonical_media_identity(self) -> None:
        cases = (
            ({"sha_a": "A" * 64}, "lowercase hexadecimal"),
            ({"sha_a": "g" * 64}, "lowercase hexadecimal"),
            ({"width": 641}, "width is not 640"),
            ({"height": 481}, "height is not 480"),
            ({"fps": 30}, "FPS is not 24"),
            (
                {"a_source_url": "https://example.invalid/not-A.mp4"},
                "does not match session_id",
            ),
        )
        for index, (changes, message) in enumerate(cases):
            with self.subTest(changes=changes):
                path = self._write_inventory(
                    self._inventory_data(**changes), name=f"bad-{index}.json"
                )
                with self.assertRaisesRegex(ValueError, message):
                    load_video_inventory(path)

    def test_census_digest_tampering_is_rejected(self) -> None:
        census = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        census["status"] = "PASS"
        path = self.root / "tampered-census.json"
        path.write_text(json.dumps(census), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "census digest mismatch"):
            with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
                plan_generation(path, 1)

    def test_resigned_candidate_semantic_tampering_is_rejected(self) -> None:
        baseline = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=load_video_inventory(self._write_inventory()),
            expected_sessions=2,
        )
        cases = (
            ({"source_id": "A:0:82"}, "source_id"),
            ({"window_end_frame_exclusive": 82}, "window bounds"),
            ({"valid_gaze_frames": 64}, "valid-gaze count"),
            ({"valid_gaze_frames": 66}, "disagrees with session census"),
            (
                {
                    "window_start_frame": 810000,
                    "window_end_frame_exclusive": 810081,
                    "source_id": "A:810000:810081",
                },
                "source frame bound",
            ),
        )
        for index, (changes, message) in enumerate(cases):
            with self.subTest(changes=changes):
                census = copy.deepcopy(baseline)
                census["candidates"][0].update(changes)
                self._resign(census)
                path = self.root / f"resigned-census-{index}.json"
                path.write_text(json.dumps(census), encoding="utf-8")
                with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
                    with self.assertRaisesRegex(ValueError, message):
                        plan_generation(path, 1)

    def test_resigned_candidate_reordering_is_rejected(self) -> None:
        census = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        census["candidates"].reverse()
        for ordinal, candidate in enumerate(census["candidates"]):
            candidate["ordinal"] = ordinal
            candidate["sample_id"] = (
                "Task_431_egocentric_gaze_scanpath_state_reconstruction_"
                f"{ordinal:09d}"
            )
        self._resign(census)
        path = self.root / "reordered-census.json"
        path.write_text(json.dumps(census), encoding="utf-8")
        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            with self.assertRaisesRegex(ValueError, "canonically ordered"):
                plan_generation(path, 1)

    def test_resigned_candidate_omission_is_rejected(self) -> None:
        census = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=load_video_inventory(self._write_inventory()),
            expected_sessions=2,
        )
        census["candidates"].clear()
        census["aggregate"]["eligible_candidates"] = 0
        self._resign(census)
        path = self.root / "omitted-census.json"
        path.write_text(json.dumps(census), encoding="utf-8")
        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            with self.assertRaisesRegex(ValueError, "candidate set"):
                plan_generation(path, None)

    def test_coordinated_resign_remains_blocked_without_independent_trust(self) -> None:
        baseline = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=load_video_inventory(self._write_inventory()),
            expected_sessions=2,
        )
        trusted_baseline_digest = baseline["census_sha256"]
        census = copy.deepcopy(baseline)
        session = next(row for row in census["sessions"] if row["session_id"] == "A")
        session["window_valid_counts"][0] = 64
        session["frames_with_valid_point"] = 64
        session["invalid_point_rows"] = 17
        census["aggregate"]["frames_with_valid_point"] -= 1
        census["aggregate"]["invalid_point_rows"] += 1
        census["candidates"].clear()
        census["aggregate"]["eligible_candidates"] = 0
        self._resign(census)
        path = self.root / "coordinated-resign.json"
        path.write_text(json.dumps(census), encoding="utf-8")
        stale_trust_contract = self._write_trusted_source_contract(
            trusted_baseline_digest,
            name="stale-trust-source-contract.json",
        )

        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            default_plan = plan_generation(path, None)
            with mock.patch.object(
                task_contract_module,
                "SOURCE_CONTRACT_PATH",
                stale_trust_contract,
            ):
                stale_trust_plan = plan_generation(path, None)
        for plan in (default_plan, stale_trust_plan):
            self.assertEqual(plan["status"], "BLOCKED_SOURCE_PREFLIGHT")
            self.assertEqual(plan["selected_sample_ids"], [])
            self.assertFalse(plan["census_trust"]["matches"])

    def test_exact_census_schema_rejects_boolean_integer_counters(self) -> None:
        baseline = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        cases = (
            ("ordinal", lambda value: value["candidates"][0].__setitem__("ordinal", False)),
            (
                "aggregate",
                lambda value: value["aggregate"].__setitem__("malformed_rows", False),
            ),
        )
        for name, mutate in cases:
            census = copy.deepcopy(baseline)
            mutate(census)
            self._resign(census)
            path = self.root / f"boolean-{name}.json"
            path.write_text(json.dumps(census), encoding="utf-8")
            with self.subTest(name=name), mock.patch.object(
                config,
                "EXPECTED_SESSIONS",
                2,
            ):
                with self.assertRaisesRegex(ValueError, "integer"):
                    plan_generation(path, None)

    def test_census_rejects_negative_duplicate_and_impossible_maximum(self) -> None:
        baseline = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        negative = copy.deepcopy(baseline)
        session = negative["sessions"][0]
        session["source_rows"] -= 1
        session["duplicate_observations"] = -1
        state = next(iter(session["state_rows"]))
        session["state_rows"][state] -= 1
        negative["aggregate"]["source_rows"] -= 1
        negative["aggregate"]["state_rows"][state] -= 1
        self._resign(negative)

        impossible_maximum = copy.deepcopy(baseline)
        impossible_maximum["sessions"][0]["maximum_observations_per_frame"] = 2
        self._resign(impossible_maximum)

        for name, census in (
            ("negative-duplicate", negative),
            ("impossible-maximum", impossible_maximum),
        ):
            path = self.root / f"{name}.json"
            path.write_text(json.dumps(census), encoding="utf-8")
            with self.subTest(name=name), mock.patch.object(
                config,
                "EXPECTED_SESSIONS",
                2,
            ):
                with self.assertRaisesRegex(ValueError, "inconsistent census session"):
                    plan_generation(path, None)

    def test_census_output_is_create_only_and_failures_remain_untrusted(self) -> None:
        output = self.root / "census-output.json"
        redirected = self.root / "must-not-exist.json"
        output.symlink_to(redirected)
        with self.assertRaisesRegex(FileExistsError, "existing census entry"):
            _write_create_only(output, {"proof": "must not replace symlink"})
        self.assertTrue(output.is_symlink())
        self.assertFalse(redirected.exists())

        output.unlink()
        real_open = os.open
        raced = False

        def concurrent_create(path, flags, mode=0o777, *, dir_fd=None):
            nonlocal raced
            if not raced and path == output.name and dir_fd is not None:
                raced = True
                foreign = real_open(
                    path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=dir_fd,
                )
                try:
                    os.write(foreign, b"foreign concurrent output\n")
                finally:
                    os.close(foreign)
            return real_open(path, flags, mode, dir_fd=dir_fd)

        with mock.patch(
            "scripts.source_census.os.open",
            side_effect=concurrent_create,
        ):
            with self.assertRaises(FileExistsError):
                _write_create_only(output, {"proof": "must not overwrite race"})
        self.assertEqual(output.read_bytes(), b"foreign concurrent output\n")

        output.unlink()
        with mock.patch(
            "scripts.source_census._write_descriptor",
            side_effect=KeyboardInterrupt("injected write interrupt"),
        ):
            with self.assertRaises(KeyboardInterrupt):
                _write_create_only(output, {"proof": "interrupted"})
        self.assertTrue(output.is_file())
        self.assertEqual(output.stat().st_size, 0)
        output.unlink()

        _write_create_only(output, {"proof": "published"})
        with self.assertRaisesRegex(FileExistsError, "existing census entry"):
            _write_create_only(output, {"proof": "replacement"})
        self.assertEqual(
            json.loads(output.read_text(encoding="utf-8")),
            {"proof": "published"},
        )

    def test_census_output_rejects_parent_rename_without_touching_attacker(self) -> None:
        base = self.root / "output-parent-rename"
        parent = base / "current"
        held = base / "held"
        attacker = base / "attacker"
        parent.mkdir(parents=True)
        attacker.mkdir()
        output = parent / "census.json"
        real_write = source_census_module._write_descriptor
        swapped = False

        def swap_parent_before_write(descriptor: int, value: bytes) -> None:
            nonlocal swapped
            if not swapped:
                swapped = True
                parent.rename(held)
                parent.symlink_to(attacker, target_is_directory=True)
            real_write(descriptor, value)

        with mock.patch(
            "scripts.source_census._write_descriptor",
            side_effect=swap_parent_before_write,
        ):
            with self.assertRaisesRegex(ValueError, "parent changed"):
                _write_create_only(output, {"intended": True})
        self.assertEqual(
            json.loads((held / "census.json").read_text(encoding="utf-8")),
            {"intended": True},
        )
        self.assertFalse((attacker / "census.json").exists())

    def test_census_failure_never_unlinks_a_foreign_replacement(self) -> None:
        output = self.root / "replacement-race.json"
        foreign = self.root / "foreign.json"
        foreign_payload = b'{"foreign":"must survive"}\n'
        foreign.write_bytes(foreign_payload)
        real_write = source_census_module._write_descriptor

        def replace_during_write(descriptor: int, value: bytes) -> None:
            real_write(descriptor, value)
            os.replace(foreign, output)

        with mock.patch(
            "scripts.source_census._write_descriptor",
            side_effect=replace_during_write,
        ):
            with self.assertRaisesRegex(ValueError, "entry changed"):
                _write_create_only(output, {"owned": "must not delete foreign"})
        self.assertEqual(output.read_bytes(), foreign_payload)

    def test_resigned_path_or_negative_bytes_injection_is_rejected(self) -> None:
        baseline = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            video_inventory=load_video_inventory(self._write_inventory()),
            expected_sessions=2,
        )
        cases = (
            ("path", "missing or forbidden fields"),
            ("negative-bytes", "bytes.*invalid"),
        )
        for index, (case, message) in enumerate(cases):
            census = copy.deepcopy(baseline)
            row = census["source"]["identity"]["video_inventory"]["rows"][0]
            if case == "path":
                row["local_path"] = "/secret/host/path.mp4"
            else:
                row["bytes"] = -1
            self._resign_all_source_identities(census)
            path = self.root / f"injected-{index}.json"
            path.write_text(json.dumps(census), encoding="utf-8")
            with self.subTest(case=case):
                with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
                    with self.assertRaisesRegex(ValueError, message):
                        plan_generation(path, 1)

    def test_resigned_impossible_tail_or_aggregate_is_rejected(self) -> None:
        baseline = build_source_census(
            gaze_archive=self.archive,
            video_links=self.links,
            expected_sessions=2,
        )
        tail = copy.deepcopy(baseline)
        tail["sessions"][0]["frames_with_valid_point"] += 1
        tail["aggregate"]["frames_with_valid_point"] += 1
        self._resign(tail)
        tail_path = self.root / "tail.json"
        tail_path.write_text(json.dumps(tail), encoding="utf-8")
        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            with self.assertRaisesRegex(ValueError, "tail capacity"):
                plan_generation(tail_path, 1)

        aggregate = copy.deepcopy(baseline)
        aggregate["aggregate"]["source_rows"] += 1
        self._resign(aggregate)
        aggregate_path = self.root / "aggregate.json"
        aggregate_path.write_text(json.dumps(aggregate), encoding="utf-8")
        with mock.patch.object(config, "EXPECTED_SESSIONS", 2):
            with self.assertRaisesRegex(ValueError, "aggregate source_rows"):
                plan_generation(aggregate_path, 1)

    def test_pairing_mismatch_fails_closed(self) -> None:
        self.links.write_text("https://example.invalid/A.mp4\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected 2 sessions"):
            build_source_census(
                gaze_archive=self.archive,
                video_links=self.links,
                expected_sessions=2,
            )

    def test_nonpositive_first_n_fails(self) -> None:
        for value in (0, True):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError,
                "integer|at least 1",
            ):
                plan_generation(None, value)

    def test_committed_source_contract_binds_reviewed_census(self) -> None:
        contract = json.loads(
            (ROOT / "manifests" / "source_contract_v2.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(contract["source_status"], "PASS")
        self.assertEqual(contract["trusted_census_sha256"],
                         "d94a9e1f166b2bc8fe95a6c980c97a1094c8acfca8d179b46e75d2b7df5cf1d9")
        self.assertEqual(contract["source_review"]["raw_objects"], 89)
        self.assertFalse(contract["source_review"]["candidate_count_is_final_count"])

    def test_pass_source_contract_rejects_empty_trust_anchor(self) -> None:
        for index, trusted in enumerate((None, "")):
            contract = self.root / f"empty-trust-{index}.json"
            contract.write_text(
                json.dumps(
                    {
                        "schema_version": "task431-source-contract/2",
                        "source_status": "PASS",
                        "trusted_census_sha256": trusted,
                    }
                ),
                encoding="utf-8",
            )
            with self.subTest(trusted=trusted), mock.patch.object(
                task_contract_module,
                "SOURCE_CONTRACT_PATH",
                contract,
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    task_contract_module._committed_census_trust()


if __name__ == "__main__":
    unittest.main()
