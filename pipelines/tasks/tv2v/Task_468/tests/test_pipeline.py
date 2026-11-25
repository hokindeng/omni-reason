import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
import warnings
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import compute_sample_fingerprint, validate_metadata
from src.pipeline import config as c, generation as g, rendering as r, source as s


def lines():
    return {name: [{"x": .1, "y": y}, {"x": .9, "y": y}]
            for name, y in (("Side line top", .2), ("Middle line", .5), ("Big rect. left top", .8))}


def label():
    return {"images": [{"image_id": str(i), "file_name": f"{i:06d}.jpg", "width": 1920,
                        "height": 1080, "is_labeled": True, "has_labeled_pitch": True}
                       for i in (1, 2)],
            "annotations": [{"image_id": str(i), "supercategory": "pitch", "lines": lines()} for i in (1, 2)]}


def candidate():
    return {"ordinal": 0, "sample_id": c.sample_id(0), "split": "train", "sequence": "SNGS-001",
            "start_frame": 0, "num_frames": 50, "label_sha256": "a"*64}


def binding():
    return {"uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_468_TEST_FIXTURE/train.zip",
            "version_id": "synthetic-unit-test-only", "archive_sha256": "b"*64,
            "readback_receipt_sha256": "c"*64}


def metadata():
    return g.metadata_for(candidate(), raw_binding=binding(), commit="d"*40,
                          source_frames=[{"frame": i, "sha256": "e"*64} for i in range(50)])


def inventory():
    rows = []
    ordinal = 0
    for split in c.SPLITS:
        for sequence in range(c.SEQUENCE_COUNTS[split]):
            for start in s.WINDOW_STARTS:
                rows.append({**candidate(), "ordinal": ordinal, "sample_id": c.sample_id(ordinal),
                             "split": split, "sequence": f"SNGS-{sequence:03d}", "start_frame": start})
                ordinal += 1
    excluded = [rows[1]]
    rows = [row for row in rows if row["ordinal"] != 1]
    return {"schema": "task468-local-source-inventory/1", "formal_raw_binding": False,
            "render_contract_sha256": r.contract_digest(), "candidate_count": len(rows),
            "counts_by_split": {split: sum(row["split"] == split for row in rows) for split in c.SPLITS},
            "candidates": rows, "exclusions": excluded}


class RenderingTests(unittest.TestCase):
    def test_class_registry_and_prompt(self):
        self.assertEqual(len(r.CLASS_GROUPS), 26)
        self.assertEqual(len(r.COLORS), 6)
        self.assertNotIn("annotat", r.PROMPT.lower())
        for term in ("cyan", "yellow", "magenta", "green", "orange", "purple"):
            self.assertIn(term, r.PROMPT)

    def test_clip_uses_intersection_not_independent_clamp(self):
        result = r.clip_segment((-.5, .1), (.5, .9))
        self.assertAlmostEqual(result[0][0], 0)
        self.assertAlmostEqual(result[0][1], .5)
        self.assertEqual(result[1], (.5, .9))

    def test_offscreen_and_degenerate_are_not_visible(self):
        self.assertIsNone(r.clip_segment((-2, .1), (-1, .9)))
        self.assertIsNone(r.clip_segment((.5, .5), (.5, .5)))
        self.assertEqual(r.clip_segment((-1, .5), (2, .5)), ((0, .5), (1, .5)))

    def test_same_color_named_lines_still_count_separately(self):
        data = {f"Big rect. left {part}": [{"x": .1, "y": y}, {"x": .9, "y": y}]
                for part, y in (("top", .2), ("main", .5), ("bottom", .8))}
        self.assertTrue(r.frame_facts(data)["eligible"])

    def test_malformed_coordinates_and_unknown_classes_fail(self):
        for value in (True, "0.5", float("inf"), float("nan"), None):
            data = lines()
            data["Middle line"][0]["x"] = value
            with self.subTest(value=value), self.assertRaises(r.ContractError):
                r.render_frame(data)
        with self.assertRaises(r.ContractError):
            r.render_frame({"Unknown": [{"x": 0, "y": 0}, {"x": 1, "y": 1}]})

    def test_raster_order_color_and_width(self):
        data = lines()
        with r.render_frame(data) as first, r.render_frame(dict(reversed(list(data.items())))) as second:
            self.assertEqual(first.tobytes(), second.tobytes())
            self.assertEqual(first.getpixel((480, 270)), r.COLORS["halfway"])
            self.assertEqual(first.getpixel((480, 267)), (0, 0, 0))


class SourceTests(unittest.TestCase):
    def test_zero_based_mapping_survives_label_row_reordering(self):
        payload = label()
        payload["images"].reverse()
        table, pitches = s.label_tables(payload, expected_frames=2)
        self.assertEqual(table, {0: "000001.jpg", 1: "000002.jpg"})
        self.assertEqual(set(pitches), {0, 1})

    def test_gap_duplicate_size_and_label_flags_fail(self):
        for key, value in (("file_name", "000003.jpg"), ("file_name", "000001.jpg"),
                           ("image_id", "1"), ("width", 960), ("has_labeled_pitch", False),
                           ("is_labeled", False)):
            payload = label()
            payload["images"][1][key] = value
            with self.subTest(key=key), self.assertRaises(s.SourceError):
                s.label_tables(payload, expected_frames=2)

    def test_path_traversal_and_unknown_pitch_image_fail(self):
        payload = label()
        payload["images"][0]["file_name"] = "../000001.jpg"
        with self.assertRaises(s.SourceError):
            s.label_tables(payload, expected_frames=2)
        payload = label()
        payload["annotations"][0]["image_id"] = "unknown"
        with self.assertRaises(s.SourceError):
            s.label_tables(payload, expected_frames=2)

    def test_duplicate_and_missing_pitch_fail(self):
        for annotations in (label()["annotations"][:1], label()["annotations"] * 2):
            payload = label()
            payload["annotations"] = annotations
            with self.assertRaises(s.SourceError):
                s.label_tables(payload, expected_frames=2)

    def test_duplicate_json_and_nonfinite_fail(self):
        for raw in ('{"x": 1, "x": 2}', '{"x": NaN}', '{"x": Infinity}'):
            with self.assertRaises(s.SourceError):
                s.decode_json(raw)

    def test_ambiguous_jpeg_refused(self):
        index = {"SNGS-001/000001.jpg": None, "SNGS-001/img1/000001.jpg": None}
        with self.assertRaises(s.SourceError):
            s.jpeg_member(index, "SNGS-001", "000001.jpg")
        self.assertEqual(s.jpeg_member({"SNGS-001/img1/000001.jpg": None}, "SNGS-001", "000001.jpg"),
                         "SNGS-001/img1/000001.jpg")

    def test_duplicate_and_unsafe_zip_members_fail(self):
        for names in (["SNGS-001/000001.jpg"]*2, ["../escape"], ["unregistered.file"]):
            buffer = io.BytesIO()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(buffer, "w") as archive:
                    for name in names:
                        archive.writestr(name, b"test")
            buffer.seek(0)
            with zipfile.ZipFile(buffer) as archive, self.assertRaises(s.SourceError):
                s.archive_index(archive)

    def test_archive_hash_and_size_are_checked(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("x", b"fixture")
        raw = buffer.getvalue()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.zip"
            path.write_bytes(raw)
            with s.verified_archive(path, len(raw), hashlib.sha256(raw).hexdigest()) as archive:
                self.assertEqual(archive.read("x"), b"fixture")
            with self.assertRaises(s.SourceError), s.verified_archive(path, len(raw), "0"*64):
                pass

    def test_single_bad_frame_excludes_whole_window_not_sequence(self):
        pitches = {i: lines() for i in range(750)}
        pitches[149] = {}
        accepted, excluded = s.sequence_candidates("train", "SNGS-001", "a"*64, pitches, 0)
        self.assertEqual([row["ordinal"] for row in excluded], [8, 9, 10, 11])
        self.assertEqual(len(accepted), 53)
        self.assertEqual([row["start_frame"] for row in accepted[:4]], [0, 12, 25, 37])
        self.assertEqual(accepted[-1]["start_frame"], 700)
        self.assertEqual(excluded[0]["failing_frames"], [149])

    def test_unknown_geometry_is_error_not_exclusion(self):
        pitches = {i: lines() for i in range(750)}
        pitches[149]["Wrong class"] = [{"x": 0, "y": 0}, {"x": 1, "y": 1}]
        with self.assertRaises(r.ContractError):
            s.sequence_candidates("train", "SNGS-001", "a"*64, pitches, 0)

    def test_ids_and_first_n_preserve_exclusion_gap(self):
        data = inventory()
        self.assertEqual([row["ordinal"] for row in s.select_candidates(data, count=3)], [0, 2, 3])
        self.assertEqual(len(s.select_candidates(data, count=0)), 0)
        self.assertEqual(s.select_candidates(data, ids=[c.sample_id(2)])[0]["ordinal"], 2)

    def test_unknown_reordered_duplicate_selection_fails(self):
        data = inventory()
        for ids in ([c.sample_id(1)], [c.sample_id(2), c.sample_id(0)], [c.sample_id(0)]*2, []):
            with self.subTest(ids=ids), self.assertRaises(s.SourceError):
                s.select_candidates(data, ids=ids)
        for count in (-1, True, 9999):
            with self.assertRaises(s.SourceError):
                s.select_candidates(data, count=count)

    def test_inventory_census_and_order_drift_fail(self):
        for field in ("count", "order", "ordinal", "contract"):
            data = inventory()
            if field == "count":
                data["candidate_count"] -= 1
            elif field == "order":
                data["candidates"].reverse()
            elif field == "ordinal":
                data["candidates"][0]["ordinal"] = 3
            else:
                data["render_contract_sha256"] = "0"*64
            with self.subTest(field=field), self.assertRaises(s.SourceError):
                s.validate_inventory(data)


class FormalSourceBindingTests(unittest.TestCase):
    def fixture(self):
        # These are temporary unit-test records, never actual S3 readback evidence.
        value = {**inventory(), "complete_jpeg_decode": True, "complete_member_hashes": True}
        receipt = {"schema": "task468-raw-readback/1", "status": "EXACT_VERSION_FULL_READBACK_PASS",
                   "objects": [{"split": split, "bytes": c.ARCHIVES[split][0], "sha256": c.ARCHIVES[split][1],
                                "uri": f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_468_TEST_FIXTURE/{split}.zip",
                                "version_id": "synthetic-unit-test-only"} for split in c.SPLITS]}
        return value, receipt

    def load(self, directory, value, receipt, *, stale_manifest=False, stale_receipt=False):
        manifest_path, receipt_path, authority_path = [Path(directory)/name for name in
                                                      ("fixture-inventory.json", "fixture-receipt.json", "fixture-authority.json")]
        manifest_path.write_bytes(s.canonical(value))
        receipt_path.write_bytes(s.canonical(receipt))
        authority_path.write_bytes(s.canonical({
            "schema": "task468-source-authority/1", "status": "SEALED",
            "local_member_inventory_sha256": "0"*64 if stale_manifest else s.hash_file(manifest_path),
            "raw_readback_receipt_sha256": "0"*64 if stale_receipt else s.hash_file(receipt_path),
        }))
        return s.load_formal_source(manifest_path, receipt_path, authority_path)

    def test_committed_digests_bind_exact_receipt_and_inventory(self):
        value, receipt = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            loaded, bindings = self.load(temporary, value, receipt)
            self.assertEqual(loaded, value)
            self.assertEqual(list(bindings), list(c.SPLITS))
            self.assertEqual(bindings["train"]["archive_sha256"], c.ARCHIVES["train"][1])
            for kwargs in ({"stale_manifest": True}, {"stale_receipt": True}):
                with self.subTest(kwargs=kwargs), self.assertRaises(s.SourceError):
                    self.load(temporary, value, receipt, **kwargs)

    def test_incomplete_pixel_or_member_audit_cannot_be_sealed_away(self):
        for field in ("complete_jpeg_decode", "complete_member_hashes"):
            value, receipt = self.fixture()
            value[field] = False
            with tempfile.TemporaryDirectory() as temporary, self.assertRaises(s.SourceError):
                self.load(temporary, value, receipt)

    def test_wrong_archive_version_order_and_shared_uri_fail(self):
        for defect in ("sha", "version", "uri", "order", "shared-uri", "status"):
            value, receipt = self.fixture()
            if defect == "sha":
                receipt["objects"][0]["sha256"] = "0"*64
            elif defect == "version":
                receipt["objects"][0]["version_id"] = "null"
            elif defect == "uri":
                receipt["objects"][0]["uri"] = "file:///tmp/not-raw.zip"
            elif defect == "order":
                receipt["objects"].reverse()
            elif defect == "shared-uri":
                receipt["objects"][1]["uri"] = receipt["objects"][0]["uri"]
            else:
                receipt["status"] = "HEAD_ONLY_NOT_FULL_READBACK"
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary, self.assertRaises(s.SourceError):
                self.load(temporary, value, receipt)

    def test_duplicate_source_window_fails_even_with_valid_ordinal_census(self):
        value = inventory()
        value["exclusions"][0]["start_frame"] = 0
        with self.assertRaises(s.SourceError):
            s.validate_inventory(value)

    def test_window_member_and_label_binding(self):
        payload = {"images": [], "annotations": []}
        frames = []
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for frame in range(750):
                name = f"{frame + 1:06d}.jpg"
                payload["images"].append({"image_id": str(frame), "file_name": name, "width": 1920,
                                          "height": 1080, "is_labeled": True, "has_labeled_pitch": True})
                payload["annotations"].append({"image_id": str(frame), "supercategory": "pitch", "lines": lines()})
                # Member-binding fixture only; JPEG decoding has its own real-codec tests.
                raw = f"synthetic-member-not-jpeg-{frame}".encode()
                member = f"SNGS-001/img1/{name}"
                archive.writestr(member, raw)
                frames.append({"frame": frame, "member": member, "bytes": len(raw),
                               "sha256": hashlib.sha256(raw).hexdigest()})
            raw_label = s.canonical(payload)
            archive.writestr("SNGS-001/Labels-GameState.json", raw_label)
        row = {**candidate(), "label_sha256": hashlib.sha256(raw_label).hexdigest()}
        sequence = {"split": "train", "sequence": "SNGS-001", "label_sha256": row["label_sha256"],
                    "label_member": "SNGS-001/Labels-GameState.json", "frames": frames,
                    "frames_sha256": s.digest(frames)}
        buffer.seek(0)
        with zipfile.ZipFile(buffer) as archive:
            index = s.archive_index(archive)
            raw, geometry, members = s.load_window(archive, index, row, sequence)
            self.assertEqual(len(raw), 50)
            self.assertEqual(geometry, [lines()] * 50)
            self.assertEqual(members, frames[:50])
            for defect in ("label", "frame", "bytes", "digest", "list-digest"):
                changed = copy.deepcopy(sequence)
                if defect == "label":
                    changed["label_sha256"] = "0"*64
                elif defect == "list-digest":
                    changed["frames_sha256"] = "0"*64
                else:
                    field = {"frame": "frame", "bytes": "bytes", "digest": "sha256"}[defect]
                    changed["frames"][0][field] = "0"*64 if field == "sha256" else -1
                    changed["frames_sha256"] = s.digest(changed["frames"])
                with self.subTest(defect=defect), self.assertRaises(s.SourceError):
                    s.load_window(archive, index, row, changed)


class MetadataAndPublicationTests(unittest.TestCase):
    def test_canonical_metadata_and_commit_binding(self):
        value = metadata()
        validate_metadata(value, sample_id=c.sample_id(0), expected_commit="d"*40, require_1_2=True)
        with self.assertRaises(ValueError):
            validate_metadata(value, expected_commit="f"*40, require_1_2=True)

    def test_fingerprint_tracks_logical_source_not_producing_commit(self):
        first = metadata()
        other = copy.deepcopy(first)
        other["pipeline"]["commit"] = "f"*40
        self.assertEqual(compute_sample_fingerprint(first), compute_sample_fingerprint(other))
        other["optional"]["start_frame"] = 50
        self.assertNotEqual(compute_sample_fingerprint(first), compute_sample_fingerprint(other))

    def test_metadata_rejects_invented_file_or_generator_raw_uri(self):
        for uri in ("file:///tmp/x", "generator://Task_468/x", "s3://elsewhere/x",
                    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/x?credential=never"):
            raw = {**binding(), "uri": uri}
            with self.subTest(uri=uri), self.assertRaises(s.SourceError):
                g.metadata_for(candidate(), raw_binding=raw, commit="d"*40,
                               source_frames=[{"frame": i, "sha256": "e"*64} for i in range(50)])

    def test_metadata_rejects_source_frame_reordering(self):
        frames = [{"frame": i, "sha256": "e"*64} for i in range(50)]
        frames[1], frames[2] = frames[2], frames[1]
        with self.assertRaises(s.SourceError):
            g.metadata_for(candidate(), raw_binding=binding(), commit="d"*40, source_frames=frames)

    def test_four_files_and_byte_exact_zero_write_resume(self):
        payloads = {"input_video.mp4": b"SYNTHETIC-PUBLISHER-TEST-INPUT",
                    "target_video.mp4": b"SYNTHETIC-PUBLISHER-TEST-TARGET",
                    "prompt.txt": (r.PROMPT + "\n").encode()}
        with tempfile.TemporaryDirectory() as temporary:
            self.assertEqual(g.publish_payloads(temporary, metadata(), payloads)["status"], "written")
            folder = Path(temporary) / c.sample_id(0)
            before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
            self.assertEqual(set(before), set(c.REQUIRED_FILES))
            self.assertEqual(g.publish_payloads(temporary, metadata(), payloads)["status"], "skipped")
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()})

    def test_conflict_and_partial_output_preserved(self):
        payloads = {"input_video.mp4": b"input", "target_video.mp4": b"target",
                    "prompt.txt": (r.PROMPT + "\n").encode()}
        with tempfile.TemporaryDirectory() as temporary:
            g.publish_payloads(temporary, metadata(), payloads)
            changed = {**payloads, "input_video.mp4": b"wrong"}
            with self.assertRaises(s.SourceError):
                g.publish_payloads(temporary, metadata(), changed)
            self.assertEqual((Path(temporary)/c.sample_id(0)/"input_video.mp4").read_bytes(), b"input")
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / c.sample_id(0)
            folder.mkdir()
            (folder/"input_video.mp4").write_bytes(b"partial")
            with self.assertRaises(s.SourceError):
                g.publish_payloads(temporary, metadata(), payloads)
            self.assertEqual((folder/"input_video.mp4").read_bytes(), b"partial")

    def test_symlink_output_is_not_followed(self):
        payloads = {"input_video.mp4": b"input", "target_video.mp4": b"target",
                    "prompt.txt": (r.PROMPT + "\n").encode()}
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as other:
            (Path(temporary)/c.sample_id(0)).symlink_to(other, target_is_directory=True)
            with self.assertRaises(OSError):
                g.publish_payloads(temporary, metadata(), payloads)
            self.assertEqual(list(Path(other).iterdir()), [])

    def test_formal_cli_does_not_create_output_before_source_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"must-not-exist"
            fixture = Path(temporary)/"unsealed-task"
            (fixture/"scripts").mkdir(parents=True)
            (fixture/"source_manifests").mkdir()
            shutil.copytree(ROOT/"core", fixture/"core")
            shutil.copytree(ROOT/"src", fixture/"src")
            shutil.copyfile(ROOT/"scripts/generate.py", fixture/"scripts/generate.py")
            (fixture/"source_manifests/source_authority.json").write_text(
                json.dumps({"schema": "task468-source-authority/1", "status": "UNSEALED"}))
            result = subprocess.run([sys.executable, "-B", str(fixture/"scripts/generate.py"),
                                     "--manifest", str(Path(temporary)/"unprovided.json"),
                                     "--output-root", str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("UNSEALED", result.stderr)
            self.assertFalse(output.exists())

    def test_reference_metadata_core_is_unchanged(self):
        canonical = ROOT.parents[2]/"reference/metadata_contract/core/base.py"
        self.assertEqual((ROOT/"core/base.py").read_bytes(), canonical.read_bytes())


class RealCodecFixtureTests(unittest.TestCase):
    def test_encode_decode_and_byte_reproduction_on_synthetic_video(self):
        # Codec fixture only. No real source or pretend official Raw receipt.
        frames = []
        try:
            for frame in range(50):
                data = lines()
                data["Middle line"] = [{"x": .2 + frame/1000, "y": .1},
                                       {"x": .2 + frame/1000, "y": .9}]
                frames.append(r.render_frame(data))
            with tempfile.TemporaryDirectory() as temporary:
                first, second = Path(temporary)/"first.mp4", Path(temporary)/"second.mp4"
                g.encode_video(frames, first)
                self.assertEqual(g.validate_video(first, frames)["decoded_frames"], 50)
                g.encode_video(frames, second)
                self.assertEqual(first.read_bytes(), second.read_bytes())
                with self.assertRaises(s.SourceError):
                    g.validate_video(first, list(reversed(frames)))
        finally:
            for frame in frames:
                frame.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
