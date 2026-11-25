import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.config import (
    ASSET_REVISION,
    MOTION_DEPENDENCY_REVISION,
    RENDER_REVISION,
    UNIML_REVISION,
    UNIMATE_RENDERER_REVISION,
)
from src.pipeline import generate_one, sha256_file, validate_task_sample
from src.timeline import canonical_windows


class PipelineTests(unittest.TestCase):
    def fixture(self, root, source_frames=30, render_frames=None, output_frames=None,
                window_start=None, extended_frames=None):
        render_frames = source_frames if render_frames is None else render_frames
        extended_frames = source_frames if extended_frames is None else extended_frames
        default_window = (
            canonical_windows(source_frames)[0]
            if source_frames >= 10
            else {
                "frames": source_frames,
                "source_window_start": 0,
                "frame_policy": "complete_source_action",
                "segment_index": 0,
                "segment_count": 1,
            }
        )
        output_frames = default_window["frames"] if output_frames is None else output_frames
        window_start = default_window["source_window_start"] if window_start is None else window_start
        matching = next(
            (item for item in (canonical_windows(source_frames) if source_frames >= 10 else [])
             if item["source_window_start"] == window_start
             and item["frames"] == output_frames),
            default_window,
        )
        source = root / "source"
        source.mkdir()
        for index, name in enumerate(("skeleton", "v000", "v001", "v002", "v003")):
            frames = source_frames if name == "skeleton" else render_frames
            subprocess.run([
                "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                f"testsrc2=size={96 if name == 'skeleton' else 64}x{96 if name == 'skeleton' else 64}:rate=30",
                "-frames:v", str(frames),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source / f"{name}.mp4"),
            ], check=True)
            if name != "skeleton":
                (source / f"{name}.json").write_text(json.dumps({"frame_start": 0, "frame_end": frames - 1, "view": name}))
        if source_frames > 200:
            (source / "source.glb").write_bytes(b"synthetic-test-glb")
            extended = source / "extended"
            extended.mkdir()
            for name in ("v000", "v001", "v002", "v003"):
                subprocess.run([
                    "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=64x64:rate=30", "-frames:v", str(extended_frames),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(extended / f"{name}.mp4"),
                ], check=True)
                (extended / f"{name}.json").write_text(json.dumps({
                    "frame_start": 0, "frame_end": extended_frames - 1, "view": name,
                }))
            (extended / "provenance.json").write_text(json.dumps({
                "source_frames": source_frames,
                "asset_revision": ASSET_REVISION,
                "renderer_revision": UNIMATE_RENDERER_REVISION,
                "motion_dependency_revision": MOTION_DEPENDENCY_REVISION,
                "publisher_prefix_comparison_complete": True,
            }))
        record = {
            "ordinal": 1,
            "clip": "0123456789abcdef0123456789abcdef-Test_Action",
            "asset_id": "0123456789abcdef0123456789abcdef",
            "source_frames": source_frames,
            "frames": output_frames,
            "fps": 30.0,
            "source_window_start": window_start,
            "source_window_end_exclusive": window_start + output_frames,
            "frame_policy": matching["frame_policy"],
            "segment_index": matching["segment_index"],
            "segment_count": matching["segment_count"],
            "category": "bipedal",
            "caption": "An object moves in place.",
            "uniml_video_path": "export/objaverse/videos/00/example.mp4",
            "render_prefix": "glb_render/example",
            "uniml_revision": UNIML_REVISION,
            "render_revision": RENDER_REVISION,
            "asset_revision": ASSET_REVISION,
            "renderer_revision": UNIMATE_RENDERER_REVISION,
            "split": "train",
        }
        prefix = "s3://__OMNI_RV2V_BUCKET__/raw/intake-nine-gateb-20260921/Task_497/test"
        receipts = {}
        for path in (item for item in source.rglob("*") if item.is_file()):
            name = path.relative_to(source).as_posix()
            receipts[name] = {
                "uri": prefix + "/" + name,
                "version_id": "test-version",
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "readback_verified": True,
            }
        return source, record, prefix, receipts

    def test_complete_sample_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(root)
            result = generate_one(record, source, root / "out", "a" * 40, prefix, receipts)
            sample = root / "out" / result["sample_id"]
            metadata = validate_task_sample(sample, "a" * 40)
            self.assertEqual(metadata["media"]["input"]["num_frames"], 30)
            self.assertEqual(metadata["media"]["target"]["num_frames"], 30)
            self.assertEqual(len(metadata["reference"]["assets"]), 3)
            self.assertEqual([item["path"] for item in metadata["reference"]["assets"]],
                             ["reference/back.png", "reference/left.png", "reference/right.png"])
            prompt = (sample / "prompt.txt").read_text()
            self.assertIn("intentionally use different camera viewpoints", prompt)
            self.assertIn("Do not preserve, copy, or imitate the Input camera viewpoint", prompt)
            self.assertIn("front material-render camera (v000)", prompt)
            again = generate_one(record, source, root / "out", "a" * 40, prefix, receipts)
            self.assertEqual(again["status"], "verified-existing")
            with (sample / "target_video.mp4").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Payload changed"):
                validate_task_sample(sample, "a" * 40)

    def test_source_under_ten_frames_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(root, source_frames=9)
            with self.assertRaisesRegex(ValueError, "fewer than 10"):
                generate_one(record, source, root / "out", "a" * 40, prefix, receipts)

    def test_long_source_second_81_frame_segment_is_generated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(
                root, source_frames=211, render_frames=200, window_start=81
            )
            result = generate_one(record, source, root / "out", "a" * 40, prefix, receipts)
            sample = root / "out" / result["sample_id"]
            metadata = validate_task_sample(sample, "a" * 40)
            self.assertEqual(metadata["optional"]["source_frame_count"], 211)
            self.assertEqual(metadata["optional"]["output_frame_count"], 81)
            self.assertEqual(metadata["optional"]["source_window"], {
                "start": 81, "end_exclusive": 162, "frame_count": 81,
            })
            self.assertEqual(metadata["optional"]["segment_index"], 1)
            self.assertEqual(metadata["optional"]["segment_count"], 3)
            self.assertEqual(metadata["media"]["input"]["num_frames"], 81)
            self.assertEqual(metadata["media"]["target"]["num_frames"], 81)

    def test_211_frame_source_final_49_frame_segment_is_generated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(
                root, source_frames=211, render_frames=200, output_frames=49, window_start=162
            )
            result = generate_one(record, source, root / "out", "a" * 40, prefix, receipts)
            metadata = validate_task_sample(root / "out" / result["sample_id"], "a" * 40)
            self.assertEqual(metadata["optional"]["source_window"], {
                "start": 162, "end_exclusive": 211, "frame_count": 49,
            })

    def test_noncanonical_long_source_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(
                root, source_frames=211, render_frames=200
            )
            record["source_window_start"] = 1
            record["source_window_end_exclusive"] = 82
            with self.assertRaisesRegex(ValueError, "not a canonical"):
                generate_one(record, source, root / "out", "a" * 40, prefix, receipts)

    def test_publisher_200_frame_cap_cannot_supply_211_frame_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(
                root, source_frames=211, render_frames=200, extended_frames=200,
                output_frames=49, window_start=162
            )
            with self.assertRaisesRegex(ValueError, "too short"):
                generate_one(record, source, root / "out", "a" * 40, prefix, receipts)

    def test_missing_raw_receipt_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(root)
            del receipts["v003.json"]
            with self.assertRaisesRegex(ValueError, "receipt"):
                generate_one(record, source, root / "out", "a" * 40, prefix, receipts)

    def test_publisher_one_based_inclusive_interval_is_accepted_and_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, record, prefix, receipts = self.fixture(root)
            for view in ("v000", "v001", "v002", "v003"):
                (source / f"{view}.json").write_text(json.dumps({"frame_start": 1, "frame_end": 30, "view": view}))
                item = receipts[f"{view}.json"]
                item.update(sha256=sha256_file(source / f"{view}.json"), bytes=(source / f"{view}.json").stat().st_size)
            result = generate_one(record, source, root / "out", "a" * 40, prefix, receipts)
            metadata = validate_task_sample(root / "out" / result["sample_id"], "a" * 40)
            interval = metadata["optional"]["publisher_camera_intervals"]["v000"]
            self.assertEqual(interval["end_semantics"], "inclusive")
            self.assertEqual(interval["interval_frame_count"], 30)

    def test_long_clip_partition_examples_and_tail_merge(self):
        self.assertEqual(
            [(item["source_window_start"], item["frames"]) for item in canonical_windows(211)],
            [(0, 81), (81, 81), (162, 49)],
        )
        self.assertEqual(
            [(item["source_window_start"], item["frames"]) for item in canonical_windows(201)],
            [(0, 81), (81, 120)],
        )
        self.assertEqual(
            [(item["source_window_start"], item["frames"]) for item in canonical_windows(244)],
            [(0, 81), (81, 81), (162, 82)],
        )

    def test_census_rejects_only_under_ten_and_expands_long_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            (repo / "pipelines").mkdir(parents=True)
            rows = []
            uniml_paths = []
            render_paths = []
            for index, frames in enumerate((9, 10, 200, 211)):
                asset = f"{index + 1:032x}"
                clip = f"{asset}-Action"
                video = f"export/objaverse/videos/{index:02d}/{clip}.mp4"
                rows.append(
                    f"objaverse,{clip},{asset},{frames},30,bipedal,Action {index},{video}"
                )
                uniml_paths.append({"rfilename": video})
                for view in ("v000", "v001", "v002", "v003"):
                    for suffix in ("mp4", "json"):
                        render_paths.append({"rfilename": f"glb_render/{clip}/{view}.{suffix}"})
            clips = root / "clips.csv"
            clips.write_text(
                "dataset,clip,object_type,frames,fps,category,caption,video\n"
                + "\n".join(rows)
                + "\n"
            )
            uniml = root / "uniml.json"
            render = root / "render.json"
            uniml.write_text(json.dumps({"sha": UNIML_REVISION, "siblings": uniml_paths}))
            render.write_text(json.dumps({"sha": RENDER_REVISION, "siblings": render_paths}))
            report = root / "census.json"
            selection = root / "selection.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    str(TASK_ROOT / "scripts" / "prepare_census.py"),
                    "--clips", str(clips),
                    "--uniml-api", str(uniml),
                    "--render-api", str(render),
                    "--repo-root", str(repo),
                    "--out", str(report),
                    "--selection", str(selection),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            census = json.loads(report.read_text())
            selected = [json.loads(line) for line in selection.read_text().splitlines()]
            self.assertEqual(census["rejection_counts"], {"below_10_frames": 1})
            self.assertEqual(census["paired_complete_candidate_actions"], 3)
            self.assertEqual(census["canonical_candidate_units"], 5)
            long_record = next(item for item in selected if item["source_frames"] == 211)
            self.assertEqual(long_record["frame_bin"], ">200-segmented")
            self.assertIn(long_record["frames"], (81, 49))


if __name__ == "__main__":
    unittest.main()
