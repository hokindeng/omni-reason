from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import (  # noqa: E402
    Candidate,
    build_candidates,
    canonical_sha256,
    sha256_file,
)
from src.pipeline.pipeline import audit_sample, generate_sample  # noqa: E402
from src.pipeline.publish import parse_prefix  # noqa: E402
from src.pipeline.source_inventory import finalize_source_inventory  # noqa: E402
from src.pipeline import video as video_module  # noqa: E402
from src.pipeline.video import (  # noqa: E402
    _parse_ssim_value,
    encode_input,
    probe_video,
    render_score_panel,
)


COMMIT = "1" * 40


def ffmpeg_vfr_arguments() -> list[str]:
    first_line = subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout.splitlines()[0]
    match = re.search(r"ffmpeg version\s+(\d+)", first_line)
    if match is None:
        raise ValueError("cannot determine FFmpeg major version in test")
    return ["-fps_mode", "vfr"] if int(match.group(1)) >= 5 else ["-vsync", "vfr"]


class Task398PipelineTest(unittest.TestCase):
    def test_full_selection_summary_is_exact_10k_scope(self) -> None:
        summary = json.loads(
            (TASK_ROOT / "config/full_selection_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(10_000, summary["candidate_count"])
        self.assertEqual(51, summary["archive_count"])
        for key in (
            "annotation_file_counts",
            "split_counts",
            "archive_counts",
            "mos_decile_counts",
            "resolution_bucket_counts",
        ):
            self.assertEqual(10_000, sum(summary[key].values()), key)

    def test_finalize_source_inventory_is_exact_subset(self) -> None:
        candidates = [
            Candidate(
                index=index + 100,
                annotation_file="labels_train_test.csv",
                annotation_row=index + 2,
                source_name=f"backup/{index}",
                split="train",
                mos_source_text="50",
                mos=50.0,
                displayed_mos="50.0",
                declared_width=160,
                declared_height=120,
                declared_frame_count=20,
            )
            for index in range(9)
        ]
        candidate_digest = "a" * 64
        provisional = {
            "schema_version": "task-398-source-inventory/1",
            "task": {"id": "Task_398"},
            "source_census_sha256": "b" * 64,
            "annotations": [{"name": "labels_train_test.csv"}],
            "sources": [
                {"source_name": candidate.source_name} for candidate in candidates
            ],
        }
        provisional["source_inventory_sha256"] = canonical_sha256(provisional)
        selection = {
            "schema_version": "task-398-gate-b-selection/1",
            "candidate_inventory_sha256": candidate_digest,
            "samples": [
                {"index": index + 100, "source_name": f"backup/{index}"}
                for index in range(8)
            ],
        }
        result = finalize_source_inventory(
            provisional, selection, candidates, candidate_digest
        )
        self.assertEqual(8, len(result["sources"]))
        self.assertNotIn(
            "backup/8", {item["source_name"] for item in result["sources"]}
        )
        self.assertEqual(
            result["source_inventory_sha256"],
            canonical_sha256(
                {key: value for key, value in result.items() if key != "source_inventory_sha256"}
            ),
        )

    def test_validation_prefix_is_exact(self) -> None:
        run_id = "a" * 64
        uri = (
            "s3://__OMNI_TV2V_BUCKET__/validation/"
            "Task_398_perceptual_video_quality_score_visualization/"
            f"runs/{run_id}/gate-b/"
        )
        self.assertEqual(run_id, parse_prefix(uri)[2])
        with self.assertRaises(ValueError):
            parse_prefix(uri.replace("gate-b", "gate-c"))

    def test_annotation_inventory_and_rounding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fields = [
                "name",
                "height",
                "width",
                "mos",
                "frame_number",
                "is_test",
            ]
            rows = [
                {
                    "name": "backup/1",
                    "height": "360",
                    "width": "480",
                    "mos": "64.55",
                    "frame_number": "20",
                    "is_test": "FALSE",
                },
                {
                    "name": "backup/too-small",
                    "height": "240",
                    "width": "132",
                    "mos": "50.81081081",
                    "frame_number": "20",
                    "is_test": "FALSE",
                },
            ]
            for filename in ("labels_train_test.csv", "labels_test_1080p.csv"):
                with (root / filename).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    selected_rows = rows if filename == "labels_train_test.csv" else [rows[0]]
                    for source_row in selected_rows:
                        row = dict(source_row)
                        if filename == "labels_test_1080p.csv":
                            row["name"] = "backup2/2"
                        writer.writerow(row)
            candidates, inventory = build_candidates(root, strict_counts=False)
            self.assertEqual(2, len(candidates))
            self.assertEqual([0, 2], [candidate.index for candidate in candidates])
            self.assertEqual("64.6", candidates[0].displayed_mos)
            self.assertEqual("test-1080p", candidates[1].split)
            self.assertEqual(3, inventory["annotation_row_count"])
            self.assertEqual(1, inventory["excluded_candidate_count"])
            self.assertEqual(
                "score-panel-below-144x45-legibility-floor",
                inventory["excluded_candidates"][0]["exclusion_reason"],
            )
            self.assertEqual(
                (40, 14),
                (
                    inventory["excluded_candidates"][0]["panel_width"],
                    inventory["excluded_candidates"][0]["panel_height"],
                ),
            )
            self.assertEqual(64, len(inventory["candidate_inventory_sha256"]))

    def test_score_panel_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "panel.png"
            record = render_score_panel(
                displayed_mos="37.4",
                mos=37.4137931,
                width=480,
                height=360,
                destination=destination,
            )
            self.assertTrue(destination.is_file())
            x0, _, x1, _ = record["gauge_bbox_xyxy"]
            expected = round(x0 + (x1 - x0) * 37.4137931 / 100)
            self.assertEqual(expected, record["gauge_marker_x"])

    def test_score_panel_has_consistent_relative_size(self) -> None:
        geometries = [
            (480, 360),
            (1280, 720),
            (1920, 1080),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for index, (width, height) in enumerate(geometries):
                record = render_score_panel(
                    displayed_mos="41.1",
                    mos=41.05405405,
                    width=width,
                    height=height,
                    destination=Path(temporary) / f"panel-{index}.png",
                )
                x0, y0, x1, y1 = record["panel_bbox_xyxy"]
                panel_width = x1 - x0
                panel_height = y1 - y0
                self.assertLessEqual(abs(panel_width / width - 0.30), 1 / width)
                self.assertLessEqual(abs(panel_width / panel_height - 3.2), 0.21)
                self.assertEqual(0, panel_width % 2)
                self.assertEqual(0, panel_height % 2)
                self.assertLess(x1, width)
                self.assertLess(y1, height)
            boundary = render_score_panel(
                displayed_mos="41.1",
                mos=41.05405405,
                width=480,
                height=360,
                destination=Path(temporary) / "boundary.png",
            )
            self.assertEqual("compact", boundary["layout"])
            x0, y0, x1, y1 = boundary["panel_bbox_xyxy"]
            self.assertEqual((144, 46), (x1 - x0, y1 - y0))
            with self.assertRaisesRegex(ValueError, "too small"):
                render_score_panel(
                    displayed_mos="50.8",
                    mos=50.81081081,
                    width=404,
                    height=720,
                    destination=Path(temporary) / "excluded.png",
                )

    def test_one_video_plus_non_video_stream_is_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source-with-audio.mp4"
            normalized = root / "normalized.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x120:rate=10:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=1000:sample_rate=8000:duration=1",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(source),
                ],
                check=True,
            )
            source_probe, normalized_probe = encode_input(source, normalized)
            self.assertEqual((160, 120), (source_probe.width, source_probe.height))
            self.assertEqual((160, 120), (normalized_probe.width, normalized_probe.height))
            stream_types = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(normalized),
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            ).stdout.splitlines()
            self.assertEqual(["video"], stream_types)
            self.assertEqual("h264", probe_video(normalized).codec)

    def test_nonzero_source_start_is_normalized_without_losing_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "nonzero-start.mp4"
            normalized = root / "normalized.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x120:rate=30000/1001:duration=1",
                    "-vf",
                    "setpts=PTS+0.066/TB",
                    *ffmpeg_vfr_arguments(),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                check=True,
            )
            source_probe, normalized_probe = encode_input(source, normalized)
            self.assertEqual(source_probe.num_frames, normalized_probe.num_frames)
            start_time = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=start_time",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(normalized),
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            ).stdout.strip()
            self.assertEqual(0.0, float(start_time))

    def test_probe_accepts_one_video_plus_data_stream(self) -> None:
        payload = {
            "streams": [
                {
                    "codec_type": "video",
                    "r_frame_rate": "10/1",
                    "avg_frame_rate": "10/1",
                    "nb_read_frames": "10",
                    "width": 160,
                    "height": 120,
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                },
                {"codec_type": "data", "codec_name": "bin_data"},
            ],
            "format": {"duration": "1.0"},
        }
        completed = subprocess.CompletedProcess(
            args=["ffprobe"],
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )
        with mock.patch.object(video_module, "_run", return_value=completed):
            probe = probe_video("one-video-plus-data.mp4")
        self.assertEqual((160, 120, 10), (probe.width, probe.height, probe.num_frames))

    def test_small_panel_negative_ssim_is_accepted(self) -> None:
        stderr = "[Parsed_ssim_2] SSIM Y:-0.08 U:0.09 V:0.11 All:-0.019192 (-0.08)"
        self.assertEqual(-0.019192, _parse_ssim_value(stderr))

    def test_end_to_end_resume_and_reproduction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw" / "backup"
            raw.mkdir(parents=True)
            source = raw / "7.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=480x360:rate=30000/1001:duration=2",
                    "-vf",
                    (
                        "setpts='if(eq(N,59),(N+3)*1001/30000/TB,"
                        "if(gte(N,30),(N+1)*1001/30000/TB,"
                        "N*1001/30000/TB))'"
                    ),
                    *ffmpeg_vfr_arguments(),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                check=True,
            )
            candidate = Candidate(
                index=7,
                annotation_file="labels_train_test.csv",
                annotation_row=9,
                source_name="backup/7",
                split="train",
                mos_source_text="37.4137931",
                mos=37.4137931,
                displayed_mos="37.4",
                declared_width=480,
                declared_height=360,
                declared_frame_count=60,
            )
            output = root / "output"
            first = generate_sample(
                candidate,
                raw_root=root / "raw",
                output_root=output,
                expected_commit=COMMIT,
            )
            self.assertEqual("generated", first["status"])
            second = generate_sample(
                candidate,
                raw_root=root / "raw",
                output_root=output,
                expected_commit=COMMIT,
            )
            self.assertEqual("verified-existing", second["status"])
            sample = output / candidate.sample_id()
            audit = audit_sample(sample, expected_commit=COMMIT)
            self.assertEqual("valid", audit["status"])
            scoped_audit = subprocess.run(
                [
                    sys.executable,
                    str(TASK_ROOT / "scripts/audit_samples.py"),
                    "--output-root",
                    str(output),
                    "--expected-commit",
                    COMMIT,
                    "--sample-id",
                    candidate.sample_id(),
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            self.assertEqual("PASS", json.loads(scoped_audit.stdout)["status"])
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual("37.4", metadata["optional"]["annotation"]["displayed_mos"])
            self.assertEqual(
                "zero-based-timeline-right-bottom-even-padding-and-h264-normalization",
                metadata["optional"]["normalization"]["operation"],
            )
            self.assertEqual(
                [6, 6, 144, 46],
                metadata["optional"]["pair_audit"]["inside_audit_crop_xywh"],
            )
            reproduction = root / "reproduction"
            generate_sample(
                candidate,
                raw_root=root / "raw",
                output_root=reproduction,
                expected_commit=COMMIT,
            )
            other = reproduction / candidate.sample_id()
            for filename in ("input_video.mp4", "target_video.mp4", "prompt.txt"):
                self.assertEqual(
                    sha256_file(sample / filename),
                    sha256_file(other / filename),
                    filename,
                )


if __name__ == "__main__":
    unittest.main()
