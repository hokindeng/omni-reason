"""Local regression tests for the Task 40 generator and verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.pipeline.pipeline import (
    CONSTRUCTION_PROMPT,
    GENERIC_PROMPT,
    candidate_rows,
    encode_window,
    endpoint_ssim,
    fingerprint,
    generate,
    load_candidate_plan,
    prompt_for_row,
    sample_id,
    source_endpoint_ssim,
    uniform_capped_starts,
    verify_sample,
    verify_tree,
)


class PipelineTest(unittest.TestCase):
    def test_versioned_construction_policy_matches_continuous_ledger(self) -> None:
        task_root = Path(__file__).resolve().parents[1]
        policy = json.loads(
            (
                task_root
                / "verification"
                / "2026-07-26_task40-construction-prompt-policy.json"
            ).read_text(encoding="utf-8")
        )
        ledger_ids = {
            row["video_id"]
            for row in map(
                json.loads,
                (
                    task_root
                    / "verification"
                    / "2026-07-25_task40-shot-continuity-v3-ledger.jsonl"
                ).read_text(encoding="utf-8").splitlines(),
            )
            if row["final_temporal_class"] == "continuous"
        }
        self.assertEqual(len(policy["entries"]), 38)
        self.assertTrue(set(policy["entries"]).issubset(ledger_ids))
        self.assertEqual(
            sum(entry["disposition"] == "exclude" for entry in policy["entries"].values()),
            6,
        )

    def test_construction_prompt_and_fail_closed_exclusion(self) -> None:
        policy = {
            "build": {"disposition": "prompt", "end_state": "a completed stone castle"},
            "ambiguous": {"disposition": "exclude", "exclusion_reason": "no authoritative end state"},
        }
        prompt, record = prompt_for_row({"video_id": "build"}, policy)
        self.assertEqual(
            prompt,
            "Continue this same construction time-lapse through the immediately following stage "
            "toward a completed stone castle.",
        )
        self.assertEqual(record["kind"], "source_grounded_construction_next_stage")
        self.assertEqual(record["authoritative_source_end_state"], "a completed stone castle")
        self.assertIsNone(prompt_for_row({"video_id": "ambiguous"}, policy))
        self.assertEqual(prompt_for_row({"video_id": "flower"}, policy)[0], GENERIC_PROMPT)

    def test_stride_81_uniform_cap(self) -> None:
        self.assertEqual(uniform_capped_starts(162), [0])
        self.assertEqual(uniform_capped_starts(243), [0, 81])
        starts = uniform_capped_starts(8098)
        self.assertEqual(len(starts), 8)
        self.assertEqual(starts[0], 0)
        self.assertLessEqual(starts[-1], 8098 - 162)
        self.assertTrue(all(start % 81 == 0 for start in starts))

    def test_owner_remediated_plan_covers_resume_divergence(self) -> None:
        task_root = Path(__file__).resolve().parents[1]
        plan = load_candidate_plan(
            task_root / "verification" / "2026-07-30_task40-candidate-disposition-plan-v2.json",
            task_root / "verification" / "2026-07-25_task40-shot-continuity-v3-ledger.jsonl",
            task_root / "verification" / "2026-07-26_task40-construction-prompt-policy.json",
        )
        self.assertEqual(
            plan["summary"],
            {
                "candidate_count": 1082,
                "accepted_count": 962,
                "source_disposition_count": 219,
                "disposition_counts": {
                    "accepted": 962,
                    "rejected_encoded_ssim": 1,
                    "rejected_owner_media": 1,
                    "rejected_source_ssim": 118,
                },
            },
        )
        encoded_rejections = [
            entry for entry in plan["candidates"]
            if entry["disposition"] == "rejected_encoded_ssim"
        ]
        self.assertEqual(len(encoded_rejections), 1)
        self.assertEqual(encoded_rejections[0]["candidate_ordinal"], 701)
        self.assertEqual(encoded_rejections[0]["video_id"], "_cX0ITDrK4Y_0001")
        self.assertEqual(encoded_rejections[0]["start_frame"], 7857)
        accepted = [
            entry for entry in plan["candidates"] if entry["disposition"] == "accepted"
        ]
        self.assertEqual(accepted[615]["sample_id"], sample_id(615))
        self.assertEqual(accepted[616]["sample_id"], sample_id(616))
        self.assertEqual(accepted[617]["sample_id"], sample_id(617))
        self.assertEqual(accepted[615]["video_id"], "_cX0ITDrK4Y_0001")
        self.assertEqual(accepted[616]["video_id"], "_prvs8c0XPo_0001")
        self.assertEqual(accepted[617]["video_id"], "_prvs8c0XPo_0001")
        self.assertEqual(accepted[0]["sample_id"], sample_id(0))
        self.assertEqual(accepted[-1]["sample_id"], sample_id(961))

    def test_gate_b_owner_fail_remediation_subset(self) -> None:
        task_root = Path(__file__).resolve().parents[1]
        remediation = json.loads(
            (
                task_root
                / "verification"
                / "2026-07-30_task40-gate-b-owner-fail-remediation-v1.json"
            ).read_text(encoding="utf-8")
        )
        plan = load_candidate_plan(
            task_root / "verification" / "2026-07-30_task40-candidate-disposition-plan-v2.json",
            task_root / "verification" / "2026-07-25_task40-shot-continuity-v3-ledger.jsonl",
            task_root / "verification" / "2026-07-26_task40-construction-prompt-policy.json",
        )
        accepted_ids = {
            entry["sample_id"]
            for entry in plan["candidates"]
            if entry["disposition"] == "accepted"
        }
        selected = remediation["replacement_review_subset"]
        owner_rejections = [
            entry for entry in plan["candidates"]
            if entry["disposition"] == "rejected_owner_media"
        ]
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(set(selected)), 8)
        self.assertTrue(set(selected).issubset(accepted_ids))
        self.assertEqual(len(owner_rejections), 1)
        self.assertEqual(owner_rejections[0]["candidate_ordinal"], 0)
        self.assertIsNone(owner_rejections[0]["sample_id"])
        self.assertEqual(
            remediation["dispositions"][0]["disposition"],
            "exclude_from_candidate_plan",
        )

    def test_candidate_plan_fails_closed_on_plan_or_input_mismatch(self) -> None:
        task_root = Path(__file__).resolve().parents[1]
        plan = task_root / "verification" / "2026-07-30_task40-candidate-disposition-plan-v2.json"
        ledger = task_root / "verification" / "2026-07-25_task40-shot-continuity-v3-ledger.jsonl"
        policy = (
            task_root
            / "verification"
            / "2026-07-26_task40-construction-prompt-policy.json"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tampered_plan = root / "plan.json"
            tampered_plan.write_bytes(plan.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "candidate plan SHA-256 mismatch"):
                load_candidate_plan(tampered_plan, ledger, policy)

            tampered_ledger = root / "ledger.jsonl"
            tampered_ledger.write_bytes(ledger.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "candidate plan input identity mismatch"):
                load_candidate_plan(plan, tampered_ledger, policy)

    def test_candidates_include_all_continuous_and_exclude_known_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.jsonl"
            rows = [
                {"raw_key": "z", "final_temporal_class": "continuous"},
                {"raw_key": "a", "final_temporal_class": "continuous"},
                {"raw_key": "b", "final_temporal_class": "uncertain"},
                {"raw_key": "c", "final_temporal_class": "multi_shot_confirmed"},
                {"raw_key": "d", "final_temporal_class": "invalid_other"},
            ]
            ledger.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            self.assertEqual([row["raw_key"] for row in candidate_rows(ledger)], ["a", "z"])

    def test_fingerprint_uses_metadata_1_2_utf8_canonical_json(self) -> None:
        task = {"id": "Task_40", "name": "metamorphic_timelapse_prediction", "modality": "v2v"}
        source = {
            "dataset": "ChronoMagic",
            "split": "train",
            "sample_id": "emoji-source",
            "uri": "s3://__OMNI_TV2V_BUCKET__/raw/🦋.mp4",
        }
        optional = {"cue": "花开"}
        expected = hashlib.sha256(
            json.dumps(
                {"task": task, "source": source, "optional": optional},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(fingerprint(task, source, optional), expected)

    def test_generate_verify_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_root = root / "raw"
            raw_root.mkdir()
            source = raw_root / "source.mp4"
            short_source = raw_root / "a.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=8",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(short_source),
                ],
                check=True,
            )
            ledger = root / "ledger.jsonl"
            rows = [
                {
                    "video_id": "too-short",
                    "raw_key": "raw/task/video_mp4/a.mp4",
                    "etag": "short-etag",
                    "final_temporal_class": "continuous",
                },
                {
                    "video_id": "synthetic",
                    "raw_key": "raw/task/video_mp4/source.mp4",
                    "etag": "synthetic-etag",
                    "final_temporal_class": "continuous",
                    "human_review_status": "pending_stratified_false-negative_audit",
                },
            ]
            ledger.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            policy = root / "construction-policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "schema_version": "task40-construction-prompt-policy/1.0.0",
                        "entries": {},
                    }
                ),
                encoding="utf-8",
            )
            output = root / "output"
            rejection_probe = root / "rejection-probe"
            rejection_probe.mkdir()
            encode_window(source, rejection_probe / "input_video.mp4", 0)
            encode_window(source, rejection_probe / "target_video.mp4", 81)
            plan = {
                "generation_commit": "test-commit",
                "candidates": [
                    {
                        "disposition": "accepted",
                        "raw_key": "raw/task/video_mp4/source.mp4",
                        "video_id": "synthetic",
                        "source_etag": "synthetic-etag",
                        "start_frame": 0,
                        "input_frame_range": [0, 81],
                        "target_frame_range": [81, 162],
                        "source_endpoint_ssim": source_endpoint_ssim(source, 0),
                        "encoded_endpoint_ssim": endpoint_ssim(
                            rejection_probe / "input_video.mp4",
                            rejection_probe / "target_video.mp4",
                        ),
                        "sample_id": sample_id(0),
                    }
                ],
            }
            args = argparse.Namespace(
                ledger=ledger,
                raw_root=raw_root,
                output=output,
                pipeline_commit="0" * 40,
                construction_policy=policy,
                candidate_plan=root / "unused-plan.json",
                num_samples=1,
                sample_ids=None,
                max_output_per_source=8,
            )

            with (
                mock.patch("src.pipeline.pipeline.load_candidate_plan", return_value=plan),
            ):
                generate(args)
            sample = output / sample_id(0)
            original = (sample / "metadata.json").read_bytes()
            with (
                mock.patch("src.pipeline.pipeline.load_candidate_plan", return_value=plan),
            ):
                generate(args)
            self.assertEqual(original, (sample / "metadata.json").read_bytes())
            verify_tree(output)
            metadata_path = sample / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(
                list(metadata),
                ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"],
            )
            self.assertEqual(metadata["sample_id"], "Task_40_metamorphic_timelapse_prediction_000000001")
            self.assertEqual(metadata["source"]["uri"], "s3://__OMNI_TV2V_BUCKET__/raw/task/video_mp4/source.mp4")
            self.assertEqual(metadata["media"]["input"]["file"], "input_video.mp4")
            self.assertIn("num_frames", metadata["media"]["input"])
            self.assertNotIn("frame_count", metadata["media"]["input"])
            self.assertEqual(metadata["media"]["input"]["num_frames"], 81)
            self.assertEqual(metadata["media"]["target"]["num_frames"], 81)
            self.assertEqual(metadata["optional"]["input_frame_range"], [0, 81])
            self.assertEqual(metadata["optional"]["target_frame_range"], [81, 162])

            pseudo = dict(metadata)
            pseudo["sample_id"] = "00000000"
            metadata_path.write_text(json.dumps(pseudo, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sample ID mismatch"):
                verify_sample(sample)

            metadata_path.write_bytes(original)
            reordered = dict(reversed(list(metadata.items())))
            metadata_path.write_text(json.dumps(reordered, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "canonical member order"):
                verify_sample(sample)


if __name__ == "__main__":
    unittest.main()
