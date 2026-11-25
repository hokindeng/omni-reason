from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.cache import (  # noqa: E402
    SOURCE_CACHE_DISABLED,
    SOURCE_CACHE_REQUIRED,
    load_source_cache_entry,
    publish_source_cache_entry,
)
from src.pipeline.mapping import (  # noqa: E402
    CandidateRejected,
    map_frames,
    sparse_view_count,
)
from src.pipeline.media import download_video, probe_decoded_video  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    SceneNovelViewPipeline,
    sample_id_for_ordinal,
)
from src.pipeline.ledger import CandidateLedger  # noqa: E402
from src.pipeline.screening import (  # noqa: E402
    SENSITIVE_CONTENT_ENFORCED,
    SENSITIVE_CONTENT_IGNORED,
    IntervalScreener,
)
from src.pipeline.source import SourceCandidate  # noqa: E402
from src.pipeline.store import create_store  # noqa: E402


def candidate(video_id: str = "exact_video-id") -> SourceCandidate:
    return SourceCandidate(
        ordinal=1,
        clip_id="train/cache-contract-test",
        member_name="RealEstate10K/train/cache-contract-test.txt",
        youtube_url=f"https://www.youtube.com/watch?v={video_id}",
        video_id=video_id,
        timestamps_us=tuple(range(0, 3_000_001, 100_000)),
    )


class ExistingArchive:
    @staticmethod
    def member_names() -> list[str]:
        return [candidate().member_name]

    @staticmethod
    def parse_candidate(member_name: str, ordinal: int) -> SourceCandidate:
        if member_name != candidate().member_name or ordinal != 1:
            raise AssertionError("unexpected synthetic candidate")
        return candidate()


class ExistingStore:
    def __init__(self, metadata: dict, root: Path) -> None:
        self.metadata = metadata
        self.root = root

    def materialize_existing(self, sample_id: str, destination: Path) -> bool:
        destination.mkdir(parents=True)
        (destination / "metadata.json").write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )
        return True

    def location(self, sample_id: str) -> str:
        return str(self.root / sample_id)

    def publish(self, sample_directory: Path) -> str:
        raise AssertionError("resume test must not publish")


class SourceCacheTest(unittest.TestCase):
    def test_publish_and_load_exact_full_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "retrieved.mp4"
            source.write_bytes(b"exact full source bytes")
            cached = publish_source_cache_entry(
                root / "cache",
                candidate(),
                source,
                resolved_video_id=candidate().video_id,
                format_id="test-format",
            )
            loaded = load_source_cache_entry(root / "cache", candidate())
            self.assertEqual(cached, loaded)
            self.assertEqual(loaded.path.read_bytes(), source.read_bytes())
            manifest = json.loads(
                (loaded.path.parent / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["full_source_video"])

    def test_required_cache_hit_does_not_retrieve(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "retrieved.mp4"
            source.write_bytes(b"cache hit")
            cached = publish_source_cache_entry(
                root / "cache",
                candidate(),
                source,
                resolved_video_id=candidate().video_id,
                format_id="test-format",
            )
            selected = download_video(
                candidate(),
                root / "unused-work",
                source_cache_root=root / "cache",
                source_cache_policy=SOURCE_CACHE_REQUIRED,
            )
            self.assertEqual(selected, cached.path)
            self.assertFalse((root / "unused-work").exists())

    def test_missing_or_tampered_cache_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(CandidateRejected) as missing:
                load_source_cache_entry(root / "cache", candidate())
            self.assertEqual(missing.exception.reason_codes, ("source_unavailable",))

            source = root / "retrieved.mp4"
            source.write_bytes(b"original")
            cached = publish_source_cache_entry(
                root / "cache",
                candidate(),
                source,
                resolved_video_id=candidate().video_id,
                format_id="test-format",
            )
            cached.path.write_bytes(b"tampered")
            with self.assertRaises(CandidateRejected) as tampered:
                load_source_cache_entry(root / "cache", candidate())
            self.assertEqual(tampered.exception.reason_codes, ("source_unavailable",))

    def test_manifest_identity_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "retrieved.mp4"
            source.write_bytes(b"identity")
            cached = publish_source_cache_entry(
                root / "cache",
                candidate(),
                source,
                resolved_video_id=candidate().video_id,
                format_id="test-format",
            )
            manifest_path = cached.path.parent / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["resolved_video_id"] = "different-id"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(CandidateRejected) as mismatch:
                load_source_cache_entry(root / "cache", candidate())
            self.assertEqual(mismatch.exception.reason_codes, ("source_id_mismatch",))

    def test_existing_cache_entry_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.mp4"
            second = root / "second.mp4"
            first.write_bytes(b"first immutable source")
            second.write_bytes(b"different replacement")
            cached = publish_source_cache_entry(
                root / "cache",
                candidate(),
                first,
                resolved_video_id=candidate().video_id,
                format_id="first-format",
            )
            repeated = publish_source_cache_entry(
                root / "cache",
                candidate(),
                second,
                resolved_video_id=candidate().video_id,
                format_id="second-format",
            )
            self.assertEqual(cached, repeated)
            self.assertEqual(repeated.path.read_bytes(), first.read_bytes())

    def test_cache_policy_configuration_is_explicit(self) -> None:
        with self.assertRaises(ValueError):
            SceneNovelViewPipeline(
                source_cache_root=Path("/tmp/cache"),
                source_cache_policy=SOURCE_CACHE_DISABLED,
            )
        with self.assertRaises(ValueError):
            SceneNovelViewPipeline(source_cache_policy=SOURCE_CACHE_REQUIRED)

    @staticmethod
    def _existing_metadata(
        policy: str,
        *,
        binding: dict | None = None,
        human_screening_performed: bool | None = None,
    ) -> dict:
        if human_screening_performed is None:
            human_screening_performed = policy == SENSITIVE_CONTENT_ENFORCED
        screening = {
            "automated_detector_binding": binding or {},
            "sensitive_content_policy": policy,
            "human_screening_performed": human_screening_performed,
            "residual_human_review": (
                "pass"
                if policy == SENSITIVE_CONTENT_ENFORCED
                else "not_performed_leader_override"
            ),
        }
        if policy == SENSITIVE_CONTENT_ENFORCED:
            screening["reviewed_frame_count"] = 31
        return {
            "source": {"sample_id": candidate().clip_id},
            "optional": {
                "candidate_interval_decoded_indices": [0, 30],
                "screening": screening,
            },
        }

    @mock.patch("src.pipeline.pipeline.validate_task16_sample")
    def test_resume_rejects_waiver_sample_in_enforced_mode(
        self, _validate: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pipeline = SceneNovelViewPipeline(
                IntervalScreener(sensitive_content_policy=SENSITIVE_CONTENT_ENFORCED)
            )
            store = ExistingStore(
                self._existing_metadata(SENSITIVE_CONTENT_IGNORED),
                root / "output",
            )
            with self.assertRaisesRegex(
                ValueError,
                "screening policy does not match active policy",
            ):
                pipeline.generate(
                    ExistingArchive(),
                    store,
                    num_samples=1,
                    candidate_indices=None,
                    human_screening_ledger=root / "human.json",
                    ledger=CandidateLedger(root / "ledger.json"),
                )

    @mock.patch("src.pipeline.pipeline.validate_task16_sample")
    def test_resume_rejects_enforced_sample_in_waiver_mode(
        self, _validate: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pipeline = SceneNovelViewPipeline(
                IntervalScreener(sensitive_content_policy=SENSITIVE_CONTENT_IGNORED)
            )
            store = ExistingStore(
                self._existing_metadata(SENSITIVE_CONTENT_ENFORCED),
                root / "output",
            )
            with self.assertRaisesRegex(
                ValueError,
                "screening policy does not match active policy",
            ):
                pipeline.generate(
                    ExistingArchive(),
                    store,
                    num_samples=1,
                    candidate_indices=None,
                    human_screening_ledger=None,
                    ledger=CandidateLedger(root / "ledger.json"),
                )

    @mock.patch("src.pipeline.pipeline.validate_task16_sample")
    def test_resume_enforced_requires_current_human_ledger(
        self, _validate: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pipeline = SceneNovelViewPipeline(
                IntervalScreener(sensitive_content_policy=SENSITIVE_CONTENT_ENFORCED)
            )
            store = ExistingStore(
                self._existing_metadata(SENSITIVE_CONTENT_ENFORCED),
                root / "output",
            )
            with self.assertRaisesRegex(
                ValueError,
                "human screening ledger is required to resume enforced samples",
            ):
                pipeline.generate(
                    ExistingArchive(),
                    store,
                    num_samples=1,
                    candidate_indices=None,
                    human_screening_ledger=None,
                    ledger=CandidateLedger(root / "ledger.json"),
                )

    @mock.patch("src.pipeline.pipeline.validate_task16_sample")
    @mock.patch("src.pipeline.pipeline.load_human_screening")
    def test_resume_accepts_exact_enforced_policy_and_current_ledger(
        self,
        load_human: mock.Mock,
        _validate: mock.Mock,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binding = {"detector": "exact-active-binding"}
            screener = mock.Mock()
            screener.sensitive_content_policy = SENSITIVE_CONTENT_ENFORCED
            screener.detector_binding.return_value = binding
            load_human.return_value = {"reviewed_frame_count": 31}
            pipeline = SceneNovelViewPipeline(screener)
            store = ExistingStore(
                self._existing_metadata(
                    SENSITIVE_CONTENT_ENFORCED,
                    binding=binding,
                ),
                root / "output",
            )
            human_ledger = root / "human.json"
            outputs = pipeline.generate(
                ExistingArchive(),
                store,
                num_samples=1,
                candidate_indices=None,
                human_screening_ledger=human_ledger,
                ledger=CandidateLedger(root / "ledger.json"),
            )
            self.assertEqual(outputs, [store.location(sample_id_for_ordinal(1))])
            load_human.assert_called_once_with(
                human_ledger,
                candidate(),
                first_index=0,
                last_index=30,
            )

    @mock.patch("src.pipeline.pipeline.validate_task16_sample")
    def test_resume_rejects_invalid_waiver_audit_markers(
        self, _validate: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pipeline = SceneNovelViewPipeline(
                IntervalScreener(sensitive_content_policy=SENSITIVE_CONTENT_IGNORED)
            )
            store = ExistingStore(
                self._existing_metadata(
                    SENSITIVE_CONTENT_IGNORED,
                    human_screening_performed=True,
                ),
                root / "output",
            )
            with self.assertRaisesRegex(
                ValueError,
                "leader-waiver audit markers are invalid",
            ):
                pipeline.generate(
                    ExistingArchive(),
                    store,
                    num_samples=1,
                    candidate_indices=None,
                    human_screening_ledger=None,
                    ledger=CandidateLedger(root / "ledger.json"),
                )

    @mock.patch("src.pipeline.pipeline.validate_task16_sample")
    def test_resume_accepts_exact_matching_waiver_audit(
        self, _validate: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            screener = IntervalScreener(
                sensitive_content_policy=SENSITIVE_CONTENT_IGNORED
            )
            pipeline = SceneNovelViewPipeline(screener)
            store = ExistingStore(
                self._existing_metadata(
                    SENSITIVE_CONTENT_IGNORED,
                    binding=screener.detector_binding(),
                ),
                root / "output",
            )
            outputs = pipeline.generate(
                ExistingArchive(),
                store,
                num_samples=1,
                candidate_indices=None,
                human_screening_ledger=None,
                ledger=CandidateLedger(root / "ledger.json"),
            )
            self.assertEqual(outputs, [store.location(sample_id_for_ordinal(1))])

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "ffmpeg and ffprobe are required",
    )
    def test_cached_full_source_preserves_pts_and_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "synthetic.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x120:rate=10",
                    "-t",
                    "3.1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                check=True,
            )
            original = probe_decoded_video(source)
            cached = publish_source_cache_entry(
                root / "cache",
                candidate(),
                source,
                resolved_video_id=candidate().video_id,
                format_id="synthetic-h264",
            )
            loaded = probe_decoded_video(cached.path)
            self.assertEqual(original.pts_us, loaded.pts_us)
            expected_n_sparse = sparse_view_count(candidate().clip_id)
            expected = map_frames(
                candidate().timestamps_us, original.pts_us, expected_n_sparse
            )
            actual = map_frames(
                candidate().timestamps_us, loaded.pts_us, expected_n_sparse
            )
            self.assertEqual(expected, actual)
            pipeline = SceneNovelViewPipeline(
                source_cache_root=root / "cache",
                source_cache_policy=SOURCE_CACHE_REQUIRED,
            )
            n_sparse, pipeline_mapping, interval_frames = pipeline._decode_and_map(
                candidate(), root / "pipeline-work"
            )
            self.assertEqual(n_sparse, expected_n_sparse)
            self.assertEqual(pipeline_mapping, expected)
            self.assertEqual(len(interval_frames), 31)

            class SyntheticArchive:
                @staticmethod
                def member_names() -> list[str]:
                    return [candidate().member_name]

                @staticmethod
                def parse_candidate(member_name: str, ordinal: int) -> SourceCandidate:
                    self.assertEqual(member_name, candidate().member_name)
                    self.assertEqual(ordinal, 1)
                    return candidate()

            generation_pipeline = SceneNovelViewPipeline(
                IntervalScreener(sensitive_content_policy=SENSITIVE_CONTENT_IGNORED),
                source_cache_root=root / "cache",
                source_cache_policy=SOURCE_CACHE_REQUIRED,
            )
            outputs = generation_pipeline.generate(
                SyntheticArchive(),
                create_store(str(root / "output")),
                num_samples=1,
                candidate_indices=None,
                human_screening_ledger=None,
                ledger=CandidateLedger(root / "ledger.json"),
            )
            self.assertEqual(len(outputs), 1)
            self.assertEqual(
                {path.name for path in Path(outputs[0]).iterdir()},
                {
                    "input_video.mp4",
                    "prompt.txt",
                    "target_video.mp4",
                    "metadata.json",
                },
            )


if __name__ == "__main__":
    unittest.main()
