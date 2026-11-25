from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.census import (  # noqa: E402
    analyze_members,
    current_style_archives,
    distribution,
    prompt_family,
    validate_candidate_prompt,
)
from src.config import RAW_PREFIX, canonical_sample_id  # noqa: E402


def archive(index: int) -> dict[str, object]:
    return {
        "shard": index,
        "key": f"{RAW_PREFIX}{index}.zip",
        "version_id": f"version-{index}",
        "etag": f"etag-{index}",
        "bytes": 123,
        "last_modified": "2026-09-03T00:00:00+00:00",
    }


class CensusTests(unittest.TestCase):
    def test_current_style_archives_requires_complete_corridor(self) -> None:
        now = datetime.now(timezone.utc)
        versions = []
        for index in range(167, 501):
            versions.append(
                {
                    "Key": f"{RAW_PREFIX}{index}.zip",
                    "VersionId": f"v{index}",
                    "ETag": f'"e{index}"',
                    "Size": index + 1,
                    "LastModified": now,
                    "IsLatest": True,
                }
            )
        rows = current_style_archives([{"Versions": versions}])
        self.assertEqual(len(rows), 334)
        self.assertEqual(rows[0]["shard"], 167)
        self.assertEqual(rows[-1]["shard"], 500)

    def test_member_census_and_prompt_contract(self) -> None:
        source_id = "0123456789abcdef0123456789abcdef"
        prefix = f"01/23/45/{source_id}"
        prompt = (
            "{\"img_ref_path\":\"%s_img_ref.jpeg\","
            "\"img_bbox_path\":null,\"img_circle_path\":null,"
            "\"src_video_path\":\"%s_src_video.mp4\","
            "\"tgt_video_path\":\"%s_tgt_video.mp4\","
            "\"instructions\":[\"Render this video in watercolor style.\"]}"
            % (prefix, prefix, prefix)
        ).encode()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.zip"
            with ZipFile(path, "w", compression=ZIP_STORED) as handle:
                handle.writestr(f"{prefix}_prompt.txt", prompt)
                handle.writestr(f"{prefix}_src_video.mp4", b"input")
                handle.writestr(f"{prefix}_tgt_video.mp4", b"target")
                handle.writestr(f"{prefix}_img_ref.jpeg", b"reference")
            with ZipFile(path) as handle:
                result = analyze_members(handle.infolist(), archive(167))
        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["eligible_count"], 1)
        validated = validate_candidate_prompt(result["candidates"][0], prompt)
        self.assertEqual(validated["family"], "style")

    def test_family_and_canonical_identity(self) -> None:
        self.assertEqual(prompt_family("VFX Editing: Add fire"), "vfx")
        self.assertEqual(prompt_family("Relight the scene with warm light"), "relight")
        self.assertEqual(prompt_family("Change the weather into rain"), "environment")
        self.assertEqual(prompt_family("Transform it into Henri Matisse."), "style")
        self.assertTrue(canonical_sample_id(7).endswith("_000000007"))
        self.assertEqual(
            distribution([1, 2, 3, 4, 100]),
            {"minimum": 1, "median": 3, "p95": 100, "p99": 100, "maximum": 100},
        )
        self.assertEqual(
            distribution([3.5, 8.1, 8.1]),
            {"minimum": 3.5, "median": 8.1, "p95": 8.1, "p99": 8.1, "maximum": 8.1},
        )


if __name__ == "__main__":
    unittest.main()
