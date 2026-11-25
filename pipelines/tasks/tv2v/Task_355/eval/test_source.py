from __future__ import annotations

import json
import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import DISPLAY_LABEL_OVERRIDES, build_prompt  # noqa: E402
from pipeline.source import (  # noqa: E402
    choose_evenly,
    parse_game_slugs,
    parse_sign_page,
    select_balanced,
    source_records,
    stream_selected_members,
)


class FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes, headers: dict[str, str]):
        super().__init__(payload)
        self.headers = headers


class SourceContractTests(unittest.TestCase):
    def test_even_selection_covers_catalog(self) -> None:
        values = [f"word{index:03d}" for index in range(250)]
        selected = choose_evenly(values, 50)
        self.assertEqual(selected, values[::5])

    def test_catalog_requires_exact_250_unique_labels(self) -> None:
        page = "\n".join(
            f"/view/datasets/popsign_v1_0/game/word{index:03d}/index.html"
            for index in range(250)
        )
        self.assertEqual(len(parse_game_slugs(page)), 250)

    def test_sign_page_and_balanced_records(self) -> None:
        mapping = {
            "train": {
                "orig_name": {str(index): f"p{index % 40:02d}-hello-{index}.mp4" for index in range(80)},
                "prev_name": {str(index): f"{index}-hello.mp4" for index in range(80)},
            }
        }
        encoded = repr(json.dumps(mapping))
        page = f"<h1>Hello</h1><script>sourceMap=JSON.parse({encoded})</script>"
        display, parsed = parse_sign_page(page)
        self.assertEqual(display, "Hello")
        selected = select_balanced(source_records(parsed, "hello"), 60)
        self.assertEqual(len(selected), 60)
        counts = {}
        for record in selected:
            counts[record["participant_id"]] = counts.get(record["participant_id"], 0) + 1
        self.assertLessEqual(max(counts.values()), 10)

    def test_dotted_anonymous_participant_id_is_admitted(self) -> None:
        mapping = {
            "train": {
                "orig_name": {"0": "4a.6001-hello-0.mp4"},
                "prev_name": {"0": "0-hello.mp4"},
            }
        }
        records = source_records(mapping, "hello")
        self.assertEqual(records[0]["participant_id"], "4a.6001")

    def test_prompt_binds_official_annotation_and_preservation(self) -> None:
        prompt = build_prompt("EVERY")
        self.assertIn("'EVERY'", prompt)
        self.assertIn("Preserve the complete Input video", prompt)

    def test_prompt_rejects_noncanonical_label(self) -> None:
        with self.assertRaisesRegex(ValueError, "uppercase"):
            build_prompt("Every")

    def test_ambiguous_compound_display_is_frozen(self) -> None:
        self.assertEqual(DISPLAY_LABEL_OVERRIDES["glasswindow"], "GLASS / WINDOW")

    def test_streamed_source_cache_is_reverified_before_reuse(self) -> None:
        member_name = "p1-every-0.mp4"
        member_bytes = b"immutable-video-bytes"
        archive_buffer = io.BytesIO()
        with tarfile.open(fileobj=archive_buffer, mode="w") as archive:
            info = tarfile.TarInfo(member_name)
            info.size = len(member_bytes)
            archive.addfile(info, io.BytesIO(member_bytes))
        archive_bytes = archive_buffer.getvalue()
        headers = {
            "Content-Length": str(len(archive_bytes)),
            "ETag": '"frozen-etag"',
            "Last-Modified": "Thu, 27 Aug 2026 00:00:00 GMT",
        }
        label = {
            "tar_url": "https://example.invalid/every.tar",
            "tar_identity": {
                "content_length": len(archive_bytes),
                "etag": "frozen-etag",
                "last_modified": headers["Last-Modified"],
            },
            "selected": [{"ordinal": 840, "original_member": member_name}],
        }

        def response(*_args: object, **_kwargs: object) -> FakeResponse:
            return FakeResponse(archive_bytes, headers)

        with tempfile.TemporaryDirectory() as temporary_name, mock.patch(
            "pipeline.source.urllib.request.urlopen", side_effect=response
        ):
            destination = Path(temporary_name)
            first = stream_selected_members(label, {840}, destination)[840]
            self.assertEqual(first.read_bytes(), member_bytes)
            second = stream_selected_members(label, {840}, destination)[840]
            self.assertEqual(second, first)
            first.write_bytes(b"x" * len(member_bytes))
            with self.assertRaisesRegex(ValueError, "cached source differs"):
                stream_selected_members(label, {840}, destination)


if __name__ == "__main__":
    unittest.main()
